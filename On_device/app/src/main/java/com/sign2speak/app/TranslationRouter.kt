package com.sign2speak.app

import android.os.Build
import android.os.SystemClock
import java.net.HttpURLConnection
import java.net.URL
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.isActive
import org.json.JSONObject

class RuntimeMonitor {
    private val wake = Channel<Unit>(Channel.CONFLATED)
    fun refresh() { wake.trySend(Unit) }
    @Volatile var latest: Health? = null
        private set

    suspend fun poll(config: RemoteConfig, onSample: (Health?) -> Unit = {}) {
        while (currentCoroutineContext().isActive && config.isUsable) {
            val start = SystemClock.elapsedRealtime()
            val sample = runCatching {
                val conn = URL(config.baseUrl() + "/healthz").openConnection() as HttpURLConnection
                try {
                    conn.instanceFollowRedirects = false
                    conn.connectTimeout = 1500
                    conn.readTimeout = 1500
                    conn.useCaches = false
                    check(conn.responseCode == 200)
                    val json = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
                    val ready = json.optBoolean("model_loaded") && json.optString("status") == "ok" &&
                        json.optString("model_version") == config.modelVersion
                    // Exclude transient server IDs, availability and load from profile keys.
                    fun signature(vararg fields: String) = fields.joinToString("/") { json.optString(it) }
                    val end = SystemClock.elapsedRealtime()
                    Health(end, (end - start).toDouble(), json.optInt("queue_depth").coerceAtLeast(0),
                        if (json.optBoolean("classifier_loaded")) json.optString("classifier_version") else "",
                        json.optInt("classifier_queue_depth").coerceAtLeast(0),
                        signature("backend", "threads", "litert_lm_version"), ready,
                        signature("classifier_model_sha256", "classifier_runtime", "classifier_threads"),
                        json.optDouble("queue_estimate_ms", Double.NaN).takeIf { it.isFinite() && it >= 0 })
                } finally {
                    conn.disconnect()
                }
            }.getOrNull()
            if (currentCoroutineContext().isActive) {
                latest = sample
                onSample(sample)
            }
            withTimeoutOrNull((5000L - (SystemClock.elapsedRealtime() - start)).coerceAtLeast(100)) { wake.receive() }
        }
    }
}

data class DecisionTrace(
    val plan: Decision, val estimate: Estimate, val health: Health?,
    val actual: Double? = null, val fallback: Boolean = false,
) {
    fun display(): String {
        val path = when {
            fallback -> "CLOUD -> LOCAL"
            plan.placement == Placement.CLOUD -> "CLOUD (P1)"
            plan.placement == Placement.LOCAL -> "LOCAL (P0)"
            else -> "UNAVAILABLE"
        }
        return "$path  |  ${plan.reason}\n" +
            "Local ${estimate.local.toInt()} ms   Cloud ${estimate.cloud.toInt()} ms\n" +
            "RTT ${health?.rtt?.toInt() ?: "-"} ms   Queue ${health?.depth ?: "-"}   Actual ${actual?.toInt() ?: "-"} ms"
    }

    fun log(trial: PerfTrial, id: String, status: String = "pending") {
        PerfTrace.event(if (actual == null) "partition_decision" else "partition_result", trial,
            "request_id" to id, "placement" to plan.placement.name, "reason" to plan.reason,
            "switches" to plan.switches, "local_ms" to estimate.local, "cloud_ms" to estimate.cloud,
            "rtt_ms" to (health?.rtt ?: -1.0), "queue_depth" to (health?.depth ?: -1),
            "actual_ms" to (actual ?: -1.0), "fallback" to fallback, "status" to status)
    }
}

class TranslationRouter(
    val config: RemoteConfig,
    model: String = Build.MODEL,
    private val clock: () -> Long = { SystemClock.elapsedRealtime() },
) {
    val monitor = RuntimeMonitor()
    var profile = DevicePerformanceProfile()
    private var pcBackend = ""
    fun bindPC(health: Health) {
        if (pcBackend != health.backend) {
            pcBackend = health.backend
            profile.reset("cloud")
            history = PerformanceHistory(device)
        }
    }
    @Volatile var localBackend = ""
    private var generation = -1L
    fun bindBackend(backend: String, revision: Long) {
        if (generation != revision || backend != localBackend) profile.reset("local")
        if (backend != localBackend) history = PerformanceHistory(device)
        generation = revision
        localBackend = backend
    }
    fun key(pc: Boolean, n: Int = 5) =
        (if (pc) "cloud.$pcBackend" else "local.$localBackend") + "." + history.bucket(n)
    fun observe(n: Int, result: TranslationResult, pc: Boolean, trial: PerfTrial, id: String) {
        val k = key(pc, n)
        val ms = result.clientMs ?: 0.0
        if (!result.isRealSentence || ms <= 0) {
            profile.sample(k).failures++
            profile.persist(k)
            return
        }
        val path = if (pc) "cloud" else "local"
        // Exclude already modelled queue and RTT from stable cloud jitter.
        val first = profile.record(path, k, ms)
        PerfTrace.event("performance_sample", trial, "request_id" to id, "path" to path,
            "kind" to if (!first) "steady" else if (pc) "first_visit" else "cold", "ms" to ms)
        if (first) {
            val startup = k.substringBeforeLast('.') + ".first"
            profile.sample(startup).add(ms)
            profile.persist(startup)
            return
        }
        history.record(n, pc, ms, result.serverInferenceMs, result.serverQueueMs, clock())
        if (pc && result.serverInferenceMs != null && result.serverQueueMs != null) {
            val compute = result.serverInferenceMs
            val overhead = (ms - compute - result.serverQueueMs).coerceAtLeast(.01)
            profile.sample("$k.compute").add(compute)
            profile.persist("$k.compute")
            profile.sample("$k.network").add(overhead)
            profile.persist("$k.network")
        }
    }
    private val device = model
    private var history = PerformanceHistory(model)
    private val policy = PartitionPolicy()

    suspend fun route(
        n: Int, trial: PerfTrial, id: String, submitted: Long,
        local: GlossToText, run: suspend (GlossToText) -> TranslationResult,
        show: (DecisionTrace) -> Unit,
        health: Health? = monitor.latest,
        remoteM3: Boolean = false,
    ): TranslationResult {
        if (health != null) bindPC(health)
        val l = profile.sample(key(false, n))
        val k = key(true, n)
        val c = profile.sample(k)
        history.restore(n, l.mean, profile.sample("$k.compute").mean, profile.sample("$k.network").mean)
        val base = history.estimate(n, health)
        val coldLocal = profile.cold("local")
        val firstVisit = profile.cold("cloud")
        val compute = profile.sample("$k.compute")
        val cost = Estimate(
            l.cost(base.local, coldLocal, base.cloud, profile.sample("local.$localBackend.first").mean),
            c.cost(base.cloud, firstVisit, base.local, profile.sample("cloud.$pcBackend.first").mean,
                if (compute.n >= 3) compute.variance else c.variance)
        )
        PerfTrace.event("m5_estimate", trial, "request_id" to id, "local_samples" to l.n,
            "pc_samples" to c.n, "local_cold" to coldLocal, "first_visit" to firstVisit,
            "worker_wait_ms" to (health?.queueEstimateMs ?: -1.0), "base_local_ms" to base.local, "base_cloud_ms" to base.cloud)
        val decision = policy.choose(clock(), local.isAvailable, health, cost)
        val trace = DecisionTrace(decision, cost, health)
        trace.log(trial, id)
        show(trace)
        var fallback = false
        val result = when (decision.placement) {
            Placement.NONE -> TranslationResult("", "unavailable", "none", id)
            Placement.LOCAL -> run(local)
            Placement.CLOUD -> {
                val remote = run(RemoteGlossToText(config.copy(connectTimeoutMs = 2000,
                    readTimeoutMs = (2 * cost.cloud).toInt().coerceIn(2000, 15000))))
                observe(n, remote, true, trial, id)
                policy.cloudResult(remote.isRealSentence, clock())
                if (!remote.isRealSentence && local.isAvailable) {
                    PerfTrace.event("remote_fallback", trial, "request_id" to id, "reason" to remote.status)
                    fallback = true
                    run(local).copy(source = "local_fallback")
                } else remote
            }
        }
        if (result.source.startsWith("local")) observe(n, result, false, trial, id)
        PerfTrace.event("auto_combination", trial, "request_id" to id,
            "combination" to if (result.isRealSentence) combination(remoteM3, result.source == "remote") else "none")
        val done = trace.copy(actual = (clock() - submitted).toDouble(), fallback = fallback)
        done.log(trial, id, result.status)
        show(done)
        return result
    }
}
