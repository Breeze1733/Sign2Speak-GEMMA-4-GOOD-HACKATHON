package com.sign2speak.app

import android.os.Build
import android.os.SystemClock
import java.net.HttpURLConnection
import java.net.URL
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import org.json.JSONObject

class RuntimeMonitor {
    @Volatile var latest: Health? = null
        private set

    suspend fun poll(config: RemoteConfig) {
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
                    check(json.getBoolean("model_loaded") && json.getString("status") == "ok")
                    check(json.getString("model_version") == config.modelVersion)
                    val end = SystemClock.elapsedRealtime()
                    Health(end, (end - start).toDouble(), json.getInt("queue_depth").coerceAtLeast(0))
                } finally {
                    conn.disconnect()
                }
            }.getOrNull()
            if (currentCoroutineContext().isActive) latest = sample
            delay((5000L - (SystemClock.elapsedRealtime() - start)).coerceAtLeast(100))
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
    private val history = PerformanceHistory(model)
    private val policy = PartitionPolicy()

    suspend fun route(
        n: Int, trial: PerfTrial, id: String, submitted: Long,
        local: GlossToText, run: suspend (GlossToText) -> TranslationResult,
        show: (DecisionTrace) -> Unit,
        health: Health? = monitor.latest,
    ): TranslationResult {
        val cost = history.estimate(n, health)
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
                policy.cloudResult(remote.isRealSentence, clock())
                if (!remote.isRealSentence && local.isAvailable) {
                    PerfTrace.event("remote_fallback", trial, "request_id" to id, "reason" to remote.status)
                    fallback = true
                    run(local).copy(source = "local_fallback")
                } else remote
            }
        }
        if (result.isRealSentence) {
            history.record(n, result.source == "remote", result.clientMs ?: 0.0,
                result.serverInferenceMs, result.serverQueueMs, clock())
        }
        val done = trace.copy(actual = (clock() - submitted).toDouble(), fallback = fallback)
        done.log(trial, id, result.status)
        show(done)
        return result
    }
}
