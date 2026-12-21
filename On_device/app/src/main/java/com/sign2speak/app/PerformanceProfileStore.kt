package com.sign2speak.app

import android.content.Context
import android.os.Build
import android.os.SystemClock
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID
import org.json.JSONObject

class PerformanceProfileStore(context: Context, config: RemoteConfig) {
    private val prefs = context.getSharedPreferences("performance_v2", Context.MODE_PRIVATE)
    private val endpoint = config.baseUrl()
    private fun name(key: String): String {
        val target = if (key.startsWith("cloud")) endpoint else "device"
        val version = if (key.contains(".m3.")) BuildConfig.CLASSIFIER_MODEL_VERSION else BuildConfig.REMOTE_MODEL_VERSION
        return "${Build.MODEL}/$target/$version/$key"
    }
    fun open() = DevicePerformanceProfile(
        { prefs.getString(name(it), null) },
        { key, value -> prefs.edit().putString(name(key), value).apply() }
    )
}

class AutoRecognition(val profile: DevicePerformanceProfile, val version: String) {
    val policy = ClassificationPolicy()
    private val localKey = "local.m3.$version"
    private fun pcKey(h: Health) = "cloud.m3.$version.${h.classifierHash}"
    private var lastComplete = 0L
    private var lastKey = ""
    @Volatile private var retryAt = 0L
    fun available(h: Health?) = h != null && h.classifier == version &&
        SystemClock.elapsedRealtime() - h.at in 0..15000L && SystemClock.elapsedRealtime() >= retryAt

    fun failure() { retryAt = SystemClock.elapsedRealtime() + 30000 }
    @Synchronized fun decide(h: Health?, trial: PerfTrial): String {
        val local = profile.sample(localKey)
        val pc = h?.let { profile.sample(pcKey(it)) }
        val cost = if (pc == null) 0.0 else
            classificationCost(pc.mean, profile.sample(pcKey(h) + ".service").mean, h.rtt, h.classifierDepth)
        val ready = available(h) && local.n >= 3 && (pc?.n ?: 0) >= 3
        lastComplete = 0L
        val previous = policy.remote
        val reason = policy.decide(local.mean, cost, ready)
        PerfTrace.event("m3_decision", trial, "local_ms" to local.mean, "pc_ms" to cost,
            "local_n" to local.n, "pc_n" to (pc?.n ?: 0), "remote" to policy.remote,
            "reason" to reason, "ready" to ready, "switch" to (previous != policy.remote),
            "local_rate" to local.rate, "pc_rate" to (pc?.rate ?: 0.0),
            "drop_ratio" to (pc?.dropRatio ?: 0.0), "drops" to (pc?.dropped ?: 0), "bytes" to (pc?.bytes ?: 0L), "rtt_ms" to (h?.rtt ?: -1.0),
            "queue_depth" to (h?.classifierDepth ?: -1))
        return reason
    }

    @Synchronized fun window(h: Health?, pc: Boolean, ms: Double, bytes: Int = 0, dropped: Boolean = false,
               service: Double? = null, calibration: Boolean = false, wait: Double = 0.0) {
        val key = if (pc) pcKey(h ?: return) else localKey
        val stats = profile.sample(key)
        if (pc && !calibration) policy.window(dropped)
        if (dropped) stats.dropped++ else {
            if (!calibration) {
                val now = SystemClock.elapsedRealtime()
                if (lastKey == key && lastComplete > 0) stats.completion(now - lastComplete)
                lastKey = key
                lastComplete = now
            }
            stats.add((ms - wait).coerceAtLeast(.01))
            stats.bytes += bytes
            if (pc && service != null) {
                profile.sample("$key.service").add((service - wait).coerceAtLeast(.01))
                profile.persist("$key.service")
            }
        }
        if (calibration || dropped || stats.n % 10 == 0) profile.persist(key)
    }

    fun flush(h: Health?) {
        profile.persist(localKey)
        if (h != null) profile.persist(pcKey(h))
    }

    private var probe: SignRecognizer? = null
    fun closeProbe() {
        probe?.close()
        probe = null
    }

    // Separate interpreter and server session. No live frames or vote state enter a probe.
    fun calibrate(context: Context, config: RemoteConfig, h: Health?, pc: Boolean, trial: PerfTrial): Boolean {
        if (pc && (!available(h) || h == null || h.classifierDepth > 0)) return false
        val key = if (pc) pcKey(requireNotNull(h)) else localKey
        if (profile.sample(key).n >= 3) return false
        val frames = List(64) { t -> FloatArray(543 * 3) { i -> ((i + t) % 101) / 101f } }
        var bytes = 0
        var service: Double? = null
        var wait = 0.0
        val ms = if (!pc) {
            val recognizer = probe ?: SignRecognizer(context).also { probe = it }
            recognizer.clearBuffer()
            try { recognizer.probe(frames) } finally {
                if (profile.sample(key).n >= 2) closeProbe()
            }
        } else {
            val window = FrameWindow()
            frames.forEachIndexed { i, values -> window.add(values, i+1L, i*33L, true) }
            val data = P2Protocol.encode(window.snapshot(), 1L, 1L, true)
            val conn = URL(config.baseUrl() + "/recognize").openConnection() as HttpURLConnection
            val start = SystemClock.elapsedRealtimeNanos()
            try {
                conn.instanceFollowRedirects = false
                conn.connectTimeout = 1500
                conn.readTimeout = 3000
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", "application/octet-stream")
                conn.setRequestProperty("X-S2S-Session-Id", "cal-" + UUID.randomUUID())
                conn.setRequestProperty("X-S2S-Request-Id", "cal-1")
                conn.setRequestProperty("X-S2S-Model-Version", version)
                conn.setRequestProperty("Authorization", "Bearer " + config.token)
                conn.outputStream.use { it.write(data) }
                val raw = conn.inputStream.use { it.readBytes() }
                val json = JSONObject(raw.toString(Charsets.UTF_8))
                check(json.optBoolean("inferred"))
                service = json.getDouble("total_ms")
                wait = json.optDouble("queue_ms", 0.0)
                bytes = data.size + raw.size
                (SystemClock.elapsedRealtimeNanos() - start) / 1e6
            } finally { conn.disconnect() }
        }
        val first = profile.cold(key)
        synchronized(this) {
            if (first) profile.record(key, key, ms)
            else window(h, pc, ms, bytes, service = service, calibration = true, wait = wait)
        }
        PerfTrace.event("calibration", trial, "module" to "m3", "pc" to pc, "first" to first,
            "ms" to ms, "samples" to profile.sample(key).n)
        return true
    }
}
