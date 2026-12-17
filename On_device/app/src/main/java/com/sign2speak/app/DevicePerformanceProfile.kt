package com.sign2speak.app

import kotlin.math.sqrt

// Stable statistics only. Runtime availability and circuit state are never serialized.
class Samples {
    var n = 0
    var mean = 0.0
    var variance = 0.0
    var updated = 0L
    var firstMs = 0.0
    var bytes = 0L
    var dropped = 0
    var failures = 0
    var activeMs = 0.0
    var intervals = 0L
    var elapsedMs = 0L
    val rate get() = if (elapsedMs > 0) 1000.0 * intervals / elapsedMs else 0.0
    val dropRatio get() = dropped.toDouble() / (dropped + n).coerceAtLeast(1)

    fun completion(interval: Long) {
        if (interval <= 0) return
        elapsedMs += interval
        intervals++
    }

    fun add(ms: Double) {
        if (!ms.isFinite() || ms <= 0) return
        val delta = ms - mean
        mean += if (n == 0) delta else .3 * delta
        variance = if (n == 0) 0.0 else .7 * (variance + .3 * delta * delta)
        n++
        activeMs += ms
        updated = System.currentTimeMillis()
    }

    fun cost(base: Double, cold: Boolean, fallback: Double, startup: Double = 0.0, jitterVariance: Double = variance): Double {
        val expected = if (cold) maxOf(if (firstMs > 0) firstMs else startup, base) else base
        return expected + .5 * sqrt(jitterVariance) + fallback * failures / (n + failures + 1)
    }

    fun encode() = listOf(n, mean, variance, updated, firstMs, bytes, dropped, failures, activeMs, intervals, elapsedMs).joinToString(",")
    companion object {
        fun decode(value: String?) = runCatching {
            val v = requireNotNull(value).split(",")
            Samples().apply {
                n = v[0].toInt()
                mean = v[1].toDouble()
                variance = v[2].toDouble()
                updated = v[3].toLong()
                firstMs = v[4].toDouble()
                bytes = v[5].toLong()
                dropped = v[6].toInt()
                failures = v[7].toInt()
                activeMs = v[8].toDouble()
                intervals = v.getOrNull(9)?.toLong() ?: 0
                elapsedMs = v.getOrNull(10)?.toLong() ?: 0
                require(intervals >= 0 && elapsedMs >= 0 && failures >= 0 && bytes >= 0 && dropped >= 0)
                require(n >= 0 && variance.isFinite() && variance >= 0 && mean.isFinite() && firstMs.isFinite())
            }
        }.getOrDefault(Samples())
    }
}

class DevicePerformanceProfile(
    private val load: (String) -> String? = { null },
    private val save: (String, String) -> Unit = { _, _ -> },
) {
    private val entries = mutableMapOf<String, Samples>()
    private val warmed = mutableSetOf<String>()
    @Synchronized fun sample(key: String) = entries.getOrPut(key) { Samples.decode(load(key)) }
    @Synchronized fun persist(key: String) = save(key, sample(key).encode())
    @Synchronized fun cold(path: String) = path !in warmed
    @Synchronized fun reset(path: String) { warmed.remove(path) }
    @Synchronized fun record(path: String, key: String, ms: Double): Boolean {
        if (!ms.isFinite() || ms <= 0) return false
        val first = warmed.add(path)
        val stats = sample(key)
        if (first) {
            stats.firstMs = ms
            stats.updated = System.currentTimeMillis()
        } else stats.add(ms)
        persist(key)
        return first
    }
}

fun combination(remoteM3: Boolean, remoteM5: Boolean) = when {
    remoteM3 && remoteM5 -> "p2"
    remoteM3 -> "p3"
    remoteM5 -> "p1"
    else -> "p0"
}

class ClassificationPolicy {
    var remote = false
        private set
    private var votes = 0
    private val busy = ArrayDeque<Boolean>()
    fun window(dropped: Boolean) {
        busy.addLast(dropped)
        if (busy.size > 20) busy.removeFirst()
    }
    fun congested() = busy.size == 20 && busy.count { it } > 2
    fun decide(local: Double, pc: Double, available: Boolean): String {
        if (!available || congested()) {
            val reason = if (!available) "unavailable" else "busy"
            votes = 0
            busy.clear()
            remote = false
            return reason
        }
        val current = if (remote) pc else local
        val alternative = if (remote) local else pc
        votes = if (current - alternative > maxOf(5.0, current * .2)) votes + 1 else 0
        if (votes < 2) return if (votes == 1) "pending" else "keep"
        remote = !remote
        votes = 0
        busy.clear()
        return "faster"
    }
}

// A controller can be replaced while its IO callback is already queued.
internal fun acceptsWindow(generation: Long, active: Long, epoch: Long, current: Long?,
                          window: Long, cutoff: Long, handLost: Boolean) =
    generation == active && epoch == current && (handLost || window > cutoff)

// End-to-end measurements already include transport. Replace only the stale floor.
internal fun classificationCost(observed: Double, service: Double, rtt: Double, depth: Int) =
    maxOf(observed, rtt + service) + depth * service
