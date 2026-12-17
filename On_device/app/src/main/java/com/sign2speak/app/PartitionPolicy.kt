package com.sign2speak.app

enum class Placement { LOCAL, CLOUD, NONE }

data class Health(val at: Long, val rtt: Double, val depth: Int,
    val classifier: String = "", val classifierDepth: Int = 0,
    val backend: String = "", val m5Ready: Boolean = true,
    val classifierHash: String = "", val queueEstimateMs: Double? = null)

internal fun shouldPrewarm(cold: Boolean, stableMs: Double, idleMs: Long) =
    cold && stableMs > 0 && stableMs <= 1500 && idleMs >= 8000
data class Estimate(val local: Double, val cloud: Double)
data class Decision(val placement: Placement, val reason: String, val switches: Int)

// MatePad GPU initialized but did not finish the first generation in 110 s.
// Pair the CPU measurement with the same backend, including offline fallback.
fun useCpuForLocalM5(model: String) =
    model.removePrefix("HUAWEI ").equals("XYAO-W00", ignoreCase = true)

class PerformanceHistory(model: String) {
    // Part B warm M5 priors. PC components are paired P1 means, never P2.
    private val matePad = useCpuForLocalM5(model)
    private val initialOverhead = if (matePad) 82.05 else 66.64
    private val local = DoubleArray(3) {
        when {
            matePad -> 5209.76
            model.contains("M50", ignoreCase = true) -> 25099.97
            else -> 675.12
        }
    }
    private val inference = DoubleArray(3) { if (matePad) 572.83 else 565.24 }
    private var overhead = initialOverhead
    private var queue = 0.0
    private var lastCloudSample: Long? = null

    fun bucket(n: Int) = when {
        n <= 3 -> 0
        n <= 6 -> 1
        else -> 2
    }

    fun restore(n: Int, localMs: Double, inferenceMs: Double, overheadMs: Double) {
        val i = bucket(n)
        if (localMs > 0) local[i] = localMs
        if (inferenceMs > 0) inference[i] = inferenceMs
        if (overheadMs > 0) overhead = overheadMs
    }

    fun estimate(n: Int, health: Health?): Estimate {
        val i = bucket(n)
        // A past traffic spike must not prevent a fresh idle PC from being tried again.
        val elapsed = (health?.at ?: 0L) - (lastCloudSample ?: 0L)
        val recent = lastCloudSample == null || elapsed <= 15_000L
        val network = maxOf(if (recent) overhead else initialOverhead, health?.rtt ?: 0.0)
        // Use the worker's service rate, not this sentence's length, for jobs ahead.
        val wait = health?.queueEstimateMs?.takeIf { it.isFinite() && it >= 0 }
            ?: maxOf(if (recent) queue else 0.0, (health?.depth ?: 0) * inference[i])
        return Estimate(local[i], network + wait + inference[i])
    }

    private fun ewma(old: Double, sample: Double) = old + 0.3 * (sample - old)

    fun record(n: Int, cloud: Boolean, ms: Double, compute: Double? = null, wait: Double? = null, now: Long = 0L) {
        if (!ms.isFinite() || ms <= 0) return
        val i = bucket(n)
        if (!cloud) {
            local[i] = ewma(local[i], ms)
        } else if (compute != null && compute.isFinite() && compute > 0 &&
            wait != null && wait.isFinite() && wait >= 0) {
            lastCloudSample = now
            inference[i] = ewma(inference[i], compute)
            queue = ewma(queue, wait)
            overhead = ewma(overhead, (ms - compute - wait).coerceAtLeast(0.0))
        }
    }
}

// Called only inside the sentence mutex. Health probes never reset inference failures.
class PartitionPolicy {
    private var current = Placement.NONE
    private var switches = 0
    private var failures = 0
    private var retryAt = 0L

    fun cloudResult(success: Boolean, now: Long) {
        if (success) failures = 0
        else if (++failures >= 2) {
            retryAt = now + 30_000
            failures = 0
        }
    }

    fun choose(now: Long, ready: Boolean, health: Health?, cost: Estimate): Decision {
        val unavailable = when {
            now < retryAt -> "Cloud cooldown"
            health == null || !health.m5Ready -> "Cloud offline"
            now - health.at !in 0L..15_000L -> "Health expired"
            else -> null
        }
        val (next, reason) = when {
            unavailable != null && !ready -> Placement.NONE to "Neither ready"
            unavailable != null -> Placement.LOCAL to unavailable
            !ready -> Placement.CLOUD to "Local not ready"
            current == Placement.CLOUD -> {
                if (cost.cloud - cost.local > maxOf(100.0, cost.cloud * 0.15))
                    Placement.LOCAL to "Local faster"
                else Placement.CLOUD to "Keep cloud"
            }
            cost.local - cost.cloud > maxOf(100.0, cost.local * 0.15) ->
                Placement.CLOUD to "Cloud faster"
            else -> Placement.LOCAL to "Prefer local"
        }
        if (next != Placement.NONE) {
            if (current != Placement.NONE && current != next) switches++
            current = next
        }
        return Decision(next, reason, switches)
    }
}
