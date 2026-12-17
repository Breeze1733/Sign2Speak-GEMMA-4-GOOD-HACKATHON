package com.sign2speak.app

import org.junit.Assert.assertEquals
import org.junit.Test

class PartitionPolicyTest {
    private val policy = PartitionPolicy()
    private val up = Health(0, 10.0, 0)
    private val slow = Estimate(25099.97, 658.0)

    @Test fun matePadFixedFiveAndRecovery() {
        assertEquals(true, useCpuForLocalM5("XYAO-W00"))
        assertEquals(false, useCpuForLocalM5("PMA110"))
        assertEquals(false, useCpuForLocalM5("M50"))
        val h = PerformanceHistory("XYAO-W00")
        val cost = h.estimate(5, up)
        assertEquals(5209.76, cost.local, 0.001)
        assertEquals(654.88, cost.cloud, 0.001)
        assertEquals(Placement.CLOUD, policy.choose(0, true, up, cost).placement)
        assertEquals(Placement.LOCAL, policy.choose(1, true, null, cost).placement)
        assertEquals(Placement.CLOUD, policy.choose(2, true, up, cost).placement)
        val busy = up.copy(depth = 10)
        assertEquals(Placement.LOCAL, policy.choose(3, true, busy, h.estimate(5, busy)).placement)
    }

    @Test fun deviceAndQueueReplay() {
        val phone = PerformanceHistory("PMA110")
        val tablet = PerformanceHistory("Teclast M50")
        fun step(cost: Estimate) = policy.choose(0, true, up, cost)
        assertEquals(Placement.LOCAL, step(phone.estimate(5, up)).placement)
        assertEquals(Placement.CLOUD, step(tablet.estimate(5, up)).placement)
        assertEquals(Placement.CLOUD, step(phone.estimate(5, up)).placement)
        val congested = step(phone.estimate(5, up.copy(depth = 2)))
        assertEquals(Placement.LOCAL, congested.placement)
        assertEquals(2, congested.switches)
    }

    @Test fun freshnessAndAvailability() {
        assertEquals(Placement.NONE, policy.choose(0, false, null, slow).placement)
        assertEquals(Placement.CLOUD, policy.choose(15000, false, up, slow).placement)
        assertEquals(Placement.LOCAL, policy.choose(15001, true, up, slow).placement)
    }

    @Test fun bothThresholdsMustBeExceeded() {
        fun step(a: Double, b: Double) = policy.choose(0, true, up, Estimate(a,b)).placement
        assertEquals(Placement.LOCAL, step(500.0,400.0))
        assertEquals(Placement.LOCAL, step(2000.0,1700.0))
        assertEquals(Placement.CLOUD, step(2000.0,1699.0))
        assertEquals(Placement.LOCAL, step(500.0,1200.0))
    }

    @Test fun transientLoadDoesNotStick() {
        val h = PerformanceHistory("PMA110")
        val base = h.estimate(4, up)
        h.record(4, true, 5000.0, 565.24, 3000.0)
        assertEquals(true, h.estimate(4, up).cloud > base.cloud)
        assertEquals(base.cloud, h.estimate(4, up.copy(at = 16000)).cloud, 0.001)
        assertEquals(true, h.estimate(4, up.copy(rtt = 1000.0)).cloud > 1000.0)
    }

    @Test fun circuitRecovery() {
        policy.cloudResult(false, 0)
        policy.cloudResult(true, 1)
        policy.cloudResult(false, 2)
        assertEquals(Placement.CLOUD, policy.choose(2, true, up, slow).placement)
        policy.cloudResult(false, 3)
        val fresh = up.copy(at = 30002)
        assertEquals(Placement.LOCAL, policy.choose(30002, true, fresh, slow).placement)
        assertEquals(Placement.CLOUD, policy.choose(30003, true, fresh, slow).placement)
    }

    @Test fun learnsByLengthWithoutCountingQueueTwice() {
        val h = PerformanceHistory("PMA110")
        val before = h.estimate(4, up)
        h.record(6, false, 1000.0)
        h.record(5, true, 1200.0, 800.0, 300.0)
        assertEquals(before.local, h.estimate(3, up).local, 0.001)
        assertEquals(before.local * .7 + 300, h.estimate(4, up).local, 0.001)
        assertEquals(before.cloud * .7 + 360, h.estimate(4, up).cloud, 0.001)
        assertEquals(before.local, h.estimate(7, up).local, 0.001)
    }

    @Test fun prewarmFastColdPathsOnly() {
        assertEquals(true, shouldPrewarm(true, 680.0, 8000))
        assertEquals(false, shouldPrewarm(false, 680.0, 9000))
        assertEquals(false, shouldPrewarm(true, 5200.0, 9000))
        assertEquals(false, shouldPrewarm(true, 680.0, 7000))
    }

    @Test fun liveWorkerOverridesStaleQueueAndFallsBackForLegacyServers() {
        val h = PerformanceHistory("PMA110")
        h.record(5, true, 5500.0, 450.0, 5000.0)
        val idle = h.estimate(5, up.copy(queueEstimateMs = 0.0)).cloud
        val busy = up.copy(depth = 5, queueEstimateMs = 1400.0)
        assertEquals(idle + 1400.0, h.estimate(5, busy).cloud, .001)
        assertEquals(true, h.estimate(5, up).cloud > idle)
        assertEquals(h.estimate(5, up), h.estimate(5, up.copy(queueEstimateMs = Double.NaN)))
    }
}
