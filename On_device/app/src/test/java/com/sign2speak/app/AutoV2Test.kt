package com.sign2speak.app

import org.junit.Assert.*
import org.junit.Test

class AutoV2Test {
    @Test fun independentPlacements() {
        assertEquals("p0", combination(false, false))
        assertEquals("p1", combination(false, true))
        assertEquals("p2", combination(true, true))
        assertEquals("p3", combination(true, false))
    }

    @Test fun coldStartDoesNotPoisonTheMean() {
        val store = mutableMapOf<String,String>()
        fun open() = DevicePerformanceProfile({ store[it] }, { k,v -> store[k]=v })
        val p = open()
        assertTrue(p.record("local","local.gpu.1",2042.0))
        for (v in listOf(660.0,670.0,650.0)) assertFalse(p.record("local","local.gpu.1",v))
        val restored = open()
        val stats = restored.sample("local.gpu.1")
        assertEquals(3, stats.n)
        assertEquals(659.1, stats.mean, .001)
        assertEquals(2042.0, stats.firstMs, .001)
        assertTrue(restored.cold("local"))
        assertEquals(0, restored.sample("local.cpu.1").n)
        assertTrue(stats.cost(stats.mean,true,0.0) > 2042.0)
        val prior = stats.cost(stats.mean,false,500.0)
        stats.failures++
        assertTrue(stats.cost(stats.mean,false,500.0) > prior)
    }

    @Test fun twoBoundariesAndImmediateFailure() {
        val p = ClassificationPolicy()
        assertEquals("pending",p.decide(40.0,12.0,true))
        assertFalse(p.remote)
        assertEquals("keep",p.decide(40.0,35.0,true))
        repeat(2) { p.decide(40.0,12.0,true) }
        assertTrue(p.remote)
        assertEquals("unavailable",p.decide(40.0,12.0,false))
        assertFalse(p.remote)
    }

    @Test fun strictDropThreshold() {
        val p = ClassificationPolicy()
        repeat(2) { p.decide(100.0,10.0,true) }
        repeat(18) { p.window(false) }
        repeat(2) { p.window(true) }
        assertFalse(p.congested())
        p.window(true)
        assertTrue(p.congested())
        assertEquals("busy",p.decide(100.0,10.0,true))
        assertFalse(p.remote)
    }

    @Test fun windowAccountingAndCostFloor() {
        val sample = Samples().apply {
            add(19.0)
            add(21.0)
            dropped = 1
            completion(250)
        }
        val restored = Samples.decode(sample.encode())
        assertEquals(4.0, restored.rate, .001)
        assertEquals(1.0 / 3, restored.dropRatio, .001)
        assertEquals(40.0, classificationCost(40.0, 10.0, 10.0, 0), .001)
        assertEquals(100.0, classificationCost(40.0, 10.0, 70.0, 2), .001)
        assertEquals(0, Samples.decode("corrupt").n)
    }

    @Test fun lateWindowAfterMigrationDoesNotChangeConfirmedWords() {
        val words = GlossBuffer()
        words.push("water")
        fun accept(generation: Long, epoch: Long, window: Long, word: String) {
            if (acceptsWindow(generation, 2, epoch, 3, window, 10, false)) words.push(word)
        }
        accept(1, 3, 25, "old")
        accept(2, 2, 30, "old")
        accept(2, 3, 10, "old")
        accept(2, 3, 11, "water")
        accept(2, 3, 12, "please")
        assertEquals(listOf("water", "please"), words.currentGlosses())
    }

    @Test fun simulateIndependentStagesAndNetworkRecovery() {
        val m3 = ClassificationPolicy()
        val m5 = PartitionPolicy()
        fun step(pc: Double, depth: Int, online: Boolean = true): String {
            m3.decide(40.0, pc, online)
            val snapshot = if (online) Health(0, 10.0, depth) else null
            val estimate = PerformanceHistory("PMA110").estimate(5, snapshot)
            val decision = m5.choose(0, true, snapshot, estimate.copy(local = 1000.0))
            return combination(m3.remote, decision.placement == Placement.CLOUD)
        }
        assertEquals("p1", step(12.0, 0))
        assertEquals("p2", step(12.0, 0))
        assertEquals("p3", step(12.0, 3))
        assertEquals("p0", step(12.0, 0, false))
        assertEquals("p1", step(12.0, 0))
        assertEquals("p2", step(12.0, 0))
        assertEquals("p2", step(110.0, 0))
        assertEquals("p1", step(110.0, 0))
    }

    @Test fun coldReloadAndFirstVisitDoNotUpdateSteadyBuckets() {
        val router = TranslationRouter(RemoteConfig("", ""), "PMA110") { 0L }
        fun observe(remote: Boolean, ms: Double) {
            val result = TranslationResult("ok", "generated", if (remote) "remote" else "local", "id", ms)
            router.observe(5, result, remote, PerfTrial(0, ""), "id")
        }
        router.bindBackend("gpu", 1)
        observe(false, 2042.0)
        observe(false, 670.0)
        router.bindBackend("gpu", 2)
        observe(false, 2142.0)
        val local = router.profile.sample(router.key(false))
        assertEquals(1, local.n)
        assertEquals(670.0, local.mean, .001)
        val pc = Health(0, 2.0, 0, backend = "gpu")
        router.bindPC(pc)
        observe(true, 910.0)
        assertEquals(0, router.profile.sample(router.key(true)).n)
        observe(true, 600.0)
        router.bindPC(pc.copy(backend = "cpu"))
        assertEquals(0, router.profile.sample(router.key(true)).n)
        assertTrue(router.profile.cold("cloud"))
        assertEquals(1, router.profile.sample(router.key(false)).n)
    }
}
