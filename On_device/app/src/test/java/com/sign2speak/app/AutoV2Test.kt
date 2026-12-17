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
}
