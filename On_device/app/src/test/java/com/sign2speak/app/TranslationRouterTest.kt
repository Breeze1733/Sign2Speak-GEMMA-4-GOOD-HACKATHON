package com.sign2speak.app

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Test

class TranslationRouterTest {
    private val router = TranslationRouter(RemoteConfig("http://unused.invalid", ""), "M50") { 100L }
    private val calls = mutableListOf<String>()
    private val traces = mutableListOf<DecisionTrace>()
    private val local = object : GlossToText {
        override val mode = "local"
        override var isAvailable = true
        override suspend fun translate(glosses: List<String>, style: String, perfTrial: PerfTrial,
            requestId: String, sessionId: String, sentenceIndex: Long): TranslationResult = error("unexpected I/O")
        override fun close() = Unit
    }

    private fun submit(up: Boolean, success: Boolean = false) = runBlocking {
        router.route(5, PerfTrial(0, ""), "id", 10L, local, run = {
            calls.add(it.mode)
            if (it.mode == "remote" && !success) TranslationResult("", "remote_timeout", "remote", "id")
            else TranslationResult("Hello", "generated", it.mode, "id", 70.0)
        }, show = { traces.add(it) }, health = if (up) Health(90, 10.0, 0) else null)
    }

    @Test fun oneFallbackAndThenCircuitOpens() {
        assertEquals("local_fallback", submit(true).source)
        assertEquals(true, traces.last().fallback)
        assertEquals(90.0, traces.last().actual!!, 0.0)
        submit(true)
        assertEquals("local", submit(true).source)
        assertEquals(listOf("remote", "local", "remote", "local", "local"), calls)
    }

    @Test fun noRawSpeechAndNoUnnecessaryRetry() {
        local.isAvailable = false
        assertEquals(false, submit(false).isRealSentence)
        assertEquals(true, calls.isEmpty())
        assertEquals("remote", submit(true, success = true).source)
        assertEquals(false, submit(true).isRealSentence)
        assertEquals(listOf("remote", "remote"), calls)
    }
}
