package com.sign2speak.app

import android.os.SystemClock
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow

enum class Stage { FRAME, LANDMARKS, CLASSIFY, SEGMENT, GENERATE, DISPLAY, DONE }

data class FrameTiming(val start: Long, val ready: Long, val detected: Long)

data class WordTiming(
    val label: String,
    val frame: FrameTiming?,
    val windowMs: Double?,
    val acceptedNs: Long,
)

data class StageProgress(
    val current: Stage = Stage.FRAME,
    val words: List<WordTiming> = emptyList(),
    val frame: FrameTiming? = null,
    val preparedMs: Double? = null,
    val windowMs: Double? = null,
    val segmentMs: Double? = null,
    val generateMs: Double? = null,
    val displayMs: Double? = null,
    val totalMs: Double? = null,
    val startNs: Long = 0,
    val fixed: Boolean = false,
    val failed: Boolean = false,
    val request: String = "",
)

// Display only. An accepted word keeps the frame that triggered its classification,
// including when the response arrived after a newer frame was captured.
class StageTracker {
    private val progress = MutableStateFlow(StageProgress())
    val state = progress.asStateFlow()
    private var collecting = StageProgress()
    private var returned = 0L

    @Synchronized fun reset() {
        collecting = StageProgress()
        progress.value = collecting
    }

    private fun publish() {
        if (progress.value.request.isEmpty()) progress.value = collecting
    }

    @Synchronized fun frameReady(start: Long, ready: Long) {
        if (collecting.current == Stage.FRAME) {
            collecting = collecting.copy(current = Stage.LANDMARKS, preparedMs = (ready - start) / 1e6)
            publish()
        }
    }

    @Synchronized fun detected(frame: FrameTiming, hand: Boolean) {
        if (collecting.frame != null && !hand) {
            if (collecting.words.isNotEmpty() && collecting.current != Stage.SEGMENT) {
                collecting = collecting.copy(current = Stage.SEGMENT)
                publish()
            }
            return
        }
        if (collecting.current == Stage.CLASSIFY && collecting.frame != null) return
        collecting = collecting.copy(current = Stage.CLASSIFY, frame = frame, windowMs = null)
        publish()
    }

    @Synchronized fun classified(frame: FrameTiming?, ms: Double) {
        collecting = collecting.copy(frame = frame, windowMs = ms)
        publish()
    }

    @Synchronized fun accepted(label: String, frame: FrameTiming?, ms: Double) {
        if (collecting.words.lastOrNull()?.label == label) return
        val word = WordTiming(label, frame, ms.takeIf { it > 0 }, SystemClock.elapsedRealtimeNanos())
        collecting = collecting.copy(words = collecting.words + word, current = Stage.SEGMENT)
        if (progress.value.current == Stage.DONE) progress.value = collecting else publish()
    }

    @Synchronized fun submit(id: String, trigger: String, glosses: List<String>, submitted: Long): StageProgress {
        val fixed = trigger == "fixed_five"
        // A manual submit may leave the latest stable label waiting for the next buffer.
        val words = if (fixed) emptyList() else collecting.words.take(glosses.size)
        val first = words.firstOrNull()
        val wait = first?.let { (submitted - it.acceptedNs).coerceAtLeast(0L) / 1e6 }
        if (!fixed) collecting = StageProgress(words = if (trigger == "manual") collecting.words.drop(words.size) else emptyList())
        return StageProgress(current = Stage.GENERATE, request = id, fixed = fixed, words = words,
            startNs = first?.frame?.start ?: submitted, segmentMs = wait)
    }

    @Synchronized fun generating(snapshot: StageProgress) {
        progress.value = snapshot
    }

    @Synchronized fun returned(id: String, ms: Double, time: Long, success: Boolean) {
        if (progress.value.request != id) return
        returned = time
        progress.value = progress.value.copy(current = Stage.DISPLAY, generateMs = ms, failed = !success)
    }

    @Synchronized fun displayed(id: String) {
        if (progress.value.request != id || progress.value.current != Stage.DISPLAY) return
        val now = SystemClock.elapsedRealtimeNanos()
        progress.value = progress.value.copy(current = Stage.DONE, displayMs = (now - returned) / 1e6,
            totalMs = (now - progress.value.startNs) / 1e6)
    }
}
