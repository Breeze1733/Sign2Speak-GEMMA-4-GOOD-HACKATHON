package com.sign2speak.app

import android.app.Application
import android.net.ConnectivityManager
import android.net.Network
import android.os.SystemClock
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

// ─── History entry ────────────────────────────────────────────────────────────

data class HistoryEntry(
    val id: Long,
    val glosses: List<String>,
    val interpretation: String,
)

// ─── App state ────────────────────────────────────────────────────────────────

data class AppState(
    val currentSign: String = "",
    val currentConf: Float = 0f,
    val top3: List<Pair<String, Float>> = emptyList(),
    val pendingGlosses: List<String> = emptyList(),
    val translatedSentence: String = "",
    val isMuted: Boolean = false,
    val style: String = "friendly",
    val isTranslating: Boolean = false,
    val pipelineMode: String = "p0",          // p0 local | p1 remote G2T | p2 remote M3+G2T | auto M5
    val displayRequest: String = "",
    val autoTrace: DecisionTrace? = null,
    val m3Remote: Boolean? = null,
    val m3Reason: String = "",
    val decisionHealth: Health? = null,
    val healthChecked: Boolean = false,
    val submittedGlosses: List<String> = emptyList(),
    val fixedInput: Boolean = false,
    val submittedRemoteM3: Boolean = false,
    val lastSource: String = "",             // local | remote | local_fallback
    val lastStatus: String = "",
    val lastM3Status: String = "off",        // off | starting | ready | ok 18ms | busy | timeout ...
    val handDetected: Boolean = false,
    val fps: Float = 0f,
    val detectedHands: List<DetectedHand> = emptyList(),
    val faceDots: List<LandmarkPoint> = emptyList(),
    val history: List<HistoryEntry> = emptyList(),
    val heardText: String = "",
    val isListening: Boolean = false,
    val cameraWidth: Int = 720,
    val cameraHeight: Int = 1280,
)

// ─── ViewModel ────────────────────────────────────────────────────────────────

class MainViewModel(application: Application) : AndroidViewModel(application) {

    val stages = StageTracker()
    private val _state = MutableStateFlow(AppState())
    val state: StateFlow<AppState> = _state.asStateFlow()

    @Volatile private var controller: RecognitionController? = null
    private var controllerMode: String? = null
    private val glossBuffer    = GlossBuffer()
    private val gloss2Text: Gloss2TextEngine by lazy { Gloss2TextEngine(application) }
    private val tts: TtsEngine by lazy { TtsEngine(application) }
    private val speechEngine: SpeechEngine by lazy { SpeechEngine(application) }

    private val historyFile = File(application.cacheDir, "interpretation_history.json")

    private val pipelineExecutor   = Executors.newSingleThreadExecutor()
    private val pipelineDispatcher = pipelineExecutor.asCoroutineDispatcher()
    private val pipelineScope      = CoroutineScope(SupervisorJob() + pipelineDispatcher)

    // ── P0/P1 translation selection ───────────────────────────────────────────
    private val localGlossToText: LocalGlossToText by lazy { LocalGlossToText(gloss2Text) }
    private val configStore: TranslationConfigStore by lazy { TranslationConfigStore(application) }
    @Volatile private var storedConfig = configStore.load()
    /** Serialises translations so sentences are produced/displayed in submission order. */
    private val translationMutex = Mutex()
    @Volatile private var router = makeRouter()
    private val network = application.getSystemService(ConnectivityManager::class.java)
    private var watcher: ConnectivityManager.NetworkCallback? = null
    private var calibration: kotlinx.coroutines.Job? = null
    private var controllerGeneration = 0L
    private var boundary = true
    private var manualCutoff = -1L
    @Volatile private var lastActivity = SystemClock.elapsedRealtime()
    @Volatile private var m3: AutoRecognition
    private var polling: kotlinx.coroutines.Job? = null
    private var foreground = false
    private var modelJob: kotlinx.coroutines.Job? = null

    // Loading must not block a sentence that can already run on the PC.
    private fun syncModel() {
        val previous = modelJob
        modelJob = viewModelScope.launch(Dispatchers.IO) {
            previous?.join()
            if (storedConfig.pipelineMode == "p2") {
                translationMutex.withLock {
                    if (storedConfig.pipelineMode == "p2") gloss2Text.close()
                }
            } else gloss2Text.initialize()
        }
    }

    private fun makeRouter() = TranslationRouter(RemoteConfig(
        storedConfig.remoteUrl, storedConfig.remoteToken, BuildConfig.REMOTE_MODEL_VERSION
    )).also { it.profile = PerformanceProfileStore(getApplication(), it.config).open() }

    private suspend fun calibrate(target: TranslationRouter, recognition: AutoRecognition) {
        val words = listOf("hungry", "water", "sleep", "food", "thankyou")
        val failed = mutableMapOf<String, Long>()
        while (kotlin.coroutines.coroutineContext.isActive && router === target) {
            delay(1200)
            val now = SystemClock.elapsedRealtime()
            val state = _state.value
            if (now - lastActivity < 4000 || state.isTranslating || state.handDetected ||
                state.pendingGlosses.isNotEmpty() || !translationMutex.tryLock()) continue
            try {
                val h = target.monitor.latest
                target.bindBackend(gloss2Text.backend, gloss2Text.generation)
                if (h != null) target.bindPC(h)
                for (part in listOf("m3-local", "m3-pc", "m5-pc", "m5-local")) {
                    if (now < (failed[part] ?: 0L)) continue
                    val pc = part.endsWith("pc")
                    try {
                        if (part.startsWith("m3")) {
                            if (recognition.calibrate(getApplication(), target.config, h, pc, PerfTrace.current)) break
                            continue
                        }
                        if (pc && (h == null || !h.m5Ready || now - h.at > 15000 || h.depth > 0)) continue
                        if (!pc && !gloss2Text.isAvailable) continue
                        val stats = target.profile.sample(target.key(pc))
                        val prewarm = !pc && stats.n >= 3 && shouldPrewarm(
                            target.profile.cold("local"), stats.mean, now - lastActivity)
                        if (stats.n >= 3 && !prewarm) continue
                        val runner = if (pc) RemoteGlossToText(target.config.copy(
                            connectTimeoutMs = 2000, readTimeoutMs = 10000)) else localGlossToText
                        val id = "cal-" + UUID.randomUUID()
                        val result = runner.translate(words, "friendly", PerfTrial(0L, ""), id, id, 1)
                        check(result.isRealSentence)
                        val first = target.profile.cold(if (pc) "cloud" else "local")
                        target.observe(5, result, pc, PerfTrial(0L, ""), id)
                        PerfTrace.event("calibration", PerfTrace.current, "module" to "m5", "pc" to pc, "first" to first, "prewarm" to prewarm,
                            "ms" to (result.clientMs ?: 0.0), "samples" to stats.n)
                    } catch (e: Exception) {
                        if (e is kotlinx.coroutines.CancellationException) throw e
                        failed[part] = SystemClock.elapsedRealtime() + 60000L
                        PerfTrace.event("calibration_error", PerfTrace.current, "part" to part,
                            "type" to e.javaClass.simpleName)
                    }
                    break
                }
            } finally { translationMutex.unlock() }
        }
    }

    fun setForeground(active: Boolean) {
        foreground = active
        polling?.cancel()
        val previousCalibration = calibration
        previousCalibration?.cancel()
        watcher?.let { network.unregisterNetworkCallback(it) }
        watcher = null
        val current = router
        if (active && storedConfig.pipelineMode == "auto") {
            if (!gloss2Text.isAvailable && modelJob?.isActive != true) syncModel()
            val recognition = m3
            watcher = object : ConnectivityManager.NetworkCallback() {
                override fun onAvailable(network: Network) = current.monitor.refresh()
                override fun onLost(network: Network) = current.monitor.refresh()
            }.also { network.registerDefaultNetworkCallback(it) }
            calibration = viewModelScope.launch(Dispatchers.IO) {
                previousCalibration?.join()
                try { calibrate(current, recognition) }
                finally { recognition.closeProbe() }
            }
            polling = viewModelScope.launch(Dispatchers.IO) {
                current.monitor.poll(current.config) { health ->
                    if (router === current && storedConfig.pipelineMode == "auto") {
                        _state.update { it.copy(decisionHealth = health, healthChecked = true) }
                    }
                }
            }
        }
    }
    private val appSessionId  = UUID.randomUUID().toString().take(8)
    /** Bumped on clear/cancel; responses from an older epoch are logged and dropped. */
    private val sessionEpoch  = AtomicLong(0L)

    private var perfSentenceSeq = 1L
    private var perfWordOrdinal = 0
    private var perfLastEpisode = -1L
    private var perfWordEnded = false
    private var lastStableLabel        = ""
    private var currentSign            = ""
    private var currentConf            = 0f
    private var currentTop3: List<Pair<String, Float>> = emptyList()
    private var lastRecognitionSerial  = -1L
    private var lastWordRecordedIndex  = -1
    private val classifierVersion: String by lazy {
        try {
            val raw = application.assets.open("model_meta.json")
                .bufferedReader().use { it.readText() }
            LandmarkLayout.modelVersion(JSONObject(raw), BuildConfig.CLASSIFIER_MODEL_VERSION)
        } catch (_: Exception) {
            BuildConfig.CLASSIFIER_MODEL_VERSION
        }
    }
    private var lastTranslatedSentence = ""
    private var lastFrameTimeMs        = 0L
    private val fpsSamples             = ArrayDeque<Float>(30)
    private var frameCount             = 0
    private var lastHandSeenMs         = 0L

    init {
        m3 = AutoRecognition(router.profile, classifierVersion)
        _state.update {
            it.copy(
                pipelineMode    = storedConfig.pipelineMode,
                lastM3Status    = if (storedConfig.pipelineMode == "p2") "starting" else "off",
            )
        }
        PerfTrace.begin("", "app_start")
        // P2 deliberately does not load the 2.58 GB Gemma model: M5 is remote.
        if (storedConfig.pipelineMode != "p2") {
            syncModel()
        }
        viewModelScope.launch(Dispatchers.IO) {
            _state.update { it.copy(history = loadHistory()) }
        }
    }

    // ── Public API ────────────────────────────────────────────────────────────

    fun onFrameProcessed(
        handResult: HandLandmarkerResult?,
        faceResult: FaceLandmarkerResult?,
        timestampMs: Long,
        imgW: Int = 720,
        imgH: Int = 1280,
        perf: PerfFrame = PerfFrame(PerfTrace.current, PerfTrace.now(), PerfTrace.now(), -1),
    ) {
        if (imgW > 0 && imgH > 0 && (_state.value.cameraWidth != imgW || _state.value.cameraHeight != imgH)) {
            _state.update { it.copy(cameraWidth = imgW, cameraHeight = imgH) }
        }
        pipelineScope.launch { processFrame(handResult, faceResult, timestampMs, perf) }
    }

    fun beginPerfTrial(expected: String) {
        // Clear first on the existing pipeline, then mark the new trial.
        clearBuffer()
        pipelineScope.launch {
            perfSentenceSeq = 1L
            perfWordOrdinal = 0
            perfLastEpisode = -1L
            PerfTrace.begin(expected)
        }
    }

    fun markPerfGestureEnd() { PerfTrace.event("manual_gesture_end") }

    /** Same isolated input and trigger as eval/static/prepare.py. */
    fun submitFixedFive() {
        if (!BuildConfig.TIMING_ENABLED || _state.value.isTranslating) return
        val submitted = PerfTrace.now()
        val trial = PerfTrace.current
        pipelineScope.launch {
            if (trial != PerfTrace.current || glossBuffer.currentGlosses().isNotEmpty()) return@launch
            val words = listOf("hungry", "water", "sleep", "food", "thankyou")
            startTranslation(words, "fixed_five", submitted, trial)
        }
    }

    fun manualTranslate() {
        val submittedNs = PerfTrace.now()
        val submittedTrial = PerfTrace.current
        pipelineScope.launch {
            manualCutoff = controller?.lastWindowId() ?: -1L
            controller?.suppressBefore(manualCutoff)
            boundary = true
            val glosses = glossBuffer.currentGlosses().also { glossBuffer.clear() }
            if (glosses.isEmpty()) return@launch
            startTranslation(glosses, "manual", submittedNs, submittedTrial)
        }
    }

    fun toggleMute() {
        _state.update { it.copy(isMuted = !it.isMuted) }
        if (_state.value.isMuted) tts.stop()
    }

    fun setStyle(style: String) { _state.update { it.copy(style = style) } }

    fun setPipelineMode(mode: String) {
        val normalized = when (mode) {
            "p0", "local"  -> "p0"
            "p1", "remote" -> "p1"
            "p2", "auto" -> mode
            else           -> "p0"
        }
        if (normalized == _state.value.pipelineMode) return
        stages.reset()
        storedConfig = storedConfig.copy(pipelineMode = normalized)
        configStore.savePipelineMode(normalized)
        sessionEpoch.incrementAndGet()
        controller?.invalidate()
        syncModel()
        setForeground(foreground)
        _state.update {
            it.copy(
                pipelineMode = normalized,
                autoTrace = null, m3Remote = null, m3Reason = "",
                decisionHealth = null, healthChecked = false,
                submittedGlosses = emptyList(), fixedInput = false,
                lastSource = "", lastStatus = "", translatedSentence = "",
                lastM3Status = if (normalized == "p2") "starting" else "off",
            )
        }
        PerfTrace.event("pipeline_mode", PerfTrace.current, "mode" to normalized)
        pipelineScope.launch {
            controller?.close()
            controller = null
            controllerMode = null
            boundary = true
            glossBuffer.clear()
            lastStableLabel = ""
            currentSign = ""
            currentConf = 0f
            currentTop3 = emptyList()
            lastRecognitionSerial = -1L
            lastWordRecordedIndex = -1
            ensureController(normalized)
            _state.update {
                it.copy(
                    currentSign = "", currentConf = 0f, top3 = emptyList(),
                    pendingGlosses = emptyList(),
                    lastM3Status = if (normalized == "p2") "ready" else "off",
                )
            }
        }
    }

    /** Saves the remote endpoint. Pass a blank token to keep the existing one. */
    fun updateRemoteSettings(url: String, token: String) {
        val previous = configStore.load()
        val newToken = token.trim().ifBlank {
            if (url.trim() == previous.remoteUrl) previous.remoteToken else ""
        }
        configStore.saveRemote(url.trim(), newToken)
        val next = configStore.load()
        if (next == storedConfig) return
        if (next.pipelineMode != "p0") clearBuffer()
        storedConfig = next
        router = makeRouter()
        m3 = AutoRecognition(router.profile, classifierVersion)
        setForeground(foreground)
        _state.update {
            it.copy(autoTrace = null, m3Reason = "", decisionHealth = null, healthChecked = false)
        }
    }

    fun remoteSettingsForDialog(): Pair<String, Boolean> =
        configStore.load().let { it.remoteUrl to it.remoteToken.isNotBlank() }

    /** Pipeline-thread only. Creates the controller matching the current mode. */
    private fun ensureController(mode: String): RecognitionController {
        val path = if (mode == "auto") {
            if (m3.policy.remote) "p2" else "p0"
        } else mode
        val existing = controller
        if (existing != null && controllerMode == path) return existing
        val generation = ++controllerGeneration
        existing?.invalidate()
        existing?.close()
        lastRecognitionSerial = -1L
        val created: RecognitionController = when (path) {
            "p2" -> RemoteRecognitionController(
                configProvider = {
                    val target = storedConfig
                    RemoteRecognitionConfig(
                        baseUrl = target.remoteUrl,
                        token = target.remoteToken,
                        modelVersion = classifierVersion,
                    )
                },
                sessionId = "$appSessionId-$generation",
                deliver = { event, ctx ->
                    pipelineScope.launch {
                        if (acceptsWindow(generation, controllerGeneration, ctx.recognitionEpoch,
                                controller?.currentEpoch(), event.windowId, manualCutoff, event.status == "no_hand")) {
                            handleRecognition(event, ctx)
                        }
                    }
                },
                onStatus = { status ->
                    pipelineScope.launch {
                        if (generation != controllerGeneration) return@launch
                        _state.update { it.copy(lastM3Status = status) }
                        if (_state.value.pipelineMode == "auto") {
                            if (status == "busy") m3.window(router.monitor.latest, true, 0.0, dropped = true)
                            if (status in listOf("timeout", "error", "unconfigured") || status.startsWith("http_")) {
                                m3.failure()
                                val reason = m3.decide(router.monitor.latest, PerfTrace.current)
                                _state.update { it.copy(m3Reason = reason) }
                                ensureController("auto")
                            }
                        }
                    }
                },
            )
            else -> LocalRecognitionController(getApplication()) { event, ctx ->
                handleRecognition(event, ctx)
            }
        }
        controller = created
        manualCutoff = -1L
        controllerMode = path
        _state.update { it.copy(m3Remote = path == "p2") }
        return created
    }

    /** Démarre / arrête l'écoute de la personne entendante. Appelé depuis le main thread. */
    fun toggleListening() {
        if (_state.value.isListening) {
            speechEngine.stopListening()
            _state.update { it.copy(isListening = false) }
        } else {
            _state.update { it.copy(heardText = "") }
            speechEngine.startListening(
                onPartial     = { text -> _state.update { it.copy(heardText = text) } },
                onResult      = { text -> _state.update { it.copy(heardText = text, isListening = false) } },
                onStateChange = { listening -> _state.update { it.copy(isListening = listening) } },
            )
        }
    }

    /** Rejoue vocalement une interprétation de l'historique. */
    fun replaySentence(sentence: String) {
        if (!_state.value.isMuted) tts.speak(sentence)
    }

    fun clearBuffer() {
        stages.reset()
        // Invalidate any in-flight sentence: its response belongs to an older session.
        sessionEpoch.incrementAndGet()
        controller?.invalidate()
        pipelineScope.launch {
            controller?.clear()
            boundary = true
            glossBuffer.clear()
            lastStableLabel        = ""
            lastTranslatedSentence = ""
            lastHandSeenMs         = 0L
            lastFrameTimeMs        = 0L
            fpsSamples.clear()
            frameCount             = 0
            currentSign            = ""
            currentConf            = 0f
            currentTop3            = emptyList()
            lastRecognitionSerial  = -1L
            lastWordRecordedIndex  = -1
            _state.update {
                it.copy(
                    currentSign = "", currentConf = 0f, top3 = emptyList(),
                    pendingGlosses = emptyList(), translatedSentence = "",
                    isTranslating = false, lastSource = "", lastStatus = "",
                    autoTrace = null, submittedGlosses = emptyList(),
                    fixedInput = false,
                    handDetected = false, fps = 0f,
                    detectedHands = emptyList(), faceDots = emptyList(),
                    lastM3Status = if (it.pipelineMode == "p2") "ready" else "off",
                )
            }
        }
    }

    // ── Pipeline ──────────────────────────────────────────────────────────────

    private fun processFrame(
        handResult: HandLandmarkerResult?,
        faceResult: FaceLandmarkerResult?,
        timestampMs: Long,
        perf: PerfFrame,
    ) {
        val processingNs = PerfTrace.now()
        val now = System.currentTimeMillis()
        if (lastFrameTimeMs > 0L) {
            fpsSamples.addLast(1000f / (now - lastFrameTimeMs).coerceAtLeast(1L))
            if (fpsSamples.size > 30) fpsSamples.removeFirst()
        }
        lastFrameTimeMs = now
        val avgFps = if (fpsSamples.isNotEmpty()) fpsSamples.average().toFloat() else 0f
        frameCount++

        val hasHand = HolisticAssembler.hasHand(handResult)
        if (BuildConfig.TIMING_ENABLED && hasHand && perf.episodeId != perfLastEpisode) {
            perfLastEpisode = perf.episodeId
            perfWordOrdinal++
            perfWordEnded = false
            PerfTrace.event("word_started", perf.trial,
                "sentence_id" to perfSentenceSeq, "word_index" to perfWordOrdinal,
                "episode_id" to perf.episodeId, "start_ns" to perf.firstHandNs.toString(),
                "hand_seen_ns" to perf.firstHandDetectedNs.toString())
        }
        if (!hasHand && perfWordOrdinal > 0 && !perfWordEnded) {
            perfWordEnded = true
            PerfTrace.event("word_hand_removed", perf.trial,
                "sentence_id" to perfSentenceSeq, "word_index" to perfWordOrdinal,
                "episode_id" to perf.episodeId, "removed_ns" to perf.observedNs.toString())
        }

        if (hasHand) lastActivity = SystemClock.elapsedRealtime()
        if (_state.value.pipelineMode == "auto") {
            val h = router.monitor.latest
            val emergency = m3.policy.remote && !m3.available(h)
            if (emergency || (boundary && hasHand)) {
                val reason = m3.decide(h, perf.trial)
                _state.update { it.copy(m3Reason = reason) }
                boundary = false
            }
        }
        val ctl = ensureController(_state.value.pipelineMode)
        val ctx = RecognitionContext(
            perf = perf,
            trial = perf.trial,
            sentenceId = perfSentenceSeq,
            wordIndex = perfWordOrdinal,
            submittedNs = processingNs,
            windowEndObservedNs = perf.observedNs,
            recognitionEpoch = ctl.currentEpoch(),
        )
        val frame = ctl.processFrame(handResult, faceResult, timestampMs, ctx)

        // Mise à jour du timer "main visible".
        if (hasHand) {
            lastHandSeenMs = now
        } else if (lastHandSeenMs > 0L && now - lastHandSeenMs >= 3_000L) {
            // Aucune main depuis 3 s → envoyer à Gemma si des mots sont en attente.
            ctl.endUtterance()
            boundary = true
            if (_state.value.pipelineMode == "auto") m3.flush(router.monitor.latest)
            val glosses = glossBuffer.currentGlosses()
            if (glosses.isNotEmpty()) {
                glossBuffer.clear()
                lastStableLabel = ""
                lastHandSeenMs  = 0L
                startTranslation(glosses, "auto")
            } else {
                lastHandSeenMs = 0L
            }
        }

        _state.update {
            it.copy(
                currentSign    = currentSign,
                currentConf    = currentConf,
                top3           = currentTop3,
                pendingGlosses = glossBuffer.currentGlosses(),
                handDetected   = hasHand,
                fps            = avgFps,
                detectedHands  = frame.detectedHands,
                faceDots       = frame.faceDots,
            )
        }
    }

    /**
     * M3 -> M4: shared by local inference (called synchronously on the pipeline
     * thread) and remote responses (posted to the pipeline dispatcher).
     */
    private fun handleRecognition(event: RecognitionEvent, ctx: RecognitionContext) {
        // A new local controller has no prediction until its first complete window.
        if (event.source == "local" && event.windowId == 0L) return
        if (event.inferred && event.hasHand && event.windowId > 0) {
            stages.classified(ctx.perf.timing, event.clientMs)
            PerfTrace.event("m3_result", ctx.trial, "source" to event.source, "window_id" to event.windowId,
                "client_ms" to event.clientMs, "bytes" to event.payloadBytes, "frame_id" to ctx.perf.frameId)
        }
        if (_state.value.pipelineMode == "auto" && event.inferred && event.hasHand && event.windowId > 0) {
            m3.window(router.monitor.latest, event.source == "remote", event.clientMs,
                event.payloadBytes, service = event.serverTotalMs, wait = event.serverQueueMs ?: 0.0)
        }
        if (!event.inferred) {
            _state.update { it.copy(lastM3Status = event.status) }
            return
        }
        if (event.topLabel.isNotEmpty()) {
            if (event.resultSerial == lastRecognitionSerial) return
            lastRecognitionSerial = event.resultSerial
        }

        currentSign = event.topLabel
        currentConf = event.topConf
        currentTop3 = event.top3

        if (BuildConfig.TIMING_ENABLED && currentSign.isNotEmpty()) {
            val callMs = if (event.source == "remote") {
                event.clientMs
            } else {
                (PerfTrace.now() - ctx.submittedNs) / 1e6
            }
            PerfTrace.event("recognition_result", ctx.trial,
                "frame_id" to ctx.perf.frameId, "label" to currentSign,
                "sentence_id" to ctx.sentenceId, "word_index" to ctx.wordIndex,
                "episode_id" to ctx.perf.episodeId,
                "confidence" to currentConf, "accepted_threshold" to (currentConf >= 0.5f),
                "source" to event.source, "window_id" to event.windowId,
                "frame_observed_ns" to ctx.windowEndObservedNs.toString(),
                "pipeline_queue_ms" to ((ctx.submittedNs - ctx.perf.observedNs) / 1e6),
                "classification_call_ms" to callMs)
            if (event.hasHand && currentConf >= 0.5f &&
                ctx.wordIndex > 0 && ctx.wordIndex != lastWordRecordedIndex
            ) {
                lastWordRecordedIndex = ctx.wordIndex
                PerfTrace.event("word_recognized", ctx.trial,
                    "sentence_id" to ctx.sentenceId, "word_index" to ctx.wordIndex,
                    "episode_id" to ctx.perf.episodeId, "label" to currentSign,
                    "confidence" to currentConf, "source" to event.source)
            }
        }

        // Seuil 50% : on n'accepte un nouveau signe que s'il est suffisamment confiant.
        if (currentSign.isNotEmpty() && currentConf >= 0.5f && currentSign != lastStableLabel) {
            if (lastStableLabel.isNotEmpty()) glossBuffer.push(lastStableLabel)
            stages.accepted(currentSign, ctx.perf.timing, event.clientMs)
            lastStableLabel = currentSign
        } else if (currentSign.isEmpty() && lastStableLabel.isNotEmpty()) {
            glossBuffer.push(lastStableLabel)
            lastStableLabel = ""
        }

        if (event.source == "remote") {
            _state.update {
                it.copy(
                    currentSign = currentSign,
                    currentConf = currentConf,
                    top3 = currentTop3,
                    pendingGlosses = glossBuffer.currentGlosses(),
                    lastM3Status = event.status,
                )
            }
        } else {
            _state.update {
                it.copy(
                    currentSign = currentSign,
                    currentConf = currentConf,
                    top3 = currentTop3,
                    pendingGlosses = glossBuffer.currentGlosses(),
                )
            }
        }
    }

    private fun startTranslation(
        glosses: List<String>, trigger: String,
        submittedNs: Long = PerfTrace.now(), trial: PerfTrial = PerfTrace.current,
    ) {
        val requestId = PerfTrace.nextRequest()
        val submittedStages = stages.submit(requestId, trigger, glosses,
            submittedNs.takeIf { it > 0 } ?: SystemClock.elapsedRealtimeNanos())
        val sentenceId = perfSentenceSeq
        val wordCount = if (trigger == "fixed_five") glosses.size else perfWordOrdinal
        perfSentenceSeq++
        perfWordOrdinal = 0
        PerfTrace.event("sentence_submitted", trial, "request_id" to requestId,
            "sentence_id" to sentenceId, "word_count" to wordCount,
            "trigger" to trigger, "submitted_ns" to submittedNs.toString(),
            "glosses" to glosses.joinToString(" "))
        val style = _state.value.style
        val mode = _state.value.pipelineMode
        lastActivity = SystemClock.elapsedRealtime()
        val remoteAtSubmit = controllerMode == "p2"
        val routeAtSubmit = router
        val submittedMs = if (submittedNs > 0L) submittedNs / 1_000_000L else android.os.SystemClock.elapsedRealtime()
        val epochAtSubmit = sessionEpoch.get()
        val sessionId = "$appSessionId-$epochAtSubmit"

        viewModelScope.launch(Dispatchers.Default) {
            // One translation at a time keeps sentence order stable (proposal 7.2).
            translationMutex.withLock {
                if (sessionEpoch.get() != epochAtSubmit) {
                    PerfTrace.event("stale_response", trial, "request_id" to requestId,
                        "reason" to "session_changed_before_start")
                    return@withLock
                }
                stages.generating(submittedStages)
                _state.update {
                    it.copy(isTranslating = true, autoTrace = null, translatedSentence = "",
                        lastSource = "", lastStatus = "", submittedGlosses = glosses.toList(),
                        fixedInput = trigger == "fixed_five", submittedRemoteM3 = remoteAtSubmit)
                }
                PerfTrace.event("generation_started", trial, "request_id" to requestId, "mode" to mode)

                val outcome = if (mode == "auto") {
                    routeAtSubmit.bindBackend(gloss2Text.backend, gloss2Text.generation)
                    routeAtSubmit.route(glosses.size, trial, requestId, submittedMs, localGlossToText,
                        remoteM3 = remoteAtSubmit,
                        run = { it.translate(glosses, style, trial, requestId, sessionId, sentenceId) },
                        show = { trace ->
                            if (sessionEpoch.get() == epochAtSubmit) {
                                _state.update { it.copy(autoTrace = trace) }
                            }
                        })
                } else runTranslation(mode, glosses, style, trial, requestId, sessionId, sentenceId)

                if (sessionEpoch.get() != epochAtSubmit) {
                    PerfTrace.event("stale_response", trial, "request_id" to requestId,
                        "reason" to "session_changed_after_response", "source" to outcome.source)
                    _state.update { it.copy(isTranslating = false) }
                    return@withLock
                }

                val returnedNs = SystemClock.elapsedRealtimeNanos()
                PerfTrace.event("sentence_returned", trial, "request_id" to requestId,
                    "text" to outcome.text, "source" to outcome.source,
                    "status" to outcome.status,
                    "submit_to_return_ms" to (PerfTrace.now() - submittedNs) / 1e6,
                    "client_ms" to (outcome.clientMs ?: -1.0),
                    "server_queue_ms" to (outcome.serverQueueMs ?: -1.0),
                    "server_inference_ms" to (outcome.serverInferenceMs ?: -1.0))

                val actualMs = if (submittedNs > 0) (returnedNs - submittedNs) / 1e6
                    else returnedNs / 1e6 - submittedMs
                stages.returned(requestId, actualMs, returnedNs, outcome.isRealSentence)
                val sentence = outcome.text
                if (sentence.isNotBlank()) {
                    val entry      = HistoryEntry(System.currentTimeMillis(), glosses, sentence)
                    val newHistory = (_state.value.history + entry).takeLast(20)
                    _state.update {
                        it.copy(
                            displayRequest = requestId,
                            translatedSentence = sentence,
                            isTranslating      = false,
                            history            = newHistory,
                            lastSource         = outcome.source,
                            lastStatus         = outcome.status,
                        )
                    }
                    viewModelScope.launch(Dispatchers.IO) { saveHistory(newHistory) }
                    // Speak real sentences only; never speak the raw-gloss fallback.
                    val speakable = outcome.isRealSentence &&
                        (outcome.source != "local" || gloss2Text.isAvailable)
                    if (speakable && sentence != lastTranslatedSentence) {
                        lastTranslatedSentence = sentence
                        if (!_state.value.isMuted) tts.speak(sentence, trial, requestId)
                    }
                } else {
                    // No sentence (remote failure with no local model): show the glosses.
                    _state.update {
                        it.copy(
                            isTranslating      = false,
                            displayRequest = requestId,
                            translatedSentence = glosses.joinToString(" ").uppercase(),
                            lastSource         = outcome.source,
                            lastStatus         = outcome.status,
                        )
                    }
                }
            }
        }
    }

    private suspend fun runTranslation(
        mode: String, glosses: List<String>, style: String,
        trial: PerfTrial, requestId: String, sessionId: String, sentenceIndex: Long,
    ): TranslationResult {
        if (mode == "p0") {
            return localGlossToText.translate(
                glosses, style, trial, requestId, sessionId, sentenceIndex
            )
        }

        val target = storedConfig
        val remote = RemoteGlossToText(
            RemoteConfig(
                url          = target.remoteUrl,
                token        = target.remoteToken,
                modelVersion = BuildConfig.REMOTE_MODEL_VERSION,
            )
        )
        val remoteResult = remote.translate(glosses, style, trial, requestId, sessionId, sentenceIndex)
        if (!remoteResult.isRemoteFailure) return remoteResult

        // P2 deliberately does not load the 2.58 GB local Gemma model, so there
        // is no local fallback: the existing raw-gloss branch is shown instead.
        if (mode == "p2") return remoteResult

        PerfTrace.event("remote_fallback", trial, "request_id" to requestId,
            "reason" to remoteResult.status, "error" to (remoteResult.error ?: ""))
        val local = localGlossToText.translate(
            glosses, style, trial, requestId, sessionId, sentenceIndex
        )
        return local.copy(source = "local_fallback")
    }

    // ── History persistence ───────────────────────────────────────────────────

    private fun loadHistory(): List<HistoryEntry> = try {
        if (!historyFile.exists()) emptyList()
        else {
            val arr = JSONArray(historyFile.readText())
            (0 until arr.length()).map { i ->
                val o  = arr.getJSONObject(i)
                val ga = o.getJSONArray("glosses")
                HistoryEntry(
                    id             = o.getLong("id"),
                    glosses        = (0 until ga.length()).map { j -> ga.getString(j) },
                    interpretation = o.getString("interpretation"),
                )
            }
        }
    } catch (_: Exception) { emptyList() }

    private fun saveHistory(history: List<HistoryEntry>) {
        try {
            val arr = JSONArray()
            history.forEach { e ->
                val o = JSONObject()
                o.put("id", e.id)
                val ga = JSONArray().also { a -> e.glosses.forEach { a.put(it) } }
                o.put("glosses", ga)
                o.put("interpretation", e.interpretation)
                arr.put(o)
            }
            historyFile.writeText(arr.toString())
        } catch (_: Exception) {}
    }

    // ── Lifecycle ─────────────────────────────────────────────────────────────

    override fun onCleared() {
        setForeground(false)
        super.onCleared()
        controller?.close()
        controller = null
        pipelineExecutor.shutdown()
        tts.shutdown()
        gloss2Text.close()
        speechEngine.destroy()
    }
}
