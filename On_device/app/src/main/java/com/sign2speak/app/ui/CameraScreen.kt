package com.sign2speak.app.ui

import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.text.input.PasswordVisualTransformation
import com.sign2speak.app.RemoteConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

import android.graphics.Bitmap
import android.net.Uri
import android.os.Handler
import android.os.Looper
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Image
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import com.sign2speak.app.FramePackSource
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.sign2speak.app.Stage
import com.sign2speak.app.StageTracker
import com.sign2speak.app.AppState
import com.sign2speak.app.BuildConfig
import com.sign2speak.app.CameraManager
import com.sign2speak.app.DetectedHand
import com.sign2speak.app.HistoryEntry
import com.sign2speak.app.LandmarkPoint
import com.sign2speak.app.MainViewModel
import com.sign2speak.app.Placement
import com.sign2speak.app.combination
import java.io.File

// ─── MediaPipe hand skeleton connections (21 keypoints) ──────────────────────
private val HAND_CONNECTIONS = listOf(
    0 to 1, 1 to 2, 2 to 3, 3 to 4,            // thumb
    0 to 5, 5 to 6, 6 to 7, 7 to 8,             // index
    0 to 9, 9 to 10, 10 to 11, 11 to 12,        // middle
    0 to 13, 13 to 14, 14 to 15, 15 to 16,      // ring
    0 to 17, 17 to 18, 18 to 19, 19 to 20,      // pinky
    5 to 9, 9 to 13, 13 to 17,                   // palm
)

// ─── Palette ──────────────────────────────────────────────────────────────────
private val Green  = Color(0xFF00E676)
private val Orange = Color(0xFFFF9800)
private val Cyan   = Color(0xFF00B0FF)
private val Yellow = Color(0xFFFFD600)
private val White  = Color.White
private val Gray   = Color(0xFFBDBDBD)
private val Dark   = Color(0xFF121212)
private val Scrim  = Color(0xB3000000)   // 70 % black

// ─── Root screen ─────────────────────────────────────────────────────────────

@Composable
fun CameraScreen(
    viewModel: MainViewModel,
    initialBinUri: Uri? = null,
    hasCameraPermission: Boolean = true,
    onRequestCameraPermission: () -> Unit = {},
) {
    val state by viewModel.state.collectAsState()
    LaunchedEffect(state.displayRequest) {
        if (state.displayRequest.isNotEmpty()) {
            androidx.compose.runtime.withFrameNanos { viewModel.stages.displayed(state.displayRequest) }
        }
    }
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val mainHandler = remember { Handler(Looper.getMainLooper()) }

    var activeBinUri by remember { mutableStateOf(initialBinUri) }
    var binRunCounter by remember { mutableStateOf(0) }
    var videoPreviewBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var binFileName by remember { mutableStateOf("") }
    var binFrameIdx by remember { mutableStateOf(0) }
    var binTotalFrames by remember { mutableStateOf(0) }
    var isBinPlaying by remember { mutableStateOf(false) }
    var binError by remember { mutableStateOf<String?>(null) }
    var showRemoteDialog by remember { mutableStateOf(false) }
    var showClipsDialog by remember { mutableStateOf(false) }
    val clipFiles = remember(showClipsDialog) {
        context.getExternalFilesDir(null)
            ?.listFiles { f -> f.isFile && f.name.endsWith(".bin", ignoreCase = true) }
            ?.sortedBy { it.name }
            ?: emptyList()
    }

    val filePickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            activeBinUri = uri
            binRunCounter++
        }
    }

    val cameraManager = remember {
        CameraManager(context, viewModel.stages) { hand, face, ts, imgW, imgH, perf ->
            viewModel.onFrameProcessed(hand, face, ts, imgW, imgH, perf)
        }
    }
    val framePackSource = remember {
        FramePackSource(
            context = context,
            stages = viewModel.stages,
            onFrame = { hand, face, ts, imgW, imgH, perf, bmp, idx, total ->
                viewModel.onFrameProcessed(hand, face, ts, imgW, imgH, perf)
                mainHandler.post {
                    videoPreviewBitmap = bmp
                    binFrameIdx = idx
                    binTotalFrames = total
                }
            },
            onStateChange = { name, playing, err ->
                mainHandler.post {
                    binFileName = name
                    isBinPlaying = playing
                    binError = err
                }
            },
        )
    }
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }

    LaunchedEffect(Unit) {
        cameraManager.initialize()
    }
    LaunchedEffect(activeBinUri, binRunCounter, hasCameraPermission) {
        val uri = activeBinUri
        if (uri != null) {
            cameraManager.stopCamera()
            videoPreviewBitmap = null
            binFrameIdx = 0
            binTotalFrames = 0
            binError = null
            viewModel.clearBuffer()
            framePackSource.start(uri)
        } else if (hasCameraPermission) {
            framePackSource.stop()
            videoPreviewBitmap = null
            binError = null
            viewModel.clearBuffer()
            cameraManager.startCamera(lifecycleOwner, previewView)
        } else {
            framePackSource.stop()
            cameraManager.stopCamera()
        }
    }
    DisposableEffect(Unit) {
        onDispose {
            cameraManager.close()
            framePackSource.close()
        }
    }

    val isBinMode = activeBinUri != null

    Box(modifier = Modifier.fillMaxSize().background(Dark)) {

        // ── 1. Camera preview or imported .bin frame preview ────────────────
        if (!isBinMode) {
            AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())
        } else {
            val previewBmp = videoPreviewBitmap
            if (previewBmp != null) {
                Image(
                    bitmap             = previewBmp.asImageBitmap(),
                    contentDescription = "Imported frame pack preview",
                    contentScale       = ContentScale.Fit,
                    modifier           = Modifier.fillMaxSize(),
                )
            }
        }

        // ── 2. Landmark skeleton overlay ─────────────────────────────────────
        LandmarkOverlay(
            detectedHands = state.detectedHands,
            faceDots      = state.faceDots,
            cameraWidth   = state.cameraWidth,
            cameraHeight  = state.cameraHeight,
            isCameraMode  = !isBinMode,
        )

        // ── 3. HUD ───────────────────────────────────────────────────────────
        Box(modifier = Modifier.fillMaxSize()) {

            // Top-left: status + history
            Column(
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .statusBarsPadding()
                    .padding(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                StatusPanel(state)
                StagePanel(viewModel.stages)
                if (BuildConfig.TIMING_ENABLED) PerfTestPanel(
                    viewModel = viewModel,
                    enabled = !state.isTranslating && state.pendingGlosses.isEmpty(),
                )
                HistoryPanel(state, viewModel::replaySentence)
            }

            // Top-right: .bin source controls + top-3 predictions
            Column(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .statusBarsPadding()
                    .padding(8.dp),
                horizontalAlignment = Alignment.End,
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                SourceControlPanel(
                    isBinMode      = isBinMode,
                    isBinPlaying   = isBinPlaying,
                    binFileName    = binFileName,
                    binFrameIdx    = binFrameIdx,
                    binTotalFrames = binTotalFrames,
                    binError       = binError,
                    onPickBin      = { filePickerLauncher.launch(arrayOf("*/*")) },
                    onReplayBin    = { binRunCounter++ },
                    onSwitchCamera = {
                        if (hasCameraPermission) activeBinUri = null
                        else onRequestCameraPermission()
                    },
                    onOpenClips = { showClipsDialog = true },
                )
                TranslationModePanel(
                    state        = state,
                    onSelect     = { viewModel.setPipelineMode(it) },
                    onConfigure  = { showRemoteDialog = true },
                )
            }

            // Top-center: heard text from hearing person
            if (state.isListening || state.heardText.isNotEmpty()) {
                HeardTextPanel(
                    text        = state.heardText,
                    isListening = state.isListening,
                    modifier    = Modifier
                        .align(Alignment.TopCenter)
                        .statusBarsPadding()
                        .padding(horizontal = 100.dp, vertical = 8.dp),
                )
            }

            // Current sign (large, center-bottom)
            if (state.currentSign.isNotEmpty()) {
                CurrentSignDisplay(
                    state = state,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(bottom = if (state.submittedGlosses.isNotEmpty()) 208.dp else 168.dp),
                )
            }

            // AI spinner
            if (state.isTranslating) {
                TranslatingSpinner(
                    modifier = Modifier
                        .align(Alignment.CenterEnd)
                        .padding(end = 12.dp),
                )
            }

            // Glosses + translation sentence
            BottomInfoPanel(
                state = state,
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .navigationBarsPadding()
                    .padding(bottom = 64.dp),
            )

            // Control bar
            ControlBar(
                state       = state,
                onMute      = { viewModel.toggleMute() },
                onStyle     = { viewModel.setStyle(it) },
                onTranslate = { viewModel.manualTranslate() },
                onClear     = { viewModel.clearBuffer() },
                onListen    = { viewModel.toggleListening() },
                modifier    = Modifier.align(Alignment.BottomCenter).navigationBarsPadding(),
            )

            if (showRemoteDialog) {
                RemoteSettingsDialog(
                    profile = viewModel::remoteSettingsForDialog,
                    onDismiss  = { showRemoteDialog = false },
                    onSave     = { url, token ->
                        viewModel.updateRemoteSettings(url, token)
                        showRemoteDialog = false
                    },
                )
            }

            if (showClipsDialog) {
                ClipLibraryDialog(
                    files       = clipFiles,
                    packageName = context.packageName,
                    onDismiss   = { showClipsDialog = false },
                    onPick      = { file ->
                        activeBinUri = Uri.fromFile(file)
                        binRunCounter++
                        showClipsDialog = false
                    },
                )
            }
        }
    }
}

// ─── Landmark skeleton Canvas ─────────────────────────────────────────────────

@Composable
private fun LandmarkOverlay(
    detectedHands: List<DetectedHand>,
    faceDots     : List<LandmarkPoint>,
    cameraWidth  : Int,
    cameraHeight : Int,
    isCameraMode : Boolean,
) {
    Canvas(modifier = Modifier.fillMaxSize()) {
        val w = size.width
        val h = size.height

        fun lmToScreen(lm: LandmarkPoint): Offset {
            return if (isCameraMode) {
                // FILL_CENTER — calcul toujours en espace portrait (narrow×tall)
                // pour être robuste quelle que soit l'orientation du bitmap caméra.
                val camNarrow = minOf(cameraWidth, cameraHeight).toFloat()  // 720
                val camTall   = maxOf(cameraWidth, cameraHeight).toFloat()  // 1280
                val scale = maxOf(w / camNarrow, h / camTall)
                val dispW = camNarrow * scale   // ex. 1350 sur écran 1080×2400
                val dispH = camTall   * scale   // ex. 2400
                val cropX = (dispW - w) / 2f   // ex. 135 px — utilisé pour compenser le crop FILL_CENTER
                // (1-lm.x) : miroir caméra frontale sur axe X
                Offset((1f - lm.x) * dispW - cropX, lm.y * dispH)
            } else {
                // Mode .bin : Image utilise ContentScale.Fit sans miroir
                val srcW = cameraWidth.toFloat().coerceAtLeast(1f)
                val srcH = cameraHeight.toFloat().coerceAtLeast(1f)
                val scale = minOf(w / srcW, h / srcH)
                val dispW = srcW * scale
                val dispH = srcH * scale
                val offsetX = (w - dispW) / 2f
                val offsetY = (h - dispH) / 2f
                Offset(offsetX + lm.x * dispW, offsetY + lm.y * dispH)
            }
        }

        // Face: lip, nose, eye dots (cyan)
        faceDots.forEach { pt ->
            drawCircle(
                color  = Cyan.copy(alpha = 0.75f),
                radius = 3.dp.toPx(),
                center = lmToScreen(pt),
            )
        }

        // Hands: skeleton + joints
        detectedHands.forEach { hand ->
            val baseColor = if (hand.isLeft) Green else Orange
            val pts = hand.points

            // Bones
            HAND_CONNECTIONS.forEach { (i, j) ->
                if (i < pts.size && j < pts.size) {
                    drawLine(
                        color       = baseColor.copy(alpha = 0.65f),
                        start       = lmToScreen(pts[i]),
                        end         = lmToScreen(pts[j]),
                        strokeWidth = 3.dp.toPx(),
                    )
                }
            }

            // Joints: filled circle + white centre
            pts.forEach { pt ->
                val center = lmToScreen(pt)
                drawCircle(baseColor, radius = 6.dp.toPx(), center = center)
                drawCircle(White.copy(alpha = 0.7f), radius = 2.5.dp.toPx(), center = center)
            }
        }
    }
}

// ─── Status panel (top-left) ──────────────────────────────────────────────────

@Composable
private fun StagePanel(tracker: StageTracker) {
    val step by tracker.state.collectAsState()
    val heading = when (step.current) {
        Stage.FRAME -> "M1  Preparing frame"
        Stage.LANDMARKS -> "M2  Detecting landmarks"
        Stage.CLASSIFY -> "M3  Classifying"
        Stage.SEGMENT -> "M4  Collecting words"
        Stage.GENERATE -> "M5  Generating"
        Stage.DISPLAY -> "M6  Rendering"
        Stage.DONE -> if (step.failed) "Finished · No sentence" else "Complete"
    }
    Column(
        Modifier.widthIn(max = minOf(212f, LocalConfiguration.current.screenWidthDp * .39f).dp)
            .background(Scrim, RoundedCornerShape(8.dp)).padding(8.dp),
        verticalArrangement = Arrangement.spacedBy(3.dp),
    ) {
        Text(heading, color = if (step.failed) Orange else if (step.current == Stage.DONE) Green else Cyan,
            fontWeight = FontWeight.Bold, fontSize = 12.sp, lineHeight = 15.sp)
        if (step.fixed) {
            Text("Fixed input · M1–M4 skipped", color = Gray, fontSize = 10.sp, lineHeight = 13.sp)
        } else {
            TimingRow("Word · ms", listOf("M1", "M2", "M3"), Gray)
            val scroll = rememberScrollState()
            LaunchedEffect(step.words.size, scroll.maxValue) { scroll.scrollTo(scroll.maxValue) }
            Column(Modifier.heightIn(max = 104.dp).verticalScroll(scroll)) {
                for (word in step.words) {
                    WordRow(word.label.uppercase(), word.frame, word.windowMs, Green)
                }
                if (step.words.isEmpty() || step.current == Stage.CLASSIFY) {
                    WordRow("Live", step.frame, step.windowMs, Cyan, step.preparedMs)
                }
            }
            StageTime("M4  Buffer", step.segmentMs, step.current == Stage.SEGMENT)
        }
        StageTime("M5  Generate", step.generateMs, step.current == Stage.GENERATE)
        StageTime("M6  Display", step.displayMs, step.current == Stage.DISPLAY)
        StageTime("Total", step.totalMs, false, true)
    }
}

private fun elapsedText(ms: Double?): String = when {
    ms == null -> "—"
    ms < .1 -> "<0.1"
    ms >= 100 -> "%.0f".format(java.util.Locale.US, ms)
    else -> "%.1f".format(java.util.Locale.US, ms)
}

@Composable
private fun WordRow(label: String, frame: com.sign2speak.app.FrameTiming?, window: Double?, color: Color, prepared: Double? = null) {
    TimingRow(label, listOf(
        elapsedText(frame?.let { (it.ready - it.start) / 1e6 } ?: prepared),
        elapsedText(frame?.let { (it.detected - it.ready) / 1e6 }),
        elapsedText(window),
    ), color)
}

@Composable
private fun TimingRow(label: String, values: List<String>, color: Color) {
    Row(Modifier.fillMaxWidth()) {
        Text(label, Modifier.weight(1.85f), color = color, fontSize = 10.sp, lineHeight = 14.sp,
            maxLines = 1, overflow = TextOverflow.Ellipsis)
        for (value in values) {
            Text(value, Modifier.weight(1f), color = color, textAlign = TextAlign.End,
                fontSize = 10.sp, lineHeight = 14.sp, maxLines = 1)
        }
    }
}

@Composable
private fun StageTime(label: String, ms: Double?, active: Boolean, total: Boolean = false) {
    val weight = if (total) FontWeight.Bold else FontWeight.Normal
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, color = if (active) Cyan else White, fontSize = 11.sp, lineHeight = 14.sp, fontWeight = weight)
        Text(if (ms != null) elapsedText(ms) + " ms" else if (active) "…" else "—",
            color = if (ms != null) Green else Gray, fontSize = 11.sp, lineHeight = 14.sp, fontWeight = weight)
    }
}

@Composable
private fun StatusPanel(state: AppState) {
    Column(
        modifier = Modifier
            .background(Scrim, RoundedCornerShape(8.dp))
            .padding(horizontal = 10.dp, vertical = 6.dp),
    ) {
        Text("FPS: ${state.fps.toInt()}", color = Green, fontSize = 13.sp, fontWeight = FontWeight.Medium)

        // Hand present indicator
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(
                modifier = Modifier.size(8.dp).clip(CircleShape)
                    .background(if (state.handDetected) Green else Color.Red)
            )
            Spacer(Modifier.width(4.dp))
            Text(
                text  = if (state.handDetected) "HAND" else "NO HAND",
                color = if (state.handDetected) Green else Gray,
                fontSize = 12.sp,
            )
        }


    }
}

// ─── Source control panel (.bin import / camera switch) ──────────────────────

@Composable
private fun SourceControlPanel(
    isBinMode: Boolean,
    isBinPlaying: Boolean,
    binFileName: String,
    binFrameIdx: Int,
    binTotalFrames: Int,
    binError: String?,
    onPickBin: () -> Unit,
    onReplayBin: () -> Unit,
    onSwitchCamera: () -> Unit,
    onOpenClips: () -> Unit,
) {
    Column(
        modifier = Modifier
            .background(Scrim, RoundedCornerShape(8.dp))
            .padding(horizontal = 8.dp, vertical = 6.dp),
        horizontalAlignment = Alignment.End,
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Row(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .background(Color(0xFF00695C), RoundedCornerShape(6.dp))
                    .clickable { onPickBin() }
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            ) {
                Text(".BIN", color = White, fontSize = 11.sp, fontWeight = FontWeight.Bold)
            }
            Box(
                modifier = Modifier
                    .background(Color(0xFF283593), RoundedCornerShape(6.dp))
                    .clickable { onOpenClips() }
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            ) {
                Text("CLIPS", color = White, fontSize = 11.sp, fontWeight = FontWeight.Bold)
            }

            if (isBinMode) {
                if (!isBinPlaying) {
                    Box(
                        modifier = Modifier
                            .background(Color(0xFF1565C0), RoundedCornerShape(6.dp))
                            .clickable { onReplayBin() }
                            .padding(horizontal = 8.dp, vertical = 4.dp),
                    ) {
                        Text("REPLAY", color = White, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                    }
                }
                Box(
                    modifier = Modifier
                        .background(Color(0xFF37474F), RoundedCornerShape(6.dp))
                        .clickable { onSwitchCamera() }
                        .padding(horizontal = 8.dp, vertical = 4.dp),
                ) {
                    Text("CAM", color = White, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                }
            }
        }

        if (isBinMode) {
            val statusLine = when {
                binError != null -> binError
                binTotalFrames > 0 -> "$binFileName ($binFrameIdx/$binTotalFrames)"
                else -> binFileName.ifEmpty { "Loading .bin…" }
            }
            Text(
                text = statusLine,
                color = if (binError != null) Color(0xFFEF5350) else Cyan,
                fontSize = 10.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.widthIn(max = 180.dp),
            )
        }
    }
}

// ─── Current sign ─────────────────────────────────────────────────────────────

@Composable
private fun CurrentSignDisplay(state: AppState, modifier: Modifier) {
    val color = when {
        state.currentConf > 0.5f -> Green
        state.currentConf > 0.3f -> Yellow
        else                     -> Orange
    }
    Box(
        modifier = modifier
            .background(Scrim, RoundedCornerShape(12.dp))
            .padding(horizontal = 24.dp, vertical = 10.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text(
                text       = state.currentSign.uppercase(),
                color      = color,
                fontSize   = 32.sp,
                lineHeight = 36.sp,
                fontWeight = FontWeight.ExtraBold,
            )
            Text(
                text     = "${(state.currentConf * 100).toInt()}%",
                color    = color.copy(alpha = 0.8f),
                fontSize = 18.sp,
            )
        }
    }
}

// ─── AI spinner ───────────────────────────────────────────────────────────────

@Composable
private fun TranslatingSpinner(modifier: Modifier) {
    val rot by rememberInfiniteTransition(label = "spin").animateFloat(
        initialValue = 0f, targetValue = 360f,
        animationSpec = infiniteRepeatable(tween(900, easing = LinearEasing), RepeatMode.Restart),
        label = "rot",
    )
    Box(
        modifier = modifier.size(36.dp).background(Scrim, CircleShape),
        contentAlignment = Alignment.Center,
    ) {
        CircularProgressIndicator(Modifier.size(28.dp).rotate(rot), color = Cyan, strokeWidth = 3.dp)
        Text("AI", color = Cyan, fontSize = 8.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun HistoryPanel(state: AppState, onReplay: (String) -> Unit) {
    // Only exclude the result already shown at the bottom. Repeated trials remain distinct.
    val previous = remember(state.history, state.translatedSentence, state.submittedGlosses) {
        val latest = state.history.lastOrNull()
        val shown = latest != null && latest.interpretation == state.translatedSentence &&
            latest.glosses == state.submittedGlosses
        if (shown) state.history.dropLast(1).asReversed() else state.history.asReversed()
    }
    if (previous.isEmpty()) return
    val screen = LocalConfiguration.current
    var expanded by remember { mutableStateOf(screen.screenHeightDp >= 650) }
    val list = rememberLazyListState()
    LaunchedEffect(previous.first().id, expanded) {
        if (expanded) list.scrollToItem(0)
    }
    Column(
        Modifier.width(minOf(212f, screen.screenWidthDp * .39f).dp)
            .background(Scrim, RoundedCornerShape(8.dp)),
    ) {
        Row(
            Modifier.fillMaxWidth().clickable { expanded = !expanded }
                .padding(horizontal = 8.dp, vertical = 6.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("History · ${previous.size}", color = White, fontSize = 12.sp,
                lineHeight = 16.sp, fontWeight = FontWeight.Bold)
            Text(if (expanded) "Hide  ▴" else "Show  ▾", color = Cyan, fontSize = 11.sp,
                lineHeight = 16.sp)
        }
        if (expanded) {
            LazyColumn(
                state = list,
                modifier = Modifier.fillMaxWidth().heightIn(max = when {
                    screen.screenHeightDp >= 960 -> 166.dp
                    screen.screenHeightDp >= 760 -> 116.dp
                    else -> 86.dp
                }),
                contentPadding = PaddingValues(horizontal = 8.dp),
            ) {
                items(previous, key = { it.id }) { entry ->
                    HistoryRow(entry, state.isMuted, onReplay)
                }
            }
        }
    }
}

@Composable
private fun HistoryRow(entry: HistoryEntry, muted: Boolean, onReplay: (String) -> Unit) {
    val time = remember(entry.id) {
        java.text.SimpleDateFormat("HH:mm:ss", java.util.Locale.US).format(java.util.Date(entry.id))
    }
    Column(Modifier.fillMaxWidth().padding(bottom = 7.dp)) {
        Spacer(Modifier.fillMaxWidth().height(1.dp).background(White.copy(alpha = .16f)))
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(time, color = Gray, fontSize = 10.sp, lineHeight = 12.sp, modifier = Modifier.weight(1f))
            Box(
                Modifier.size(28.dp).padding(2.dp)
                    .background(if (muted) Color.DarkGray else Color(0xFF0D47A1), CircleShape)
                    .clickable(enabled = !muted, onClickLabel = "Replay sentence") {
                        onReplay(entry.interpretation)
                    },
                contentAlignment = Alignment.Center,
            ) {
                Text("▶", color = if (muted) Gray else White, fontSize = 10.sp, lineHeight = 12.sp)
            }
        }
        Text(entry.glosses.joinToString(" · ").uppercase(), color = Cyan,
            fontWeight = FontWeight.Bold, fontSize = 10.sp, lineHeight = 13.sp)
        Text(entry.interpretation, color = White, fontSize = 11.sp, lineHeight = 14.sp)
    }
}

// ─── Bottom info panel (glosses + translation) ────────────────────────────────

@Composable
private fun BottomInfoPanel(state: AppState, modifier: Modifier) {
    Column(
        modifier = modifier.fillMaxWidth().padding(horizontal = 12.dp),
        horizontalAlignment = Alignment.Start,
    ) {
        if (state.submittedGlosses.isNotEmpty()) {
            Text(
                text = if (state.fixedInput) "FIXED M5 (M3 bypassed)" else "SUBMITTED GLOSSES",
                color = Cyan, fontWeight = FontWeight.Bold, fontSize = 10.sp,
                modifier = Modifier.fillMaxWidth().background(Scrim, RoundedCornerShape(6.dp))
                    .padding(horizontal = 8.dp, vertical = 3.dp),
            )
            Text(
                text = state.submittedGlosses.joinToString("  ").uppercase(),
                color = White, fontSize = 16.sp, fontWeight = FontWeight.Medium,
                maxLines = 2, overflow = TextOverflow.Ellipsis,
                modifier = Modifier.fillMaxWidth().background(Scrim, RoundedCornerShape(6.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
            Spacer(Modifier.height(4.dp))
        }
        if (state.pendingGlosses.isNotEmpty()) {
            Text(
                text       = state.pendingGlosses.joinToString("  ").uppercase(),
                color      = White,
                fontSize   = 16.sp,
                fontWeight = FontWeight.Medium,
                maxLines   = 2,
                overflow   = TextOverflow.Ellipsis,
                modifier   = Modifier
                    .fillMaxWidth()
                    .background(Scrim, RoundedCornerShape(6.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
            Spacer(Modifier.height(4.dp))
        }
        if (state.translatedSentence.isNotEmpty()) {
            Text(
                text       = state.translatedSentence,
                color      = Green,
                fontSize   = 15.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines   = 2,
                overflow   = TextOverflow.Ellipsis,
                modifier   = Modifier
                    .fillMaxWidth()
                    .background(Scrim, RoundedCornerShape(6.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
        }
    }
}

// ─── Heard text panel (top-center) — texte de la personne entendante ─────────

@Composable
private fun HeardTextPanel(text: String, isListening: Boolean, modifier: Modifier) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .background(Scrim, RoundedCornerShape(10.dp))
            .padding(horizontal = 12.dp, vertical = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            if (isListening && text.isEmpty()) {
                Text(
                    text       = "Listening…",
                    color      = Cyan,
                    fontSize   = 13.sp,
                    fontWeight = FontWeight.Medium,
                    textAlign  = TextAlign.Center,
                )
            }
            if (text.isNotEmpty()) {
                Text(
                    text       = text,
                    color      = White,
                    fontSize   = 16.sp,
                    fontWeight = FontWeight.SemiBold,
                    textAlign  = TextAlign.Center,
                    maxLines   = 3,
                    overflow   = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

// ─── Pipeline mode (P0 local / P1 remote G2T / P2 remote M3+G2T) ─────────────

@Composable
private fun TranslationModePanel(
    state: AppState,
    onSelect: (String) -> Unit,
    onConfigure: () -> Unit,
) {
    val mode = state.pipelineMode
    val auto = mode == "auto"
    val trace = state.autoTrace
    val m3Cloud = if (auto) state.m3Remote == true else mode == "p2"
    val m5Choice = if (auto) trace?.plan?.placement else if (mode == "p0") Placement.LOCAL else Placement.CLOUD
    val actualPlacement = when (state.lastSource) {
        "remote" -> Placement.CLOUD
        "local", "local_fallback" -> Placement.LOCAL
        else -> null
    }
    val fallback = state.lastSource == "local_fallback" || trace?.fallback == true
    val generated = state.lastStatus == "generated"
    val completed = state.lastStatus.isNotEmpty()
    val resultPlacement = actualPlacement ?: m5Choice
    val partition = if (!auto) mode.uppercase() else if (resultPlacement == null ||
        resultPlacement == Placement.NONE || (completed && !generated)) "—"
        else combination(state.submittedRemoteM3, resultPlacement == Placement.CLOUD).uppercase()
    val health = state.decisionHealth
    val healthLabel = when {
        !state.healthChecked -> "Checking"
        health == null -> "Offline"
        !health.m5Ready -> "Not ready"
        else -> "Online"
    }
    val panelWidth = minOf(246f, LocalConfiguration.current.screenWidthDp * .59f).dp

    Column(
        modifier = Modifier.widthIn(max = panelWidth)
            .background(Scrim, RoundedCornerShape(8.dp))
            .padding(horizontal = 8.dp, vertical = 6.dp),
        verticalArrangement = Arrangement.spacedBy(3.dp),
    ) {
        Row(horizontalArrangement = Arrangement.spacedBy(3.dp), verticalAlignment = Alignment.CenterVertically) {
            ModeChip("AUTO", auto, Color(0xFF0069A6)) { onSelect("auto") }
            ModeChip("P0", mode == "p0", Color(0xFF316A4C)) { onSelect("p0") }
            ModeChip("P1", mode == "p1", Color(0xFF285BA1)) { onSelect("p1") }
            ModeChip("P2", mode == "p2", Color(0xFF285BA1)) { onSelect("p2") }
            ModeChip("Cloud", false, Cyan, onConfigure)
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(5.dp)) {
            Column(modifier = Modifier.weight(1f)) {
                Text("M3 Classification", color = Gray, fontSize = 10.sp, lineHeight = 12.sp, maxLines = 1)
                Text(
                    if (auto && state.m3Remote == null) "WAITING" else if (m3Cloud) "CLOUD" else "LOCAL",
                    color = if (auto && state.m3Remote == null) Gray else if (m3Cloud) Cyan else Green,
                    fontSize = 16.sp, lineHeight = 18.sp, fontWeight = FontWeight.Bold, maxLines = 1,
                )
            }
            Column(modifier = Modifier.weight(1f)) {
                Text("M5 Generation", color = Gray, fontSize = 10.sp, lineHeight = 12.sp, maxLines = 1)
                Text(
                    if (fallback) "LOCAL ↩" else m5Choice?.name ?: "WAITING",
                    color = if (fallback) Orange else placementColor(m5Choice),
                    fontSize = 16.sp, lineHeight = 18.sp, fontWeight = FontWeight.Bold, maxLines = 1,
                )
            }
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(if (auto) "AUTO 3.0 · $partition" else "Partition $partition",
                color = White, fontSize = 12.sp, lineHeight = 14.sp, fontWeight = FontWeight.Bold)
            Text(
                when {
                    state.isTranslating -> "Running"
                    generated -> "Generated"
                    completed -> "Failed"
                    else -> "Ready"
                },
                color = if (fallback || (completed && !generated)) Orange else if (generated) Green else Gray,
                fontSize = 11.sp, lineHeight = 13.sp,
            )
        }
        if (auto) {
            Text("Decision: ${trace?.plan?.reason ?: "Awaiting input"}",
                color = White, fontSize = 11.sp, lineHeight = 13.sp, maxLines = 2)
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("Est. local ${formatMs(trace?.estimate?.local)}", color = Green, fontSize = 11.sp, lineHeight = 13.sp)
                Text("Est. cloud ${formatMs(trace?.estimate?.cloud)}", color = Cyan, fontSize = 11.sp, lineHeight = 13.sp)
            }
            Text("Cloud $healthLabel · RTT ${formatMs(health?.rtt)} · Queue ${health?.depth ?: "—"}",
                color = if (healthLabel == "Online") Cyan else if (state.healthChecked) Orange else Gray,
                fontSize = 10.sp, lineHeight = 12.sp, maxLines = 2)
            if (fallback) {
                Text("Fallback: CLOUD → LOCAL", color = Orange, fontSize = 11.sp, lineHeight = 13.sp, fontWeight = FontWeight.Bold)
            } else {
                Text("No fallback", color = Gray, fontSize = 10.sp, lineHeight = 12.sp)
            }
        } else if (completed && actualPlacement != null) {
            Text("Executed ${actualPlacement.name}", color = if (fallback) Orange else White,
                fontSize = 11.sp, lineHeight = 13.sp)
        }
        if (auto && state.m3Reason.isNotBlank()) {
            Text("M3 · ${state.m3Reason}", color = Gray, fontSize = 10.sp, lineHeight = 12.sp)
        } else if (m3Cloud && state.lastM3Status != "off") {
            Text("M3: ${state.lastM3Status}", color = Gray, fontSize = 10.sp, lineHeight = 12.sp)
        }
    }
}

private fun formatMs(ms: Double?): String =
    if (ms == null || !ms.isFinite() || ms < 0) "—" else "${ms.toInt()} ms"

private fun placementColor(placement: Placement?): Color = when (placement) {
    Placement.LOCAL -> Green
    Placement.CLOUD -> Cyan
    Placement.NONE -> Orange
    null -> Gray
}

@Composable
private fun ModeChip(
    label       : String,
    active      : Boolean,
    activeColor : Color,
    onClick     : () -> Unit,
) {
    Box(
        modifier = Modifier
            .background(
                if (active) activeColor else Color(0xFF263238),
                RoundedCornerShape(6.dp),
            )
            .clickable { onClick() }
            .padding(horizontal = 7.dp, vertical = 4.dp),
    ) {
        Text(
            text       = label,
            color      = White,
            fontSize   = 10.sp,
            lineHeight = 12.sp,
            fontWeight = FontWeight.Bold,
        )
    }
}

@Composable
private fun RemoteSettingsDialog(
    profile: () -> Pair<String, Boolean>,
    onDismiss : () -> Unit,
    onSave    : (String, String) -> Unit,
) {
    val (initialUrl, hasToken) = remember { profile() }
    var url by remember { mutableStateOf(initialUrl) }
    var token by remember { mutableStateOf("") }
    var status by remember(url) { mutableStateOf("") }
    val scope = rememberCoroutineScope()
    val base = RemoteConfig(url, "").baseUrl()
    val valid = runCatching {
        val endpoint = URL(base)
        endpoint.protocol in listOf("http", "https") && endpoint.host.isNotBlank() &&
            endpoint.userInfo == null && endpoint.query == null && endpoint.ref == null
    }.getOrDefault(false)
    val keep = hasToken && url.trim() == initialUrl

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Cloud (Windows PC)") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    value         = url,
                    onValueChange = { url = it },
                    label         = { Text("Base URL") },
                    singleLine    = true,
                )
                OutlinedTextField(
                    value         = token,
                    onValueChange = { token = it },
                    label         = { Text(if (keep) "Token (blank = keep)" else "Token") },
                    visualTransformation = PasswordVisualTransformation(),
                    singleLine    = true,
                )
                TextButton(enabled = valid && status != "Checking…", onClick = {
                    status = "Checking…"
                    scope.launch { status = checkServer(base) }
                }) { Text("CHECK SERVER") }
                Text(status.ifEmpty { "Checks model readiness only. Use HTTP on trusted networks." },
                    fontSize = 12.sp)
            }
        },
        confirmButton = {
            TextButton(enabled = valid && (keep || token.isNotBlank()),
                onClick = { onSave(url, token) }) { Text("SAVE") }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("CANCEL") }
        },
    )
}

private suspend fun checkServer(base: String): String = withContext(Dispatchers.IO) {
    try {
        val start = android.os.SystemClock.elapsedRealtime()
        val conn = URL("$base/healthz").openConnection() as HttpURLConnection
        try {
            conn.connectTimeout = 3000
            conn.readTimeout = 3000
            conn.instanceFollowRedirects = false
            val health = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
            val elapsed = android.os.SystemClock.elapsedRealtime() - start
            val g2t = if (health.optBoolean("model_loaded")) health.optString("backend").uppercase() else "not ready"
            val m3 = if (health.optBoolean("classifier_loaded")) "ready" else "not ready"
            "M5: $g2t · M3: $m3 · HTTP: $elapsed ms"
        } finally {
            conn.disconnect()
        }
    } catch (e: Exception) {
        "Health check failed: ${e.javaClass.simpleName}"
    }
}

// ─── Local clip library (bypasses the system file picker) ────────────────────

@Composable
private fun ClipLibraryDialog(
    files      : List<File>,
    packageName: String,
    onDismiss  : () -> Unit,
    onPick     : (File) -> Unit,
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Local test clips") },
        text = {
            if (files.isEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("No .bin files in the app folder.", color = Gray, fontSize = 13.sp)
                    Text(
                        "adb push <clip>.bin /sdcard/Android/data/$packageName/files/",
                        color = Cyan,
                        fontSize = 11.sp,
                    )
                }
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    files.forEach { file ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable { onPick(file) }
                                .padding(vertical = 8.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = file.name,
                                color = White,
                                fontSize = 13.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                text = "${file.length() / (1024 * 1024)} MB",
                                color = Gray,
                                fontSize = 11.sp,
                                modifier = Modifier.padding(start = 8.dp),
                            )
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("CLOSE") } },
    )
}

// ─── Control bar ─────────────────────────────────────────────────────────────

@Composable
private fun ControlBar(
    state      : AppState,
    onMute     : () -> Unit,
    onStyle    : (String) -> Unit,
    onTranslate: () -> Unit,
    onClear    : () -> Unit,
    onListen   : () -> Unit,
    modifier   : Modifier,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .background(Scrim)
            .padding(horizontal = 10.dp, vertical = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        BarBtn(
            label   = if (state.isMuted) "MUTE" else "SPK",
            onClick = onMute,
            color   = if (state.isMuted) Color(0xFF424242) else Color(0xFF1B5E20),
        )

        // MIC button — red pulsing when active
        BarBtn(
            label   = if (state.isListening) "● MIC" else "MIC",
            onClick = onListen,
            color   = if (state.isListening) Color(0xFFB71C1C) else Color(0xFF4A148C),
            bold    = state.isListening,
        )

        listOf("professional" to "P", "friendly" to "F", "simple" to "S").forEach { (key, lbl) ->
            BarBtn(
                label   = lbl,
                onClick = { onStyle(key) },
                color   = if (state.style == key) Color(0xFF1565C0) else Color(0xFF263238),
                bold    = state.style == key,
            )
        }

        BarBtn(
            label   = "TRANS",
            onClick = onTranslate,
            color   = if (state.pendingGlosses.isNotEmpty()) Color(0xFF6A1B9A) else Color(0xFF263238),
            enabled = state.pendingGlosses.isNotEmpty() && !state.isTranslating,
        )

        BarBtn(label = "CLR", onClick = onClear, color = Color(0xFF4E342E))
    }
}

@Composable
private fun RowScope.BarBtn(
    label  : String,
    onClick: () -> Unit,
    color  : Color,
    bold   : Boolean = false,
    enabled: Boolean = true,
) {
    Button(
        onClick  = onClick,
        enabled  = enabled,
        colors   = ButtonDefaults.buttonColors(
            containerColor         = color,
            disabledContainerColor = color.copy(alpha = 0.35f),
        ),
        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 4.dp),
        modifier = Modifier.weight(1f).height(36.dp),
    ) {
        Text(
            text       = label,
            fontSize   = 10.sp,
            fontWeight = if (bold) FontWeight.ExtraBold else FontWeight.Bold,
            color      = White,
            maxLines   = 1,
        )
    }
}
