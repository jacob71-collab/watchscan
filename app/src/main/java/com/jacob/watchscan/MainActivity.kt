package com.jacob.watchscan

import android.Manifest
import android.app.AlertDialog
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.VibrationEffect
import android.os.Vibrator
import android.provider.MediaStore
import android.text.InputType
import android.util.Size
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.util.Range
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.SurfaceOrientedMeteringPointFactory
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Size as CvSize
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.QRCodeDetector
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

class MainActivity : ComponentActivity() {

    enum class Mode { KEY_QR, READY, SWEEP, FINISHING, ANSWER }

    @Volatile private var mode = Mode.READY

    private lateinit var prefs: android.content.SharedPreferences
    private lateinit var scanView: ScanView
    private lateinit var statusText: TextView
    private lateinit var mainButton: Button
    private lateinit var leftButton: Button
    private lateinit var rightButton: Button
    private lateinit var bottomBar: LinearLayout
    private lateinit var progress: ProgressBar
    private lateinit var answerPanel: ScrollView
    private lateinit var answerText: TextView
    private lateinit var settingsPanel: ScrollView
    private lateinit var settingsBox: LinearLayout

    private val analyzerExec = Executors.newSingleThreadExecutor()
    private val workExec = Executors.newSingleThreadExecutor()
    private val busy = AtomicBoolean(false)
    private var cameraProvider: ProcessCameraProvider? = null
    @Volatile private var camera: Camera? = null
    @Volatile private var hasAf = false
    @Volatile private var continuousAf = false
    @Volatile private var camDesc = ""
    @Volatile private var yuvList = ""
    @Volatile private var lastFocusMs = 0L


    @Volatile private var engine: SnapshotCollector? = null
    @Volatile private var stitcher: StitchEngine? = null
    @Volatile private var joined = 0
    @Volatile private var coveredStreak = 0
    @Volatile private var coverageText = ""
    @Volatile private var pageFound = false
    @Volatile private var missingPct = 100
    private var lastZip: android.net.Uri? = null
    private val stitchExec = Executors.newSingleThreadExecutor()
    private var yBuf: ByteArray? = null
    private var qrDetector: QRCodeDetector? = null
    private var qrCounter = 0
    private var lastAnswer = ""
    private var cvOk = false

    private val askPermissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { _ ->
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else setStatus("Camera permission is needed. Allow it in system settings.")
    }

    // ---------------------------------------------------------------- settings

    private val apiKey get() = prefs.getString("api_key", "") ?: ""
    private val model get() = prefs.getString("model", ClaudeClient.MODELS[0].first) ?: ClaudeClient.MODELS[0].first
    private val useFront get() = prefs.getBoolean("front", false)
    private val highRes get() = prefs.getBoolean("high_res", true)
    private val torch get() = prefs.getBoolean("torch", false)
    private val debugSave get() = prefs.getBoolean("debug", false)

    // Test-frame recording (Settings -> Save test frames)
    private val debugFiles = ArrayList<Pair<String, ByteArray>>()
    private val debugLog = StringBuilder()
    private var lastDebugMs = 0L
    private var procCount = 0
    private val saveScans get() = prefs.getBoolean("save", true)
    private val flipped get() = prefs.getBoolean("flipped", false)
    private val autoFinish get() = prefs.getBoolean("auto_finish", true)

    // ---------------------------------------------------------------- lifecycle

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        prefs = getSharedPreferences("watchscan", Context.MODE_PRIVATE)
        buildUi()

        cvOk = try { OpenCVLoader.initLocal() } catch (e: Throwable) { false }
        if (!cvOk) {
            setStatus("Could not load OpenCV on this device.")
            return
        }
        qrDetector = QRCodeDetector()
        Updater.cleanUp(this)
        checkForUpdate(quiet = true)

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() = onBack()
        })

        if (apiKey.isEmpty()) enterMode(Mode.KEY_QR) else enterMode(Mode.READY)

        val needed = ArrayList<String>()
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) needed.add(Manifest.permission.CAMERA)
        if (Build.VERSION.SDK_INT < 29 && checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
            needed.add(Manifest.permission.WRITE_EXTERNAL_STORAGE)
        }
        if (needed.isEmpty()) startCamera() else askPermissions.launch(needed.toTypedArray())
    }

    override fun onDestroy() {
        super.onDestroy()
        analyzerExec.shutdown()
        workExec.shutdown()
        stitchExec.shutdown()
    }

    // ---------------------------------------------------------------- UI

    private fun dp(v: Float) = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics).toInt()

    private fun makeButton(text: String, onClick: () -> Unit): Button = Button(this).apply {
        this.text = text
        isAllCaps = false
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
        setTextColor(Color.WHITE)
        background = GradientDrawable().apply { cornerRadius = dp(22f).toFloat(); setColor(Color.argb(220, 40, 90, 200)) }
        setPadding(dp(10f), dp(4f), dp(10f), dp(4f))
        minHeight = dp(44f)
        minimumHeight = dp(44f)
        setOnClickListener { onClick() }
    }

    private fun buildUi() {
        val root = FrameLayout(this)
        root.setBackgroundColor(Color.BLACK)
        scanView = ScanView(this)
        scanView.setOnClickListener { focusCentre(); scanView.toggleBigMap() }
        root.addView(scanView, FrameLayout.LayoutParams(-1, -1))

        statusText = TextView(this).apply {
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            gravity = Gravity.CENTER
            setBackgroundColor(Color.argb(140, 0, 0, 0))
            setPadding(dp(28f), dp(14f), dp(28f), dp(6f))
        }
        root.addView(statusText, FrameLayout.LayoutParams(-1, -2, Gravity.TOP))

        progress = ProgressBar(this).apply { isIndeterminate = true; visibility = View.GONE }
        root.addView(progress, FrameLayout.LayoutParams(dp(56f), dp(56f), Gravity.CENTER))

        bottomBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(dp(18f), 0, dp(18f), dp(14f))
        }
        leftButton = makeButton("⚙") { toggleSettings() }
        mainButton = makeButton("Capture page") { onMain() }
        rightButton = makeButton("↺") { restart() }
        bottomBar.addView(leftButton, LinearLayout.LayoutParams(dp(48f), dp(48f)).apply { marginEnd = dp(6f) })
        bottomBar.addView(mainButton, LinearLayout.LayoutParams(0, dp(48f), 1f))
        bottomBar.addView(rightButton, LinearLayout.LayoutParams(dp(48f), dp(48f)).apply { marginStart = dp(6f) })
        root.addView(bottomBar, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))

        // Answer panel
        answerPanel = ScrollView(this).apply { setBackgroundColor(Color.BLACK); visibility = View.GONE }
        val ansBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(26f), dp(26f), dp(26f), dp(30f))
        }
        answerText = TextView(this).apply {
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            setTextIsSelectable(false)
        }
        ansBox.addView(answerText)
        val ansButtons = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(0, dp(14f), 0, 0) }
        ansButtons.addView(makeButton("Show scan") { showScanFromAnswer() }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(8f) })
        ansButtons.addView(makeButton("New scan") { restart() }, LinearLayout.LayoutParams(-1, -2))
        ansBox.addView(ansButtons)
        ansBox.addView(TextView(this).apply {
            text = "Double-tap to scan again"
            setTextColor(Color.GRAY)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            gravity = Gravity.CENTER
            setPadding(0, dp(10f), 0, 0)
        })
        answerPanel.addView(ansBox)
        // Double-tap anywhere on the answer: start a new capture right away (scrolling still works).
        val doubleTap = android.view.GestureDetector(this, object : android.view.GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: android.view.MotionEvent): Boolean {
                if (mode == Mode.ANSWER) { restart(); startScan() }
                return true
            }
        })
        answerPanel.setOnTouchListener { _, ev -> doubleTap.onTouchEvent(ev); false }
        answerText.setOnTouchListener { _, ev -> doubleTap.onTouchEvent(ev); false }
        root.addView(answerPanel, FrameLayout.LayoutParams(-1, -1))

        // Settings panel
        settingsPanel = ScrollView(this).apply { setBackgroundColor(Color.argb(245, 15, 15, 20)); visibility = View.GONE }
        settingsBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(26f), dp(24f), dp(26f), dp(30f))
        }
        settingsPanel.addView(settingsBox)
        root.addView(settingsPanel, FrameLayout.LayoutParams(-1, -1))

        // Short messages, drawn inside the app so they follow the upside-down setting.
        messageView = TextView(this).apply {
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            gravity = Gravity.CENTER
            background = GradientDrawable().apply { cornerRadius = dp(14f).toFloat(); setColor(Color.argb(230, 50, 50, 55)) }
            setPadding(dp(14f), dp(8f), dp(14f), dp(8f))
            visibility = View.GONE
        }
        root.addView(messageView, FrameLayout.LayoutParams(-2, -2, Gravity.CENTER).apply { leftMargin = dp(24f); rightMargin = dp(24f) })
        rootView = root
        setContentView(root)
        applyFlip()
    }

    private lateinit var messageView: TextView
    private lateinit var rootView: FrameLayout
    private val hideMessage = Runnable { messageView.visibility = View.GONE }

    /**
     * Upside-down mode for wearing the watch the other way round: asks Android to turn the
     * whole screen 180 degrees (pop-ups and the camera follow). If this watch won't rotate
     * its display, the app turns its own view instead.
     */
    private fun applyFlip() {
        requestedOrientation = if (flipped) android.content.pm.ActivityInfo.SCREEN_ORIENTATION_REVERSE_PORTRAIT
            else android.content.pm.ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        rootView.rotation = 0f
        rootView.postDelayed({
            @Suppress("DEPRECATION")
            val rot = windowManager.defaultDisplay.rotation
            rootView.rotation = if (flipped && rot != android.view.Surface.ROTATION_180) 180f else 0f
            updateCameraRotation()
        }, 700)
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        updateCameraRotation()
    }

    private var analysisUseCase: ImageAnalysis? = null

    private fun updateCameraRotation() {
        @Suppress("DEPRECATION")
        analysisUseCase?.targetRotation = windowManager.defaultDisplay.rotation
    }

    private fun rebuildSettings() {
        settingsBox.removeAllViews()
        val lp = { LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(8f) } }
        settingsBox.addView(TextView(this).apply {
            text = "Settings\nAPI key: " + if (apiKey.isEmpty()) "not set" else "set (…${apiKey.takeLast(4)})"
            setTextColor(Color.WHITE)
            setTypeface(typeface, Typeface.BOLD)
            gravity = Gravity.CENTER
            setPadding(0, 0, 0, dp(10f))
        })
        settingsBox.addView(makeButton("Finish automatically: " + if (autoFinish) "on" else "off") {
            prefs.edit().putBoolean("auto_finish", !autoFinish).apply(); rebuildSettings()
        }, lp())
        settingsBox.addView(makeButton("Upside down: " + if (flipped) "on" else "off") {
            prefs.edit().putBoolean("flipped", !flipped).apply(); rebuildSettings(); applyFlip()
        }, lp())
        settingsBox.addView(makeButton("Update app (now build ${Updater.currentBuild(this)})") { checkForUpdate(quiet = false) }, lp())
        settingsBox.addView(makeButton("Scan API key QR") { toggleSettings(); enterMode(Mode.KEY_QR) }, lp())
        settingsBox.addView(makeButton("Type API key") { typeKey() }, lp())
        val modelName = ClaudeClient.MODELS.firstOrNull { it.first == model }?.second ?: model
        settingsBox.addView(makeButton("Model: $modelName") {
            val i = ClaudeClient.MODELS.indexOfFirst { it.first == model }
            prefs.edit().putString("model", ClaudeClient.MODELS[(i + 1) % ClaudeClient.MODELS.size].first).apply()
            rebuildSettings()
        }, lp())
        settingsBox.addView(makeButton("Camera: " + if (useFront) "front" else "back") {
            prefs.edit().putBoolean("front", !useFront).apply(); rebuildSettings(); startCamera()
        }, lp())
        settingsBox.addView(makeButton("Detail: " + if (highRes) "high (slower)" else "normal") {
            prefs.edit().putBoolean("high_res", !highRes).apply(); rebuildSettings(); startCamera()
        }, lp())
        settingsBox.addView(makeButton("Flashlight: " + if (torch) "on" else "off") {
            prefs.edit().putBoolean("torch", !torch).apply(); rebuildSettings()
            val c = camera
            if (c != null && c.cameraInfo.hasFlashUnit()) c.cameraControl.enableTorch(torch)
            else if (torch) toast("This camera has no flashlight.")
        }, lp())
        settingsBox.addView(makeButton("Save test frames: " + if (debugSave) "on" else "off") {
            prefs.edit().putBoolean("debug", !debugSave).apply(); rebuildSettings()
            if (debugSave) toast("On. Do a scan and tap Done; the zip is saved before the page is joined.")
        }, lp())
        settingsBox.addView(makeButton("Share last test zip") { shareZip() }, lp())
        settingsBox.addView(makeButton("Save scans: " + if (saveScans) "on" else "off") {
            prefs.edit().putBoolean("save", !saveScans).apply(); rebuildSettings()
        }, lp())
        settingsBox.addView(makeButton("Close") { toggleSettings() }, lp())
    }

    private fun toggleSettings() {
        if (settingsPanel.visibility == View.VISIBLE) {
            settingsPanel.visibility = View.GONE
        } else {
            rebuildSettings()
            settingsPanel.visibility = View.VISIBLE
        }
    }

    private fun typeKey() {
        val input = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
            hint = "sk-ant-…"
            setText(apiKey)
        }
        AlertDialog.Builder(this)
            .setTitle("Claude API key")
            .setView(input)
            .setPositiveButton("Save") { _, _ ->
                prefs.edit().putString("api_key", input.text.toString().trim()).apply()
                rebuildSettings()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun setStatus(s: String) = runOnUiThread { statusText.text = s }

    @Volatile private var updating = false

    /** Checks GitHub for a newer build; if [quiet], only speaks up when there is one. */
    private fun checkForUpdate(quiet: Boolean) {
        if (updating) return
        Thread {
            try {
                val r = Updater.latest()
                val cur = Updater.currentBuild(this)
                if (r.build <= cur) {
                    if (!quiet) toast("You have the latest version (build $cur).")
                    return@Thread
                }
                if (quiet) {
                    toast("Update available: build ${r.build}. Open \u2699 \u2192 Update app.")
                    return@Thread
                }
                if (!Updater.canInstall(this)) {
                    toast("Allow WatchScan to install updates, then tap Update app again.")
                    runOnUiThread { Updater.askInstallPermission(this) }
                    return@Thread
                }
                updating = true
                toast("Downloading build ${r.build}\u2026")
                var lastShown = -1
                val apk = Updater.download(this, r) { p ->
                    if (p / 20 != lastShown) { lastShown = p / 20; toast("Downloading update: $p%") }
                }
                runOnUiThread { Updater.install(this, apk) }
            } catch (t: Throwable) {
                if (!quiet) toast("Couldn't update: ${t.message ?: t.javaClass.simpleName}. Check the internet connection.")
            } finally {
                updating = false
            }
        }.start()
    }

    private fun shareZip() {
        val oldFile = prefs.getString("last_zip_file", null)?.let { java.io.File(it) }?.takeIf { it.exists() }
        val uri = lastZip ?: prefs.getString("last_zip", null)?.let { android.net.Uri.parse(it) } ?: newestZip()
            ?: oldFile?.let { androidx.core.content.FileProvider.getUriForFile(this, "com.jacob.watchscan.files", it) }
        if (uri == null) { toast("No test zip yet. Turn on Save test frames, then do a scan and tap Done."); return }
        val send = android.content.Intent(android.content.Intent.ACTION_SEND).apply {
            type = "application/zip"
            putExtra(android.content.Intent.EXTRA_STREAM, uri)
            addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        try { startActivity(android.content.Intent.createChooser(send, "Share test zip")) }
        catch (_: Throwable) {
            toast("No app on this watch can share files." + (oldFile?.let { " The zip is at ${it.absolutePath}" } ?: ""))
        }
    }

    /**
     * Android 9 and older: a WatchScan folder in the shared Pictures/Download folder if we may
     * write there, otherwise the app's own folder.
     */
    private fun legacyDir(type: String): java.io.File {
        val shared = checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED
        @Suppress("DEPRECATION")
        val base = if (shared) Environment.getExternalStoragePublicDirectory(type) else getExternalFilesDir(type)
        val dir = java.io.File(base ?: filesDir, "WatchScan")
        dir.mkdirs()
        return dir
    }

    private fun legacyWrite(type: String, name: String, write: (java.io.OutputStream) -> Unit): java.io.File {
        val f = java.io.File(legacyDir(type), name)
        java.io.FileOutputStream(f).use { write(it) }
        android.media.MediaScannerConnection.scanFile(this, arrayOf(f.absolutePath), null, null)
        return f
    }

    /** Newest watchscan_test zip in the Downloads collection, if any. */
    private fun newestZip(): android.net.Uri? {
        if (Build.VERSION.SDK_INT < 29) return null
        return try {
            contentResolver.query(
                MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                arrayOf(MediaStore.MediaColumns._ID),
                "${MediaStore.MediaColumns.DISPLAY_NAME} LIKE ?", arrayOf("watchscan_test_%"),
                "${MediaStore.MediaColumns.DATE_ADDED} DESC"
            )?.use { c ->
                if (c.moveToFirst()) android.content.ContentUris.withAppendedId(MediaStore.Downloads.EXTERNAL_CONTENT_URI, c.getLong(0)) else null
            }
        } catch (_: Throwable) { null }
    }

    private fun toast(s: String) = runOnUiThread {
        messageView.text = s
        messageView.visibility = View.VISIBLE
        messageView.removeCallbacks(hideMessage)
        messageView.postDelayed(hideMessage, 2600)
    }

    /** Ask the camera to focus (and meter) on the centre of the view. */
    private fun focusCentre() {
        val c = camera ?: return
        if (!hasAf) return
        lastFocusMs = System.currentTimeMillis()
        try {
            val pt = SurfaceOrientedMeteringPointFactory(1f, 1f).createPoint(0.5f, 0.5f, 0.3f)
            val action = FocusMeteringAction.Builder(pt, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
                .setAutoCancelDuration(3, TimeUnit.SECONDS)
                .build()
            c.cameraControl.startFocusAndMetering(action)
        } catch (_: Throwable) {
        }
    }

    private fun vibrate(ms: Long) {
        try {
            @Suppress("DEPRECATION")
            val v = getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            if (Build.VERSION.SDK_INT >= 26) {
                v?.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE))
            } else {
                @Suppress("DEPRECATION")
                v?.vibrate(ms)
            }
        } catch (_: Exception) {
        }
    }

    // ---------------------------------------------------------------- modes

    private fun enterMode(m: Mode) {
        mode = m
        runOnUiThread {
            progress.visibility = if (m == Mode.FINISHING) View.VISIBLE else View.GONE
            answerPanel.visibility = if (m == Mode.ANSWER) View.VISIBLE else View.GONE
            bottomBar.visibility = if (m == Mode.ANSWER) View.GONE else View.VISIBLE
            statusText.visibility = if (m == Mode.ANSWER) View.GONE else View.VISIBLE
            mainButton.isEnabled = m == Mode.READY || m == Mode.SWEEP || m == Mode.KEY_QR
            when (m) {
                Mode.KEY_QR -> {
                    scanView.setStill(null); scanView.clearOverlays()
                    mainButton.text = "Skip"
                    statusText.text = "Point the camera at your API-key QR code"
                }
                Mode.READY -> {
                    scanView.setStill(null); scanView.clearOverlays()
                    mainButton.text = "Start"
                    statusText.text = "Hold the watch close over the top-left corner of the page, tap Start, then sweep in an S past the edges"
                }
                Mode.SWEEP -> {
                    mainButton.text = "Done"
                    statusText.text = "Hold steady\u2026"
                }
                Mode.FINISHING -> mainButton.text = "…"
                Mode.ANSWER -> {}
            }
        }
    }

    private fun onMain() {
        when (mode) {
            Mode.KEY_QR -> enterMode(Mode.READY)
            Mode.READY -> startScan()
            Mode.SWEEP -> finishScan()
            else -> {}
        }
    }

    private fun onBack() {
        when {
            settingsPanel.visibility == View.VISIBLE -> toggleSettings()
            mode == Mode.ANSWER || mode == Mode.SWEEP || mode == Mode.KEY_QR -> restart()
            mode == Mode.FINISHING && answerPanel.visibility == View.GONE && lastAnswer.isNotEmpty() -> enterMode(Mode.ANSWER)
            else -> finish()
        }
    }

    private fun restart() {
        val e = engine
        engine = null
        val st = stitcher
        stitcher = null
        workExec.execute { e?.release() }
        stitchExec.execute { st?.release() }
        lastAnswer = ""
        enterMode(Mode.READY)
    }

    private fun startScan() {
        synchronized(debugFiles) {
            debugFiles.clear(); debugLog.setLength(0); procCount = 0; lastDebugMs = 0L
            if (debugSave) {
                debugLog.append("camera: $camDesc\nyuv sizes: $yuvList\nmodel: ${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}\n")
            }
        }
        vibrate(40)
        engine = SnapshotCollector()
        stitcher = StitchEngine()
        joined = 0
        coverageText = ""; pageFound = false; missingPct = 100; coveredStreak = 0
        runOnUiThread { scanView.clearOverlays() }
        enterMode(Mode.SWEEP)
    }

    private fun finishScan() {
        val e = engine ?: return
        val st = stitcher ?: return
        if (mode != Mode.SWEEP) return
        enterMode(Mode.FINISHING)
        setStatus("Joining ${e.snaps.size} photos into one page\u2026")
        // Runs after any photos still waiting to be joined.
        stitchExec.execute {
            try {
                if (st.count == 0) {
                    showAnswer("No photos were taken. Hold the watch steady over the page for a moment, then sweep slowly. Tap New scan to try again.")
                    return@execute
                }
                if (debugSave) {
                    // Save the photos first, so they're kept even if joining fails.
                    setStatus("Saving test photos\u2026")
                    val msg = try {
                        val n = writeDebugZip(st.photoJpegs(), st.describe())
                        "Test zip saved: $n"
                    } catch (t: Throwable) {
                        "Couldn't save the test zip: ${t.message ?: t.javaClass.simpleName}"
                    }
                    toast(msg)
                    setStatus("Joining ${st.count} photos into one page\u2026")
                }
                val result = st.result()
                val ps = min(1.0, 900.0 / max(result.cols(), result.rows()))
                val prev = Mat()
                Imgproc.resize(result, prev, CvSize(result.cols() * ps, result.rows() * ps), 0.0, 0.0, Imgproc.INTER_AREA)
                val bmp = Bitmap.createBitmap(prev.cols(), prev.rows(), Bitmap.Config.ARGB_8888)
                Utils.matToBitmap(prev, bmp)
                prev.release()
                runOnUiThread { scanView.clearOverlays(); scanView.setStill(bmp) }
                if (saveScans) {
                    try { saveJpeg(encodeJpeg(result, 92)) } catch (t: Throwable) { /* not fatal */ }
                }
                val extras = if (st.placed < st.count) st.unplacedPhotos(6) else emptyList()

                val key = apiKey
                if (key.isEmpty()) {
                    result.release()
                    showAnswer(
                        "Scan finished (${st.placed} of ${st.count} photos joined)" +
                            (if (saveScans) " and saved to Pictures/WatchScan." else ".") +
                            "\n\nTo get answers from Claude, add your API key in settings (\u2699)."
                    )
                    return@execute
                }
                val (tw, th) = sizeForClaude(result.cols(), result.rows())
                val small = Mat()
                Imgproc.resize(result, small, CvSize(tw.toDouble(), th.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                result.release()
                val page = encodeJpeg(small, 88)
                small.release()
                val modelName = ClaudeClient.MODELS.firstOrNull { it.first == model }?.second ?: model
                setStatus("Asking Claude ($modelName)\u2026")
                val answer = try {
                    ClaudeClient.ask(key, model, page, extras)
                } catch (t: Throwable) {
                    "Couldn't get an answer.\n\n${t.message ?: t.javaClass.simpleName}\n\nCheck the watch's internet connection, then tap New scan to try again."
                }
                vibrate(120)
                showAnswer(answer)
            } catch (t: Throwable) {
                showAnswer("Something went wrong while joining the photos: ${t.message}")
            }
        }
    }

    private fun showAnswer(text: String) {
        lastAnswer = text
        runOnUiThread { answerText.text = text; answerPanel.scrollTo(0, 0) }
        enterMode(Mode.ANSWER)
    }

    private fun showScanFromAnswer() {
        // Hide the answer to look at the finished scan; back returns to the answer.
        mode = Mode.FINISHING
        answerPanel.visibility = View.GONE
        progress.visibility = View.GONE
        statusText.visibility = View.VISIBLE
        statusText.text = "Your scan. Press back to return to the answer."
        bottomBar.visibility = View.GONE
    }

    private fun saveJpeg(bytes: ByteArray) {
        val name = "scan_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".jpg"
        if (Build.VERSION.SDK_INT < 29) {
            legacyWrite(Environment.DIRECTORY_PICTURES, name) { it.write(bytes) }
            return
        }
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/WatchScan")
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return
        contentResolver.openOutputStream(uri)?.use { it.write(bytes) }
    }

    // ---------------------------------------------------------------- camera

    private fun startCamera() {
        if (!cvOk) return
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider
                bindCamera(provider)
            } catch (t: Throwable) {
                setStatus("Camera error: ${t.message}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    @androidx.annotation.OptIn(markerClass = [ExperimentalCamera2Interop::class])
    private fun bindCamera(provider: ProcessCameraProvider) {
        val wanted = if (useFront) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
        val other = if (useFront) CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
        val camSel = when {
            safeHas(provider, wanted) -> wanted
            safeHas(provider, other) -> other
            else -> { setStatus("No camera found."); return }
        }
        // Read what this camera can do: autofocus, nearest focus distance, frame-rate ranges.
        val c2 = try {
            camSel.filter(provider.availableCameraInfos).firstOrNull()?.let { Camera2CameraInfo.from(it) }
        } catch (_: Throwable) { null }
        val afModes = try { c2?.getCameraCharacteristic(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) } catch (_: Throwable) { null } ?: IntArray(0)
        val minFocus = try { c2?.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) } catch (_: Throwable) { null } ?: 0f
        val fpsRanges = try { c2?.getCameraCharacteristic(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES) } catch (_: Throwable) { null }
        hasAf = minFocus > 0f && (afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE) || afModes.contains(CaptureRequest.CONTROL_AF_MODE_AUTO))
        continuousAf = afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        // Largest frame size the camera can stream for analysis (some watches default to 640x480).
        val yuvSizes: Array<Size> = try {
            c2?.getCameraCharacteristic(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(android.graphics.ImageFormat.YUV_420_888)
        } catch (_: Throwable) { null } ?: emptyArray()
        val cap = if (highRes) 2560L * 1920 else 1920L * 1440
        val biggest = yuvSizes.filter { it.width.toLong() * it.height <= cap }.maxByOrNull { it.width.toLong() * it.height }
        val target = biggest ?: if (highRes) Size(2560, 1920) else Size(1920, 1440)
        yuvList = yuvSizes.sortedByDescending { it.width * it.height }.joinToString(" ") { "${it.width}x${it.height}" }
        val ratio = if (target.width * 3 == target.height * 4 || target.height * 3 == target.width * 4)
            androidx.camera.core.AspectRatio.RATIO_4_3 else androidx.camera.core.AspectRatio.RATIO_16_9
        camDesc = if (hasAf) "autofocus, focuses from ${(100f / minFocus).toInt()} cm" else "fixed focus"

        val selector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy(ratio, AspectRatioStrategy.FALLBACK_RULE_AUTO))
            .setResolutionStrategy(ResolutionStrategy(target, ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER))
            .build()
        val builder = ImageAnalysis.Builder()
            .setResolutionSelector(selector)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        val ext = Camera2Interop.Extender(builder)
        if (afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)) {
            ext.setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        }
        // Prefer a fast, fixed frame rate: it caps the exposure time, which cuts motion blur.
        val fast: Range<Int>? = fpsRanges?.filter { it.lower >= 20 }?.maxWithOrNull(compareBy<Range<Int>>({ it.lower }, { -it.upper }))
        if (fast != null) ext.setCaptureRequestOption(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fast)
        @Suppress("DEPRECATION")
        builder.setTargetRotation(windowManager.defaultDisplay.rotation)
        val analysis = builder.build()
        analysisUseCase = analysis
        analysis.setAnalyzer(analyzerExec) { img ->
            try { analyze(img) } catch (t: Throwable) { setStatus("Error: ${t.message}") } finally { img.close() }
        }
        provider.unbindAll()
        frameCount = 0
        val cam = provider.bindToLifecycle(this, camSel, analysis)
        camera = cam
        if (cam.cameraInfo.hasFlashUnit()) cam.cameraControl.enableTorch(torch)
    }

    private fun safeHas(p: ProcessCameraProvider, s: CameraSelector) = try { p.hasCamera(s) } catch (_: Exception) { false }

    private fun yPlane(img: ImageProxy): Mat {
        val plane = img.planes[0]
        val w = img.width
        val h = img.height
        val buf = plane.buffer
        val rs = plane.rowStride
        val need = w * h
        var arr = yBuf
        if (arr == null || arr.size != need) { arr = ByteArray(need); yBuf = arr }
        buf.rewind()
        if (rs == w && buf.remaining() >= need) {
            buf.get(arr, 0, need)
        } else {
            for (r in 0 until h) {
                buf.position(r * rs)
                buf.get(arr, r * w, w)
            }
        }
        val m = Mat(h, w, CvType.CV_8UC1)
        m.put(0, 0, arr)
        return m
    }

    private var frameCount = 0

    private fun analyze(img: ImageProxy) {
        val raw = yPlane(img)
        val up: Mat
        when (img.imageInfo.rotationDegrees) {
            90 -> { up = Mat(); Core.rotate(raw, up, Core.ROTATE_90_CLOCKWISE); raw.release() }
            180 -> { up = Mat(); Core.rotate(raw, up, Core.ROTATE_180); raw.release() }
            270 -> { up = Mat(); Core.rotate(raw, up, Core.ROTATE_90_COUNTERCLOCKWISE); raw.release() }
            else -> up = raw
        }
        frameCount++
        if (frameCount == 1) {
            camDesc = "${up.cols()}x${up.rows()}, " + camDesc + ", Android ${Build.VERSION.RELEASE}"
            if (mode == Mode.READY) setStatus("Camera $camDesc\nHold the watch close over the top-left of the page, tap Start, then sweep in an S")
        }
        // Cameras without continuous autofocus need a nudge every few seconds.
        if (!continuousAf && (mode == Mode.SWEEP || mode == Mode.READY) &&
            System.currentTimeMillis() - lastFocusMs > 2500) focusCentre()

        // Viewfinder
        val vw = max(160, min(480, scanView.width))
        val s = vw.toDouble() / max(up.cols(), up.rows())
        val small = Mat()
        Imgproc.resize(up, small, CvSize(up.cols() * s, up.rows() * s), 0.0, 0.0, Imgproc.INTER_AREA)
        val bmp = Bitmap.createBitmap(small.cols(), small.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(small, bmp)
        small.release()
        scanView.post { scanView.setFrame(bmp) }

        when (mode) {
            Mode.SWEEP -> {
                val e = engine
                if (e != null && !busy.getAndSet(true)) {
                    val frame = up
                    workExec.execute {
                        try {
                            if (mode == Mode.SWEEP && engine === e) {
                                val t0 = System.currentTimeMillis()
                                val info = e.offer(frame, t0)
                                val ms = System.currentTimeMillis() - t0
                                procCount++
                                val diag = "#$procCount ${ms}ms sharp %.0f/%.0f dark %d%% speed %.2f".format(info.sharp, info.maxSharp, (info.dark * 100).toInt(), info.speed)
                                if (debugSave) synchronized(debugFiles) { debugLog.append(diag + (if (info.newSnap != null) " SNAP ${info.count}" else "") + "\n") }
                                val snap = info.newSnap
                                val st = stitcher
                                if (snap != null && st != null) {
                                    stitchExec.execute {
                                        try {
                                            if (stitcher === st) {
                                                val cov = st.add(snap.full, snap.px, snap.py, snap.unc)
                                                joined = st.joined
                                                if (cov != null) {
                                                    coverageText = if (cov.pageFound) "page ${cov.goodPct}% good \u00b7 ${cov.missingPct}% missing"
                                                        else "edges not all seen yet"
                                                    pageFound = cov.pageFound; missingPct = cov.missingPct + cov.weakPct / 2
                                                    // Finish by itself once the page is well covered (two updates in a row, to be sure).
                                                    val covered = cov.pageFound && cov.goodPct >= 90 && cov.missingPct <= 1 && st.count >= 6
                                                    coveredStreak = if (covered) coveredStreak + 1 else 0
                                                    if (autoFinish && coveredStreak >= 2) runOnUiThread {
                                                        if (mode == Mode.SWEEP && stitcher === st) {
                                                            vibrate(250)
                                                            toast("Page covered \u2014 finishing")
                                                            finishScan()
                                                        }
                                                    }
                                                    val b = Bitmap.createBitmap(cov.rgb.cols(), cov.rgb.rows(), Bitmap.Config.ARGB_8888)
                                                    Utils.matToBitmap(cov.rgb, b); cov.rgb.release()
                                                    runOnUiThread { if (mode == Mode.SWEEP) scanView.setMosaic(b) }
                                                }
                                            }
                                        } catch (t: Throwable) {
                                            setStatus("Stitch error: ${t.message}")
                                        } finally {
                                            snap.full.release()
                                        }
                                    }
                                }
                                onInfo(info, diag, null)
                            }
                        } catch (t: Throwable) {
                            setStatus("Tracking error: ${t.message}")
                        } finally {
                            frame.release()
                            busy.set(false)
                        }
                    }
                    return // released by the worker
                }
            }
            Mode.KEY_QR -> {
                if (qrCounter++ % 3 == 0) readQr(up)
            }
            else -> {}
        }
        up.release()
    }

    private fun readQr(up: Mat) {
        val det = qrDetector ?: return
        val s = min(1.0, 1280.0 / max(up.cols(), up.rows()))
        val m = Mat()
        Imgproc.resize(up, m, CvSize(up.cols() * s, up.rows() * s), 0.0, 0.0, Imgproc.INTER_AREA)
        val text = try { det.detectAndDecode(m) ?: "" } catch (_: Throwable) { "" }
        m.release()
        if (text.isEmpty()) return
        val key = text.trim()
        if (key.startsWith("sk-ant-")) {
            prefs.edit().putString("api_key", key).apply()
            vibrate(150)
            enterMode(Mode.READY)
            setStatus("API key saved ✓  Now fit a page in view and tap Capture")
        } else {
            setStatus("That QR code isn't a Claude API key (should start with sk-ant-)")
        }
    }

    /** Writes the photos + log as one zip in Download/WatchScan, streamed to disk. Returns the file name. */
    private fun writeDebugZip(photos: List<ByteArray>, summary: String): String {
        val log = synchronized(debugFiles) { debugLog.toString() } + summary + "\n"
        val name = "watchscan_test_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".zip"
        if (Build.VERSION.SDK_INT < 29) {
            val f = legacyWrite(Environment.DIRECTORY_DOWNLOADS, name) { os -> writeZip(os, photos, log) }
            prefs.edit().putString("last_zip_file", f.absolutePath).apply()
            return f.absolutePath
        }
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, "application/zip")
            put(MediaStore.MediaColumns.RELATIVE_PATH, "Download/WatchScan")
        }
        val uri: android.net.Uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: throw java.io.IOException("the watch refused to create the file")
        val out = contentResolver.openOutputStream(uri) ?: throw java.io.IOException("couldn't open the file")
        writeZip(out, photos, log)
        lastZip = uri
        prefs.edit().putString("last_zip", uri.toString()).apply()
        return "Download/WatchScan/$name"
    }

    private fun writeZip(out: java.io.OutputStream, photos: List<ByteArray>, log: String) {
        java.util.zip.ZipOutputStream(java.io.BufferedOutputStream(out)).use { z ->
            photos.forEachIndexed { i, d ->
                z.putNextEntry(java.util.zip.ZipEntry("%02d_photo.jpg".format(i + 1))); z.write(d); z.closeEntry()
            }
            z.putNextEntry(java.util.zip.ZipEntry("log.txt")); z.write(log.toByteArray()); z.closeEntry()
        }
    }

    private fun onInfo(info: SnapshotCollector.Info, diag: String, thumb: Bitmap?) {
        val tooFast = info.speed > 0.8
        val hint = when {
            tooFast -> "Too fast \u2014 slow down so the photos overlap"
            info.dark > 0.4 -> "Shadow or something is covering the page \u2014 keep your hand's shadow and the strap out of view"
            info.sharp < 0.45 * info.maxSharp -> "Too blurry \u2014 slow down or hold steadier"
            info.count == 0 -> "Start at a corner of the page, then sweep slowly in an S"
            !pageFound -> "Sweep in an S, a little past the paper's edges (tap screen for a big map)"
            missingPct > 5 -> "Sweep over the red and yellow areas on the map (tap screen to enlarge)"
            else -> if (autoFinish) "Page covered \u2014 finishing\u2026" else "Page covered \u2014 tap Done"
        }
        if (info.newSnap != null) vibrate(15)
        runOnUiThread {
            if (mode != Mode.SWEEP) return@runOnUiThread
            statusText.text = "${info.count} photos \u00b7 $joined joined" + (if (coverageText.isNotEmpty()) " \u00b7 $coverageText" else "") + "\n$hint\n$diag"
            if (thumb != null) scanView.setMosaic(thumb)
            scanView.setFootprint(null, tooFast || info.sharp < 0.45 * info.maxSharp)
        }
    }
}
