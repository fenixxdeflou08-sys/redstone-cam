package com.redstone.cam

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.media.ImageReader
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Range
import android.util.Size
import android.view.MotionEvent
import android.view.OrientationEventListener
import android.view.ScaleGestureDetector
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.opencv.android.OpenCVLoader
import org.opencv.core.Mat
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

class MainActivity : AppCompatActivity() {

    companion object {
        /** Zoom óptico del periscopio del S23 Ultra. */
        private const val TELE = 10f
        private const val MAX_ZOOM = 100f
        private const val REQ_CAMERA = 11
    }

    // ---------- Vistas ----------
    private lateinit var textureView: TextureView
    private lateinit var overlay: OverlayView
    private lateinit var statusText: TextView
    private lateinit var zoomLabel: TextView
    private lateinit var zoomSeek: SeekBar
    private lateinit var chipRow: LinearLayout
    private lateinit var panel: View
    private lateinit var swFusion: SwitchCompat
    private lateinit var swAi: SwitchCompat
    private lateinit var swSubject: SwitchCompat
    private lateinit var swDehaze: SwitchCompat
    private lateinit var swPro: SwitchCompat
    private lateinit var rowFrames: View
    private lateinit var seekFrames: SeekBar
    private lateinit var lblFrames: TextView
    private lateinit var seekSharp: SeekBar
    private lateinit var lblSharp: TextView
    private lateinit var rowEv: View
    private lateinit var seekEv: SeekBar
    private lateinit var lblEv: TextView
    private lateinit var rowIso: View
    private lateinit var seekIso: SeekBar
    private lateinit var lblIso: TextView
    private lateinit var rowShutter: View
    private lateinit var seekShutter: SeekBar
    private lateinit var lblShutter: TextView
    private lateinit var shutterBtn: View
    private lateinit var settingsBtn: Button
    private lateinit var updateBtn: Button
    private lateinit var updater: UpdateChecker

    // ---------- Cámara ----------
    private val cameraManager by lazy { getSystemService(CAMERA_SERVICE) as CameraManager }
    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var convThread: HandlerThread? = null
    private var convHandler: Handler? = null
    private val worker = Executors.newSingleThreadExecutor()

    private var device: CameraDevice? = null
    private var opening = false
    private var session: CameraCaptureSession? = null
    private var previewSurface: Surface? = null
    private var analysisReader: ImageReader? = null
    private var captureReader: ImageReader? = null

    private var sensorOrientation = 90
    private var activeArray = Rect(0, 0, 4000, 3000)
    private var halMin = 1f
    private var halMax = 1f
    private var zoomRatioSupported = false
    private var manualSupported = false
    private var maxAeRegions = 0
    private var maxAfRegions = 0
    private var previewSize = Size(1440, 1080)
    private var analysisSize = Size(640, 480)
    private var captureSize = Size(4000, 3000)
    private var isoRange = Range(100, 3200)
    private var expRange = Range(100_000L, 250_000_000L)
    private var evRange = Range(0, 0)
    private var evStep = 1f / 3f
    private var nrBurst = CaptureRequest.NOISE_REDUCTION_MODE_FAST
    private var nrSingle = CaptureRequest.NOISE_REDUCTION_MODE_FAST
    private var edgeOffSupported = false
    /** id de cada cámara física -> equivalente de zoom (1x, 3x, 10x…). */
    private val lensZoom = HashMap<String, Float>()
    @Volatile private var activeLens: String? = null
    @Volatile private var burstLens: String? = null

    // ---------- Estado ----------
    @Volatile private var zoom = 1f
    @Volatile private var proMode = false
    @Volatile private var subjectMode = true
    @Volatile private var iso = 400
    @Volatile private var exposureNs = 10_000_000L
    @Volatile private var ev = 0
    @Volatile private var meterRect: RectF? = null
    @Volatile private var capturing = false
    @Volatile private var deviceOrientation = 0
    private var extraScale = 1f
    private var subjectId: Int? = null
    private var subjectManual = false
    private var lastMeterUpdate = 0L
    private var settingSeek = false

    private lateinit var superResolver: SuperResolver
    private lateinit var processor: ZoomProcessor
    private lateinit var detector: SubjectDetector
    private lateinit var stability: StabilityMonitor
    private lateinit var orientationListener: OrientationEventListener

    // ---------- Ráfaga ----------
    private val burstLock = Any()
    private val burstFrames = ArrayList<Mat>()
    private var burstExpected = 0
    private var burstCollecting = false
    private var burstSeq = 0
    private var burstCrop: org.opencv.core.Rect? = null
    private var burstParams: ZoomProcessor.Params? = null

    private val zoomMin: Float get() = min(1f, halMin)

    // =====================================================================
    // Ciclo de vida
    // =====================================================================

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)
        @Suppress("DEPRECATION")
        OpenCVLoader.initDebug()
        bindViews()
        superResolver = SuperResolver(this)
        processor = ZoomProcessor(this, superResolver)
        detector = SubjectDetector(this)
        stability = StabilityMonitor(this)
        orientationListener = object : OrientationEventListener(this) {
            override fun onOrientationChanged(orientation: Int) {
                if (orientation == OrientationEventListener.ORIENTATION_UNKNOWN) return
                deviceOrientation = ((orientation + 45) / 90 * 90) % 360
            }
        }
        setupUi()
        updater = UpdateChecker(this) { msg -> setStatus(msg) }
        updateBtn.text = "Buscar actualización (tienes ${BuildConfig.VERSION_NAME})"
        updateBtn.setOnClickListener { updater.check(false) }
        updater.check(true)
        if (!detector.available) {
            swSubject.isChecked = false
            swSubject.isEnabled = false
            swSubject.text = "Reconocer (modelo no incluido)"
        }
        if (!superResolver.available) {
            swAi.isChecked = false
            swAi.isEnabled = false
            swAi.text = getString(R.string.ai_missing)
        }
    }

    override fun onResume() {
        super.onResume()
        startThreads()
        stability.start()
        orientationListener.enable()
        if (!hasCameraPermission()) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
            return
        }
        if (textureView.isAvailable) openCamera()
    }

    override fun onPause() {
        closeCamera()
        stability.stop()
        orientationListener.disable()
        stopThreads()
        super.onPause()
    }

    override fun onDestroy() {
        detector.close()
        worker.shutdown()
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_CAMERA) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                if (textureView.isAvailable) openCamera()
            } else {
                Toast.makeText(this, "La app necesita permiso de cámara", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun startThreads() {
        val ct = HandlerThread("rs-camera")
        ct.start()
        cameraThread = ct
        cameraHandler = Handler(ct.looper)
        val vt = HandlerThread("rs-convert")
        vt.start()
        convThread = vt
        convHandler = Handler(vt.looper)
    }

    private fun stopThreads() {
        cameraThread?.quitSafely()
        convThread?.quitSafely()
        cameraThread = null
        convThread = null
        cameraHandler = null
        convHandler = null
    }

    // =====================================================================
    // Interfaz
    // =====================================================================

    private fun bindViews() {
        textureView = findViewById(R.id.preview)
        overlay = findViewById(R.id.overlay)
        statusText = findViewById(R.id.status)
        zoomLabel = findViewById(R.id.zoomLabel)
        zoomSeek = findViewById(R.id.zoomSeek)
        chipRow = findViewById(R.id.chipRow)
        panel = findViewById(R.id.panel)
        swFusion = findViewById(R.id.swFusion)
        swAi = findViewById(R.id.swAi)
        swSubject = findViewById(R.id.swSubject)
        swDehaze = findViewById(R.id.swDehaze)
        swPro = findViewById(R.id.swPro)
        rowFrames = findViewById(R.id.rowFrames)
        seekFrames = findViewById(R.id.seekFrames)
        lblFrames = findViewById(R.id.lblFrames)
        seekSharp = findViewById(R.id.seekSharp)
        lblSharp = findViewById(R.id.lblSharp)
        rowEv = findViewById(R.id.rowEv)
        seekEv = findViewById(R.id.seekEv)
        lblEv = findViewById(R.id.lblEv)
        rowIso = findViewById(R.id.rowIso)
        seekIso = findViewById(R.id.seekIso)
        lblIso = findViewById(R.id.lblIso)
        rowShutter = findViewById(R.id.rowShutter)
        seekShutter = findViewById(R.id.seekShutter)
        lblShutter = findViewById(R.id.lblShutter)
        shutterBtn = findViewById(R.id.shutter)
        settingsBtn = findViewById(R.id.settingsBtn)
        updateBtn = findViewById(R.id.updateBtn)
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun setupUi() {
        textureView.surfaceTextureListener = surfaceListener

        var scaled = false
        val scaleDetector = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                scaled = true
                setZoom(zoom * detector.scaleFactor)
                return true
            }
        })
        textureView.setOnTouchListener { _, e ->
            if (e.actionMasked == MotionEvent.ACTION_DOWN) scaled = false
            scaleDetector.onTouchEvent(e)
            if (e.actionMasked == MotionEvent.ACTION_UP && !scaled && e.eventTime - e.downTime < 350) {
                onTap(e.x, e.y)
            }
            true
        }

        zoomSeek.setOnSeekBarChangeListener(simpleSeek { p, fromUser ->
            if (fromUser && !settingSeek) setZoom(progressToZoom(p))
        })

        shutterBtn.setOnClickListener { takePhoto() }
        settingsBtn.setOnClickListener {
            panel.visibility = if (panel.visibility == View.VISIBLE) View.GONE else View.VISIBLE
        }

        swFusion.setOnCheckedChangeListener { _, checked -> rowFrames.alpha = if (checked) 1f else 0.4f; seekFrames.isEnabled = checked }
        swSubject.setOnCheckedChangeListener { _, checked ->
            subjectMode = checked
            if (!checked) {
                overlay.boxes = emptyList()
                subjectId = null
                subjectManual = false
                meterRect = null
                overlay.selectedId = null
                overlay.invalidate()
                updatePreview()
            }
        }
        swPro.setOnCheckedChangeListener { _, checked ->
            proMode = checked
            rowIso.visibility = if (checked) View.VISIBLE else View.GONE
            rowShutter.visibility = if (checked) View.VISIBLE else View.GONE
            rowEv.visibility = if (checked) View.GONE else View.VISIBLE
            updatePreview()
        }

        seekFrames.setOnSeekBarChangeListener(simpleSeek { p, _ -> lblFrames.text = "Fotos: ${p + 2}" })
        seekSharp.setOnSeekBarChangeListener(simpleSeek { p, _ -> lblSharp.text = "Nitidez: $p" })
        seekEv.setOnSeekBarChangeListener(simpleSeek { p, fromUser ->
            ev = evRange.lower + p
            lblEv.text = String.format(Locale.US, "EV: %+.1f", ev * evStep)
            if (fromUser) updatePreview()
        })
        seekIso.setOnSeekBarChangeListener(simpleSeek { p, fromUser ->
            iso = logMap(isoRange.lower.toDouble(), isoRange.upper.toDouble(), p / 100.0).roundToInt()
            lblIso.text = "ISO: $iso"
            if (fromUser) updatePreview()
        })
        seekShutter.setOnSeekBarChangeListener(simpleSeek { p, fromUser ->
            exposureNs = logMap(expRange.lower.toDouble(), expRange.upper.toDouble(), p / 100.0).toLong()
            lblShutter.text = "Obturador: " + fmtShutter(exposureNs)
            if (fromUser) updatePreview()
        })
    }

    private fun simpleSeek(onChange: (Int, Boolean) -> Unit) = object : SeekBar.OnSeekBarChangeListener {
        override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) = onChange(progress, fromUser)
        override fun onStartTrackingTouch(seekBar: SeekBar) {}
        override fun onStopTrackingTouch(seekBar: SeekBar) {}
    }

    private fun logMap(lo: Double, hi: Double, t: Double): Double = lo * (hi / lo).pow(t)

    private fun fmtShutter(ns: Long): String =
        if (ns >= 1_000_000_000L) "1 s" else "1/" + (1_000_000_000.0 / ns).roundToInt()

    private fun fmtZoom(z: Float): String =
        if (z < 10f && abs(z - z.roundToInt()) > 0.05f) String.format(Locale.US, "%.1fx", z) else "${z.roundToInt()}x"

    private fun setStatus(msg: String) = runOnUiThread { statusText.text = msg }

    private fun setupZoomUi() {
        chipRow.removeAllViews()
        val stops = ArrayList<Float>()
        if (halMin < 0.99f) stops.add(halMin)
        stops.addAll(listOf(1f, 3f, 10f, 30f, 100f))
        for (z in stops) {
            val b = Button(this)
            b.text = fmtZoom(z)
            b.isAllCaps = false
            b.minWidth = 0
            b.minimumWidth = 0
            b.setOnClickListener { setZoom(z) }
            chipRow.addView(b, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        }
        setZoom(zoom)
    }

    private fun setupExposureUi() {
        val steps = evRange.upper - evRange.lower
        seekEv.max = max(steps, 1)
        seekEv.progress = -evRange.lower
        ev = 0
        lblEv.text = "EV: 0"
        seekEv.isEnabled = steps > 0
        swPro.isEnabled = manualSupported
        iso = logMap(isoRange.lower.toDouble(), isoRange.upper.toDouble(), seekIso.progress / 100.0).roundToInt()
        lblIso.text = "ISO: $iso"
        exposureNs = logMap(expRange.lower.toDouble(), expRange.upper.toDouble(), seekShutter.progress / 100.0).toLong()
        lblShutter.text = "Obturador: " + fmtShutter(exposureNs)
    }

    // =====================================================================
    // Zoom
    // =====================================================================

    private fun zoomToProgress(z: Float): Int = (ln(z / zoomMin) / ln(MAX_ZOOM / zoomMin) * 1000f).roundToInt()

    private fun progressToZoom(p: Int): Float = zoomMin * (MAX_ZOOM / zoomMin).pow(p / 1000f)

    /** Zoom que se pide al hardware para la vista previa (cambia de lente solo). */
    private fun previewRatio(): Float = if (!zoomRatioSupported) 1f else zoom.coerceIn(halMin, halMax)

    private fun setZoom(z: Float) {
        zoom = z.coerceIn(zoomMin, MAX_ZOOM)
        extraScale = max(1f, zoom / previewRatio())
        applyViewTransform()
        updateZoomLabel()
        settingSeek = true
        zoomSeek.progress = zoomToProgress(zoom)
        settingSeek = false
        updatePreview()
    }

    private fun applyViewTransform() {
        val m = Matrix()
        m.setScale(extraScale, extraScale, textureView.width / 2f, textureView.height / 2f)
        textureView.setTransform(m)
        overlay.extraScale = extraScale
        overlay.invalidate()
    }

    // =====================================================================
    // Toque, sujeto y medición
    // =====================================================================

    private fun onTap(x: Float, y: Float) {
        val w = textureView.width.toFloat()
        val h = textureView.height.toFloat()
        if (w <= 0f || h <= 0f) return
        val nx = 0.5f + (x / w - 0.5f) / extraScale
        val ny = 0.5f + (y / h - 0.5f) / extraScale
        val hit = if (subjectMode) {
            overlay.boxes.filter { it.rect.contains(nx, ny) }.minByOrNull { it.rect.width() * it.rect.height() }
        } else null

        if (hit != null && hit.id != null && hit.id == subjectId && subjectManual) {
            // Tocar de nuevo el sujeto fijado lo suelta.
            subjectManual = false
            subjectId = null
            meterRect = null
            overlay.focusX = -1f
            setStatus("Sujeto liberado: modo automático")
        } else if (hit != null) {
            subjectId = hit.id
            subjectManual = true
            meterRect = RectF(hit.rect)
            overlay.focusX = -1f
            setStatus("Sujeto fijado: enfoque y exposición lo siguen")
        } else {
            subjectId = null
            subjectManual = true
            meterRect = RectF(
                (nx - 0.06f).coerceIn(0f, 1f), (ny - 0.06f).coerceIn(0f, 1f),
                (nx + 0.06f).coerceIn(0f, 1f), (ny + 0.06f).coerceIn(0f, 1f)
            )
            overlay.focusX = x
            overlay.focusY = y
            setStatus("Enfoque y exposición en el punto tocado")
        }
        overlay.selectedId = subjectId
        overlay.invalidate()
        updatePreview()
    }

    private fun onBoxes(boxes: List<SubjectDetector.Box>) {
        if (!subjectMode) return
        overlay.boxes = boxes
        var target: SubjectDetector.Box? = null
        if (subjectManual) {
            val id = subjectId
            if (id != null) target = boxes.firstOrNull { it.id == id }
        } else {
            // Automático: el objeto más grande y más centrado.
            target = boxes.maxByOrNull { b ->
                val cx = b.rect.centerX() - 0.5f
                val cy = b.rect.centerY() - 0.5f
                val w = if (b.priority) 4f else 1f
                w * b.rect.width() * b.rect.height() / (1f + 4f * (cx * cx + cy * cy))
            }
            subjectId = target?.id
        }
        overlay.selectedId = subjectId
        overlay.invalidate()

        if (target != null) {
            val now = SystemClock.elapsedRealtime()
            if (now - lastMeterUpdate > 400) {
                lastMeterUpdate = now
                meterRect = RectF(target.rect)
                updatePreview()
            }
        } else if (!subjectManual && meterRect != null) {
            meterRect = null
            updatePreview()
        }
    }

    /** Convierte un punto normalizado de la imagen vertical a coordenadas del sensor. */
    private fun toSensor(px: Float, py: Float): Pair<Float, Float> = when (sensorOrientation) {
        90 -> Pair(py, 1f - px)
        270 -> Pair(1f - py, px)
        180 -> Pair(1f - px, 1f - py)
        else -> Pair(px, py)
    }

    private fun meteringRectangle(): MeteringRectangle? {
        val m = meterRect ?: return null
        val a = toSensor(m.left, m.top)
        val b = toSensor(m.right, m.bottom)
        val w = activeArray.width()
        val h = activeArray.height()
        val x0 = (min(a.first, b.first) * w).toInt().coerceIn(0, w - 2)
        val y0 = (min(a.second, b.second) * h).toInt().coerceIn(0, h - 2)
        val x1 = (max(a.first, b.first) * w).toInt().coerceIn(x0 + 1, w - 1)
        val y1 = (max(a.second, b.second) * h).toInt().coerceIn(y0 + 1, h - 1)
        return MeteringRectangle(x0, y0, x1 - x0, y1 - y0, MeteringRectangle.METERING_WEIGHT_MAX - 1)
    }

    // =====================================================================
    // Apertura de cámara
    // =====================================================================

    private val surfaceListener = object : TextureView.SurfaceTextureListener {
        override fun onSurfaceTextureAvailable(st: SurfaceTexture, width: Int, height: Int) {
            if (hasCameraPermission()) openCamera()
            applyViewTransform()
        }

        override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, width: Int, height: Int) {
            applyViewTransform()
        }

        override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean = true
        override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
    }

    /** Elige la cámara trasera con mayor rango de zoom (la lógica que agrupa los lentes). */
    private fun pickCamera(): String? {
        var best: String? = null
        var bestMax = -1f
        for (id in cameraManager.cameraIdList) {
            val c = cameraManager.getCameraCharacteristics(id)
            if (c.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) continue
            val m = c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.upper ?: 1f
            if (m > bestMax) {
                bestMax = m
                best = id
            }
        }
        return best
    }

    private fun is43(s: Size) = abs(s.width * 3 - s.height * 4) <= 8

    private fun pick43(sizes: Array<Size>, maxW: Int): Size? =
        sizes.filter { is43(it) && it.width <= maxW }.maxByOrNull { it.width }

    /** Focal equivalente a 35 mm de una cámara. */
    private fun equivFocal(c: CameraCharacteristics): Float {
        val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return 0f
        val size = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return 0f
        val diag = sqrt(size.width * size.width + size.height * size.height)
        return if (diag > 0f) f * 43.27f / diag else 0f
    }

    private fun lensName(id: String?): String {
        val z = id?.let { lensZoom[it] } ?: return "lente ?"
        return when {
            z < 0.8f -> "gran angular"
            z < 1.6f -> "lente principal"
            else -> "lente ${z.roundToInt()}x"
        }
    }

    private val lensCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            val id = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) ?: return
            if (request.get(CaptureRequest.CONTROL_CAPTURE_INTENT) == CaptureRequest.CONTROL_CAPTURE_INTENT_STILL_CAPTURE) {
                burstLens = id
            } else if (id != activeLens) {
                activeLens = id
                runOnUiThread { updateZoomLabel() }
            }
        }
    }

    private fun updateZoomLabel() {
        val lens = if (lensZoom.isEmpty()) "" else "  ·  " + lensName(activeLens)
        zoomLabel.text = fmtZoom(zoom) + lens + if (zoom > TELE + 0.01f) "  ·  super zoom" else ""
    }

    private fun readCharacteristics(c: CameraCharacteristics) {
        sensorOrientation = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        activeArray = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: Rect(0, 0, 4000, 3000)
        val zr = c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
        zoomRatioSupported = zr != null
        halMin = zr?.lower ?: 1f
        halMax = zr?.upper ?: 1f
        lensZoom.clear()
        try {
            val mainEq = equivFocal(c)
            for (pid in c.physicalCameraIds) {
                val pc = cameraManager.getCameraCharacteristics(pid)
                val eq = equivFocal(pc)
                if (eq > 0f && mainEq > 0f) lensZoom[pid] = eq / mainEq
            }
        } catch (_: Exception) {
        }
        val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
        manualSupported = caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR)
        maxAeRegions = c.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0
        maxAfRegions = c.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
        c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.let { isoRange = it }
        c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.let {
            expRange = Range(max(it.lower, 50_000L), min(it.upper, 1_000_000_000L))
        }
        c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)?.let { evRange = it }
        c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.let { evStep = it.toFloat() }

        val nr = c.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES) ?: IntArray(0)
        nrBurst = when {
            nr.contains(CaptureRequest.NOISE_REDUCTION_MODE_FAST) -> CaptureRequest.NOISE_REDUCTION_MODE_FAST
            nr.contains(CaptureRequest.NOISE_REDUCTION_MODE_MINIMAL) -> CaptureRequest.NOISE_REDUCTION_MODE_MINIMAL
            else -> CaptureRequest.NOISE_REDUCTION_MODE_OFF
        }
        nrSingle = if (nr.contains(CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY))
            CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY else nrBurst
        val edges = c.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES) ?: IntArray(0)
        edgeOffSupported = edges.contains(CaptureRequest.EDGE_MODE_OFF)

        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        if (map != null) {
            val prev = map.getOutputSizes(SurfaceTexture::class.java) ?: emptyArray()
            previewSize = pick43(prev, 1920) ?: prev.firstOrNull() ?: Size(1440, 1080)
            val yuv = map.getOutputSizes(ImageFormat.YUV_420_888) ?: emptyArray()
            analysisSize = pick43(yuv, 800) ?: Size(640, 480)
            captureSize = yuv.filter { is43(it) }.maxByOrNull { it.width.toLong() * it.height }
                ?: yuv.maxByOrNull { it.width.toLong() * it.height } ?: Size(1920, 1440)
        }
    }

    @SuppressLint("MissingPermission")
    private fun openCamera() {
        if (device != null || opening) return
        val handler = cameraHandler ?: return
        val id = try { pickCamera() } catch (e: Exception) { null }
        if (id == null) {
            setStatus("No se encontró la cámara trasera")
            return
        }
        try {
            readCharacteristics(cameraManager.getCameraCharacteristics(id))
        } catch (e: Exception) {
            setStatus("Error leyendo la cámara: ${e.message}")
            return
        }
        setupZoomUi()
        setupExposureUi()
        createReaders()
        opening = true
        try {
            cameraManager.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) {
                    opening = false
                    device = d
                    createSession()
                }

                override fun onDisconnected(d: CameraDevice) {
                    opening = false
                    d.close()
                    device = null
                }

                override fun onError(d: CameraDevice, error: Int) {
                    opening = false
                    d.close()
                    device = null
                    setStatus("Error de cámara ($error)")
                }
            }, handler)
        } catch (e: Exception) {
            opening = false
            setStatus("No se pudo abrir la cámara: ${e.message}")
        }
    }

    private fun createReaders() {
        analysisReader?.close()
        captureReader?.close()

        val ar = ImageReader.newInstance(analysisSize.width, analysisSize.height, ImageFormat.YUV_420_888, 3)
        ar.setOnImageAvailableListener({ r ->
            val img = try { r.acquireLatestImage() } catch (e: Exception) { null }
            if (img != null) {
                if (!subjectMode || capturing || detector.busy) {
                    img.close()
                } else {
                    detector.process(img, sensorOrientation) { boxes -> runOnUiThread { onBoxes(boxes) } }
                }
            }
        }, cameraHandler)
        analysisReader = ar

        val cr = ImageReader.newInstance(captureSize.width, captureSize.height, ImageFormat.YUV_420_888, 10)
        cr.setOnImageAvailableListener({ r -> onCaptureImage(r) }, convHandler)
        captureReader = cr
    }

    @Suppress("DEPRECATION")
    private fun createSession() {
        val d = device ?: return
        val st = textureView.surfaceTexture ?: return
        val ar = analysisReader ?: return
        val cr = captureReader ?: return
        st.setDefaultBufferSize(previewSize.width, previewSize.height)
        val ps = Surface(st)
        previewSurface = ps
        try {
            d.createCaptureSession(listOf(ps, ar.surface, cr.surface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    session = s
                    updatePreview()
                    setStatus("Listo · toca un objeto para fijarlo")
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    setStatus("No se pudo configurar la cámara")
                }
            }, cameraHandler)
        } catch (e: Exception) {
            setStatus("Error de sesión: ${e.message}")
        }
    }

    private fun closeCamera() {
        try { session?.close() } catch (_: Exception) {}
        session = null
        try { device?.close() } catch (_: Exception) {}
        device = null
        opening = false
        analysisReader?.close()
        analysisReader = null
        captureReader?.close()
        captureReader = null
        previewSurface = null
        synchronized(burstLock) {
            burstCollecting = false
            burstFrames.forEach { it.release() }
            burstFrames.clear()
        }
        capturing = false
        shutterBtn.isEnabled = true
    }

    // =====================================================================
    // Peticiones a la cámara
    // =====================================================================

    private fun applySettings(b: CaptureRequest.Builder, ratio: Float) {
        if (zoomRatioSupported) b.set(CaptureRequest.CONTROL_ZOOM_RATIO, ratio)
        if (proMode && manualSupported) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposureNs)
            b.set(CaptureRequest.SENSOR_FRAME_DURATION, max(exposureNs, 33_333_333L))
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, ev)
        }
        val r = meteringRectangle()
        if (r != null) {
            if (maxAeRegions > 0) b.set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(r))
            if (maxAfRegions > 0) b.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(r))
        }
    }

    private fun updatePreview() {
        val h = cameraHandler ?: return
        h.post {
            val d = device ?: return@post
            val s = session ?: return@post
            val ps = previewSurface ?: return@post
            val ar = analysisReader ?: return@post
            try {
                val b = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                b.addTarget(ps)
                b.addTarget(ar.surface)
                b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                applySettings(b, previewRatio())
                s.setRepeatingRequest(b.build(), lensCallback, h)
            } catch (_: Exception) {
            }
        }
    }

    // =====================================================================
    // Captura
    // =====================================================================

    private fun takePhoto() {
        if (capturing || session == null) return
        val h = cameraHandler ?: return
        capturing = true
        shutterBtn.isEnabled = false

        val z = zoom
        val captureRatio = if (!zoomRatioSupported) 1f
        else (if (z >= TELE) min(TELE, halMax) else min(z, halMax)).coerceAtLeast(halMin)
        val factor = max(1f, z / captureRatio)
        val n = if (swFusion.isChecked) seekFrames.progress + 2 else 1
        val rotation = (sensorOrientation + deviceOrientation) % 360
        val useAi = false // ESRGAN desactivada: en pruebas reales empeoraba la foto
        val sharpen = seekSharp.progress / 100f
        val dehaze = swDehaze.isChecked
        val thresh = 0.05f / sqrt(max(1f, z / 10f))

        setStatus(if (z > 3f) "Mantén el teléfono quieto…" else "Capturando…")
        val start = SystemClock.elapsedRealtime()
        val waiter = object : Runnable {
            override fun run() {
                val waited = SystemClock.elapsedRealtime() - start
                if (stability.isStable(250, thresh) || waited > 2500) {
                    fireBurst(captureRatio, factor, n, rotation, useAi, sharpen, dehaze)
                } else {
                    cameraHandler?.postDelayed(this, 30)
                }
            }
        }
        h.post(waiter)
    }

    private fun fireBurst(
        ratio: Float, factor: Float, n: Int, rotation: Int,
        useAi: Boolean, sharpen: Float, dehaze: Boolean
    ) {
        val d = device
        val s = session
        val cr = captureReader
        if (d == null || s == null || cr == null) {
            finishCapture("Cámara no lista")
            return
        }
        val cw = captureSize.width
        val ch = captureSize.height
        val iw = ((cw / factor).toInt() / 2 * 2).coerceIn(64, cw)
        val ih = ((ch / factor).toInt() / 2 * 2).coerceIn(64, ch)
        val margin = if (n > 1 && factor > 1.01f) (max(iw, ih) * 0.05f).toInt() / 2 * 2 else 0
        val ow = min(cw, iw + 2 * margin)
        val oh = min(ch, ih + 2 * margin)
        val crop = if (factor > 1.01f) org.opencv.core.Rect((cw - ow) / 2, (ch - oh) / 2, ow, oh) else null
        val inner = if (crop != null) org.opencv.core.Rect((ow - iw) / 2, (oh - ih) / 2, iw, ih)
        else org.opencv.core.Rect(0, 0, cw, ch)
        val params = ZoomProcessor.Params(factor, useAi, sharpen, dehaze, rotation, inner)

        val seq = synchronized(burstLock) {
            burstFrames.forEach { it.release() }
            burstFrames.clear()
            burstExpected = n
            burstCollecting = true
            burstCrop = crop
            burstParams = params
            burstSeq++
            burstSeq
        }
        setStatus("Capturando $n foto(s)…")

        try {
            val reqs = ArrayList<CaptureRequest>()
            for (i in 0 until n) {
                val b = d.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
                b.addTarget(cr.surface)
                b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                applySettings(b, ratio)
                if (!(proMode && manualSupported)) b.set(CaptureRequest.CONTROL_AE_LOCK, true)
                b.set(CaptureRequest.CONTROL_AWB_LOCK, true)
                if (n > 1) {
                    // Sin el "acuarela" del procesado del teléfono: la limpieza la hace la fusión.
                    b.set(CaptureRequest.NOISE_REDUCTION_MODE, nrBurst)
                    if (edgeOffSupported) b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF)
                } else {
                    b.set(CaptureRequest.NOISE_REDUCTION_MODE, nrSingle)
                }
                reqs.add(b.build())
            }
            burstLens = null
            s.captureBurst(reqs, lensCallback, cameraHandler)
        } catch (e: Exception) {
            synchronized(burstLock) { burstCollecting = false }
            finishCapture("Error al capturar: ${e.message}")
            return
        }
        convHandler?.postDelayed({ finalizeBurst(true, seq) }, 6000)
    }

    private fun onCaptureImage(r: ImageReader) {
        val img = try { r.acquireNextImage() } catch (e: Exception) { null } ?: return
        val state = synchronized(burstLock) { Pair(burstCollecting, burstCrop) }
        if (!state.first) {
            img.close()
            return
        }
        val mat = try {
            YuvUtils.toBgr(img, state.second)
        } catch (e: Throwable) {
            null
        } finally {
            img.close()
        }
        val progress = synchronized(burstLock) {
            if (mat != null) {
                if (burstCollecting) burstFrames.add(mat) else mat.release()
            }
            Pair(burstFrames.size, burstExpected)
        }
        setStatus("Recibidas ${progress.first}/${progress.second}")
        val seq = synchronized(burstLock) { burstSeq }
        finalizeBurst(false, seq)
    }

    private fun finalizeBurst(force: Boolean, seq: Int) {
        val taken = synchronized(burstLock) {
            if (!burstCollecting || seq != burstSeq) return
            if (!force && burstFrames.size < burstExpected) return
            burstCollecting = false
            val f = ArrayList(burstFrames)
            burstFrames.clear()
            Pair(f, burstParams)
        }
        val frames = taken.first
        val params = taken.second
        if (frames.isEmpty() || params == null) {
            frames.forEach { it.release() }
            finishCapture("No llegaron fotos de la cámara")
            return
        }
        worker.execute { processFrames(frames, params) }
    }

    private fun processFrames(frames: List<Mat>, p: ZoomProcessor.Params) {
        try {
            val result = processor.process(frames, p) { msg -> setStatus(msg) }
            frames.forEach { it.release() }
            setStatus("Guardando…")
            val w = result.cols()
            val h = result.rows()
            val uri = processor.save(result)
            result.release()
            val lens = if (lensZoom.isEmpty()) "" else " · " + lensName(burstLens)
            finishCapture(if (uri != null) "Guardada ✓ ${w}x$h · ${processor.lastUsed}/${frames.size} fotos$lens" else "No se pudo guardar")
        } catch (e: Throwable) {
            frames.forEach { try { it.release() } catch (_: Throwable) {} }
            finishCapture("Error procesando: ${e.message}")
        }
    }

    private fun finishCapture(msg: String) {
        capturing = false
        runOnUiThread {
            statusText.text = msg
            shutterBtn.isEnabled = true
        }
    }
}
