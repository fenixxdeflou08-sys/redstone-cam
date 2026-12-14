package com.redstone.cam

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import org.opencv.video.Video
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min

/**
 * Procesa la ráfaga: elige la foto más nítida, alinea y promedia las demás (menos ruido,
 * más detalle real), recorta el zoom digital, escala (con IA si está disponible),
 * corrige contraluz, aplica nitidez y guarda en Imágenes/REDSTONE.
 */
class ZoomProcessor(private val context: Context, private val sr: SuperResolver) {

    companion object {
        private const val MAX_SIDE = 4000.0
        private const val AI_MAX_PIXELS = 1_400_000L
        private const val DENOISE_MAX_PIXELS = 3_500_000L
        private const val ALIGN_SIDE = 900.0
    }

    /** Cuántas fotos de la ráfaga se usaron en la última fusión. */
    @Volatile
    var lastUsed = 1
        private set

    data class Params(
        val digitalFactor: Float,
        val useAi: Boolean,
        val sharpen: Float,
        val dehaze: Boolean,
        val rotation: Int,
        val inner: Rect
    )

    fun process(frames: List<Mat>, p: Params, progress: (String) -> Unit): Mat {
        lastUsed = 1
        val fused = if (frames.size > 1) {
            progress("Alineando y fusionando ${frames.size} fotos…")
            fuse(frames)
        } else {
            frames[0].clone()
        }

        val inner = clampRect(p.inner, fused)
        var img = Mat(fused, inner).clone()
        fused.release()

        // 1) Limpieza de ruido suave, más fuerte si se pudieron fusionar pocas fotos.
        if (img.total() <= DENOISE_MAX_PIXELS) {
            progress("Limpiando ruido…")
            val h = (7.0 / Math.sqrt(lastUsed.toDouble())).toFloat().coerceAtLeast(2.5f)
            val d = Mat()
            Photo.fastNlMeansDenoisingColored(img, d, h, h, 5, 15)
            img.release()
            img = d
        }

        // 2) Nitidez suave solo en la luminancia y a resolución nativa (sin halos ni grano de color).
        var aiUsed = false
        val willUseAi = p.digitalFactor > 1.01f && p.useAi && sr.available && img.total() <= AI_MAX_PIXELS
        if (p.sharpen > 0.01f && !willUseAi) {
            val s = sharpenLuma(img, p.sharpen * 0.8, 1.0)
            img.release()
            img = s
        }

        // 3) Escalado al zoom pedido (IA si se puede, si no bicúbico).
        if (p.digitalFactor > 1.01f) {
            var tw = img.cols() * p.digitalFactor.toDouble()
            var th = img.rows() * p.digitalFactor.toDouble()
            val k = min(1.0, MAX_SIDE / max(tw, th))
            tw *= k
            th *= k
            var src = img
            if (willUseAi) {
                progress("IA reconstruyendo detalle…")
                src = sr.upscale(img) { pct -> progress("IA reconstruyendo detalle… $pct%") }
                aiUsed = true
            }
            val up = Mat()
            val interp = if (src.cols() < tw) Imgproc.INTER_CUBIC else Imgproc.INTER_AREA
            Imgproc.resize(src, up, Size(tw, th), 0.0, 0.0, interp)
            if (src !== img) src.release()
            img.release()
            img = up
        }
        if (aiUsed && p.sharpen > 0.01f) {
            val s = sharpenLuma(img, p.sharpen * 0.3, 1.2)
            img.release()
            img = s
        }

        // 4) Contraluz: solo si el centro está claramente más oscuro que el resto.
        if (p.dehaze && isBacklit(img)) {
            progress("Corrigiendo contraluz…")
            val d = dehaze(img)
            img.release()
            img = d
        }

        val rotCode = when (p.rotation) {
            90 -> Core.ROTATE_90_CLOCKWISE
            180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_COUNTERCLOCKWISE
            else -> -1
        }
        if (rotCode >= 0) {
            val r = Mat()
            Core.rotate(img, r, rotCode)
            img.release()
            img = r
        }
        return img
    }

    // ---------- Fusión multi-frame ----------

    private fun fuse(frames: List<Mat>): Mat {
        val first = frames[0]
        val s = min(1.0, ALIGN_SIDE / max(first.cols(), first.rows()).toDouble())
        val grays = frames.map { smallGray(it, s) }
        val sharpness = grays.map { laplacianVariance(it) }

        var refIdx = 0
        for (i in sharpness.indices) if (sharpness[i] > sharpness[refIdx]) refIdx = i
        val best = sharpness[refIdx]

        val ref = frames[refIdx]
        val acc = Mat.zeros(ref.size(), CvType.CV_32FC3)
        var count = 0
        for (i in frames.indices) {
            // Descarta fotos movidas (mucho menos nítidas que la mejor).
            if (i != refIdx && sharpness[i] < best * 0.55) continue
            val aligned = if (i == refIdx) frames[i] else align(grays[refIdx], grays[i], frames[i], s)
            if (aligned == null) continue
            Imgproc.accumulate(aligned, acc)
            if (aligned !== frames[i]) aligned.release()
            count++
        }
        lastUsed = max(1, count)
        grays.forEach { it.release() }

        val out = Mat()
        acc.convertTo(out, CvType.CV_8UC3, 1.0 / max(1, count))
        acc.release()
        return out
    }

    private fun smallGray(m: Mat, s: Double): Mat {
        val g = Mat()
        Imgproc.cvtColor(m, g, Imgproc.COLOR_BGR2GRAY)
        if (s >= 0.999) return g
        val r = Mat()
        Imgproc.resize(g, r, Size(), s, s, Imgproc.INTER_AREA)
        g.release()
        return r
    }

    private fun laplacianVariance(gray: Mat): Double {
        val lap = Mat()
        Imgproc.Laplacian(gray, lap, CvType.CV_64F)
        val mean = MatOfDouble()
        val std = MatOfDouble()
        Core.meanStdDev(lap, mean, std)
        val sd = std.toArray().firstOrNull() ?: 0.0
        lap.release()
        mean.release()
        std.release()
        return sd * sd
    }

    private fun align(refGray: Mat, gray: Mat, full: Mat, s: Double): Mat? {
        val warp = Mat.eye(2, 3, CvType.CV_32F)
        try {
            val rho = Video.findTransformECC(
                refGray, gray, warp, Video.MOTION_EUCLIDEAN,
                TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 60, 1e-5),
                Mat(), 5
            )
            if (rho < 0.65) {
                warp.release()
                return null
            }
        } catch (e: Exception) {
            warp.release()
            return null
        }
        // La traslación se calculó en la imagen reducida: se lleva a tamaño completo.
        val tx = warp.get(0, 2)[0] / s
        val ty = warp.get(1, 2)[0] / s
        warp.put(0, 2, tx)
        warp.put(1, 2, ty)
        val out = Mat()
        Imgproc.warpAffine(
            full, out, warp, full.size(),
            Imgproc.INTER_LINEAR + Imgproc.WARP_INVERSE_MAP, Core.BORDER_REFLECT
        )
        warp.release()
        return out
    }

    // ---------- Mejoras ----------

    private fun dehaze(src: Mat): Mat {
        val lab = Mat()
        Imgproc.cvtColor(src, lab, Imgproc.COLOR_BGR2Lab)
        val ch = ArrayList<Mat>()
        Core.split(lab, ch)
        val clahe = Imgproc.createCLAHE(1.3, Size(8.0, 8.0))
        val l2 = Mat()
        clahe.apply(ch[0], l2)
        ch[0].release()
        ch[0] = l2
        Core.merge(ch, lab)
        ch.forEach { it.release() }
        val out = Mat()
        Imgproc.cvtColor(lab, out, Imgproc.COLOR_Lab2BGR)
        lab.release()
        return out
    }

    private fun sharpenLuma(src: Mat, amount: Double, sigma: Double): Mat {
        val ycc = Mat()
        Imgproc.cvtColor(src, ycc, Imgproc.COLOR_BGR2YCrCb)
        val ch = ArrayList<Mat>()
        Core.split(ycc, ch)
        val blur = Mat()
        Imgproc.GaussianBlur(ch[0], blur, Size(0.0, 0.0), sigma)
        val y2 = Mat()
        Core.addWeighted(ch[0], 1.0 + amount, blur, -amount, 0.0, y2)
        blur.release()
        ch[0].release()
        ch[0] = y2
        Core.merge(ch, ycc)
        ch.forEach { it.release() }
        val out = Mat()
        Imgproc.cvtColor(ycc, out, Imgproc.COLOR_YCrCb2BGR)
        ycc.release()
        return out
    }

    private fun isBacklit(img: Mat): Boolean {
        val g = Mat()
        Imgproc.cvtColor(img, g, Imgproc.COLOR_BGR2GRAY)
        val all = Core.mean(g).`val`[0]
        val cw = g.cols() * 2 / 5
        val ch = g.rows() * 2 / 5
        val center = Mat(g, Rect((g.cols() - cw) / 2, (g.rows() - ch) / 2, cw, ch))
        val c = Core.mean(center).`val`[0]
        g.release()
        return all > 60.0 && c < all * 0.7
    }

    private fun clampRect(r: Rect, m: Mat): Rect {
        val x = r.x.coerceIn(0, max(0, m.cols() - 1))
        val y = r.y.coerceIn(0, max(0, m.rows() - 1))
        val w = r.width.coerceIn(1, m.cols() - x)
        val h = r.height.coerceIn(1, m.rows() - y)
        return Rect(x, y, w, h)
    }

    // ---------- Guardado ----------

    fun save(mat: Mat): Uri? {
        val rgba = Mat()
        Imgproc.cvtColor(mat, rgba, Imgproc.COLOR_BGR2RGBA)
        val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bmp)
        rgba.release()

        val name = "REDSTONE_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".jpg"
        val values = ContentValues()
        values.put(MediaStore.Images.Media.DISPLAY_NAME, name)
        values.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
        values.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/REDSTONE")
        values.put(MediaStore.Images.Media.IS_PENDING, 1)

        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        if (uri == null) {
            bmp.recycle()
            return null
        }
        resolver.openOutputStream(uri)?.use { os ->
            bmp.compress(Bitmap.CompressFormat.JPEG, 95, os)
        }
        bmp.recycle()
        val done = ContentValues()
        done.put(MediaStore.Images.Media.IS_PENDING, 0)
        resolver.update(uri, done, null, null)
        return uri
    }
}
