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
        private const val DENOISE_MAX_PIXELS = 6_000_000L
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
        val k = if (frames.size >= 3 && p.digitalFactor >= 1.8f) 2 else 1
        val fused = if (frames.size > 1) {
            progress(if (k > 1) "Súper-resolución con ${frames.size} fotos…" else "Alineando y fusionando ${frames.size} fotos…")
            fuse(frames, k)
        } else {
            frames[0].clone()
        }
        val factor = p.digitalFactor / k

        val r0 = p.inner
        val inner = clampRect(Rect(r0.x * k, r0.y * k, r0.width * k, r0.height * k), fused)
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
        val willUseAi = p.digitalFactor >= 5f && factor > 1.01f && p.useAi && sr.available && img.total() <= AI_MAX_PIXELS
        if (p.sharpen > 0.01f && !willUseAi) {
            val s = sharpenLuma(img, p.sharpen * 0.8, 1.0)
            img.release()
            img = s
        }

        // 3) Escalado al zoom pedido (IA si se puede, si no bicúbico).
        if (factor > 1.01f) {
            var tw = img.cols() * factor.toDouble()
            var th = img.rows() * factor.toDouble()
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
        // Detalle final a la resolución de salida: contraste local suave + nitidez proporcional al zoom.
        if (p.sharpen > 0.01f && factor > 1.01f) {
            val sig = (0.8 + 0.35 * factor).coerceIn(1.0, 3.0)
            val amt = (if (aiUsed) 0.4 else 1.0) * p.sharpen * 2.0
            val s = sharpenLuma(img, amt, sig)
            img.release()
            img = s
            val lc = localContrast(img, 1.4)
            img.release()
            img = lc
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

    /**
     * Alinea y promedia la ráfaga. Con k = 2 hace súper-resolución multi-foto:
     * cada foto (movida unas fracciones de píxel por el pulso) se proyecta sobre
     * una grilla del doble de resolución; al promediarlas aparece detalle real.
     */
    private fun fuse(frames: List<Mat>, k: Int): Mat {
        val first = frames[0]
        val s = min(1.0, ALIGN_SIDE / max(first.cols(), first.rows()).toDouble())
        val grays = frames.map { smallGray(it, s) }
        val sharpness = grays.map { laplacianVariance(it) }

        var refIdx = 0
        for (i in sharpness.indices) if (sharpness[i] > sharpness[refIdx]) refIdx = i
        val best = sharpness[refIdx]

        val ref = frames[refIdx]
        val outSize = Size(ref.cols() * k.toDouble(), ref.rows() * k.toDouble())
        val refFullGray = if (k > 1) smallGray(ref, 1.0) else null
        val acc = Mat.zeros(outSize, CvType.CV_32FC3)
        var count = 0
        for (i in frames.indices) {
            // Descarta fotos movidas (mucho menos nítidas que la mejor).
            if (i != refIdx && sharpness[i] < best * 0.7) continue
            val warp = if (i == refIdx) Mat.eye(2, 3, CvType.CV_32F)
            else estimate(grays[refIdx], grays[i], s, refFullGray, frames[i]) ?: continue
            // Mapa inverso hacia la grilla k veces más grande: x_src = A·(x_dst/k) + t
            val m = Mat(2, 3, CvType.CV_32F)
            for (r in 0..1) {
                m.put(r, 0, warp.get(r, 0)[0] / k)
                m.put(r, 1, warp.get(r, 1)[0] / k)
                m.put(r, 2, warp.get(r, 2)[0])
            }
            warp.release()
            val aligned = Mat()
            Imgproc.warpAffine(
                frames[i], aligned, m, outSize,
                (if (k > 1) Imgproc.INTER_CUBIC else Imgproc.INTER_LINEAR) + Imgproc.WARP_INVERSE_MAP,
                Core.BORDER_REFLECT
            )
            m.release()
            Imgproc.accumulate(aligned, acc)
            aligned.release()
            count++
        }
        lastUsed = max(1, count)
        grays.forEach { it.release() }
        refFullGray?.release()

        val out = Mat()
        acc.convertTo(out, CvType.CV_8UC3, 1.0 / max(1, count))
        acc.release()
        return out
    }

    /** Alineación: primero gruesa (imagen reducida) y, para súper-resolución, fina a tamaño completo. */
    private fun estimate(refSmall: Mat, small: Mat, s: Double, refFull: Mat?, full: Mat): Mat? {
        val warp = Mat.eye(2, 3, CvType.CV_32F)
        try {
            val rho = Video.findTransformECC(
                refSmall, small, warp, Video.MOTION_EUCLIDEAN,
                TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 60, 1e-5), Mat(), 5
            )
            if (rho < 0.65) {
                warp.release()
                return null
            }
        } catch (e: Exception) {
            warp.release()
            return null
        }
        warp.put(0, 2, warp.get(0, 2)[0] / s)
        warp.put(1, 2, warp.get(1, 2)[0] / s)
        if (refFull != null && s < 0.999) {
            val g = smallGray(full, 1.0)
            try {
                Video.findTransformECC(
                    refFull, g, warp, Video.MOTION_EUCLIDEAN,
                    TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 25, 1e-6), Mat(), 3
                )
            } catch (e: Exception) {
                // Se queda con la alineación gruesa.
            }
            g.release()
        }
        return warp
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

    private fun localContrast(src: Mat, clip: Double): Mat {
        val ycc = Mat()
        Imgproc.cvtColor(src, ycc, Imgproc.COLOR_BGR2YCrCb)
        val ch = ArrayList<Mat>()
        Core.split(ycc, ch)
        val y2 = Mat()
        Imgproc.createCLAHE(clip, Size(8.0, 8.0)).apply(ch[0], y2)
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
