package com.redstone.cam

import android.media.Image
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.imgproc.Imgproc

/** Conversión de frames YUV_420_888 de Camera2 a Mat BGR de OpenCV. */
object YuvUtils {

    /** Copia un Image YUV_420_888 a un arreglo NV21 respetando strides. */
    fun toNv21(image: Image): ByteArray {
        val w = image.width
        val h = image.height
        val ySize = w * h
        val out = ByteArray(ySize + ySize / 2)

        val yPlane = image.planes[0]
        val yBuf = yPlane.buffer.duplicate()
        val yRow = yPlane.rowStride
        val yPix = yPlane.pixelStride
        if (yPix == 1) {
            for (r in 0 until h) {
                yBuf.position(r * yRow)
                yBuf.get(out, r * w, w)
            }
        } else {
            var i = 0
            for (r in 0 until h) {
                val base = r * yRow
                for (c in 0 until w) {
                    out[i++] = yBuf.get(base + c * yPix)
                }
            }
        }

        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val uBuf = uPlane.buffer.duplicate()
        val vBuf = vPlane.buffer.duplicate()
        val uRow = uPlane.rowStride
        val uPix = uPlane.pixelStride
        val vRow = vPlane.rowStride
        val vPix = vPlane.pixelStride
        val cw = w / 2
        val ch = h / 2
        var o = ySize
        for (r in 0 until ch) {
            val ub = r * uRow
            val vb = r * vRow
            for (c in 0 until cw) {
                out[o++] = vBuf.get(vb + c * vPix)
                out[o++] = uBuf.get(ub + c * uPix)
            }
        }
        return out
    }

    /** Convierte a BGR y, si se indica, recorta enseguida para ahorrar memoria. */
    fun toBgr(image: Image, crop: Rect?): Mat {
        val w = image.width
        val h = image.height
        val nv21 = toNv21(image)
        val yuv = Mat(h + h / 2, w, CvType.CV_8UC1)
        yuv.put(0, 0, nv21)
        val bgr = Mat()
        Imgproc.cvtColor(yuv, bgr, Imgproc.COLOR_YUV2BGR_NV21)
        yuv.release()
        if (crop == null) return bgr
        val cropped = Mat(bgr, crop).clone()
        bgr.release()
        return cropped
    }
}
