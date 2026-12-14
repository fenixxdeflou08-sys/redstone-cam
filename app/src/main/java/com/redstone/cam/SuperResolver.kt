package com.redstone.cam

import android.content.Context
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.imgproc.Imgproc
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * Super-resolución por IA (modelo ESRGAN en TensorFlow Lite, x4).
 * El modelo va en assets/esrgan.tflite; si no está, la app funciona igual sin IA.
 * Procesa la imagen por bloques con traslape para que no se noten las uniones.
 */
class SuperResolver(context: Context) {

    companion object {
        private const val MODEL = "esrgan.tflite"
        private const val PAD = 4
    }

    private var interpreter: Interpreter? = null
    private var inSize = 0
    private var outSize = 0

    val available: Boolean get() = interpreter != null

    init {
        try {
            val fd = context.assets.openFd(MODEL)
            val buffer = FileInputStream(fd.fileDescriptor).channel.map(
                FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength
            )
            val options = Interpreter.Options()
            options.setNumThreads(4)
            options.setUseXNNPACK(true)
            val itp = Interpreter(buffer, options)
            val inT = itp.getInputTensor(0)
            val outT = itp.getOutputTensor(0)
            if (inT.dataType() == DataType.FLOAT32 && outT.dataType() == DataType.FLOAT32) {
                inSize = inT.shape()[1]
                outSize = outT.shape()[1]
                if (inSize > 2 * PAD && outSize > inSize) interpreter = itp else itp.close()
            } else {
                itp.close()
            }
        } catch (e: Exception) {
            interpreter = null
        }
    }

    /** Escala x4 (según el modelo) una imagen BGR 8 bits. Devuelve una Mat nueva BGR 8 bits. */
    fun upscale(bgr: Mat, onProgress: (Int) -> Unit): Mat {
        val itp = interpreter ?: return bgr.clone()
        val scale = outSize / inSize
        val step = inSize - 2 * PAD

        val rgb = Mat()
        Imgproc.cvtColor(bgr, rgb, Imgproc.COLOR_BGR2RGB)
        val w = rgb.cols()
        val h = rgb.rows()
        val tilesX = (w + step - 1) / step
        val tilesY = (h + step - 1) / step
        val padRight = tilesX * step - w + PAD
        val padBottom = tilesY * step - h + PAD

        val padded8 = Mat()
        Core.copyMakeBorder(rgb, padded8, PAD, padBottom, PAD, padRight, Core.BORDER_REFLECT)
        rgb.release()
        val padded = Mat()
        padded8.convertTo(padded, CvType.CV_32FC3)
        padded8.release()

        val out = Mat(tilesY * step * scale, tilesX * step * scale, CvType.CV_32FC3)
        val inBuf = ByteBuffer.allocateDirect(4 * inSize * inSize * 3).order(ByteOrder.nativeOrder())
        val outBuf = ByteBuffer.allocateDirect(4 * outSize * outSize * 3).order(ByteOrder.nativeOrder())
        val inArr = FloatArray(inSize * inSize * 3)
        val outArr = FloatArray(outSize * outSize * 3)
        val c0 = PAD * scale
        val cs = step * scale

        val total = tilesX * tilesY
        var done = 0
        var lastPct = -1
        for (ty in 0 until tilesY) {
            for (tx in 0 until tilesX) {
                val x = tx * step
                val y = ty * step
                val tile = Mat(padded, Rect(x, y, inSize, inSize)).clone()
                tile.get(0, 0, inArr)
                tile.release()
                inBuf.rewind()
                inBuf.asFloatBuffer().put(inArr)
                inBuf.rewind()
                outBuf.rewind()
                itp.run(inBuf, outBuf)
                outBuf.rewind()
                outBuf.asFloatBuffer().get(outArr)
                val o = Mat(outSize, outSize, CvType.CV_32FC3)
                o.put(0, 0, outArr)
                val src = Mat(o, Rect(c0, c0, cs, cs))
                val dst = Mat(out, Rect(x * scale, y * scale, cs, cs))
                src.copyTo(dst)
                o.release()
                done++
                val pct = done * 100 / total
                if (pct != lastPct && pct % 5 == 0) {
                    lastPct = pct
                    onProgress(pct)
                }
            }
        }
        padded.release()

        val cropped = Mat(out, Rect(0, 0, w * scale, h * scale))
        val out8 = Mat()
        cropped.convertTo(out8, CvType.CV_8UC3)
        out.release()
        val result = Mat()
        Imgproc.cvtColor(out8, result, Imgproc.COLOR_RGB2BGR)
        out8.release()
        return result
    }
}
