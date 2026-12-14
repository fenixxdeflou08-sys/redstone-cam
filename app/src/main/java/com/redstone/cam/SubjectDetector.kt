package com.redstone.cam

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.media.Image
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.util.concurrent.Executors

/**
 * Reconocimiento en vivo con EfficientDet (80 tipos de objetos COCO: personas,
 * animales, vehículos, etc.), sin internet. Asigna un id a cada objeto para poder seguirlo.
 */
class SubjectDetector(context: Context) {

    /** rect va normalizado 0..1 en la imagen ya girada a vertical (igual que la vista previa). */
    data class Box(val rect: RectF, val id: Int?, val label: String?, val priority: Boolean)

    companion object {
        private const val MODEL = "efficientdet_lite0.tflite"

        /** Personas y animales tienen prioridad como sujeto. */
        private val PRIORITY = setOf(
            "person", "bird", "cat", "dog", "horse", "sheep", "cow",
            "elephant", "bear", "zebra", "giraffe"
        )

        private val ES = mapOf(
            "person" to "Persona", "bicycle" to "Bicicleta", "car" to "Auto", "motorcycle" to "Moto",
            "airplane" to "Avión", "bus" to "Bus", "train" to "Tren", "truck" to "Camión", "boat" to "Bote",
            "traffic light" to "Semáforo", "fire hydrant" to "Grifo", "stop sign" to "Señal Pare",
            "parking meter" to "Parquímetro", "bench" to "Banca", "bird" to "Pájaro", "cat" to "Gato",
            "dog" to "Perro", "horse" to "Caballo", "sheep" to "Oveja", "cow" to "Vaca",
            "elephant" to "Elefante", "bear" to "Oso", "zebra" to "Cebra", "giraffe" to "Jirafa",
            "backpack" to "Mochila", "umbrella" to "Paraguas", "handbag" to "Cartera", "tie" to "Corbata",
            "suitcase" to "Maleta", "frisbee" to "Frisbee", "skis" to "Esquís", "snowboard" to "Snowboard",
            "sports ball" to "Pelota", "kite" to "Volantín", "baseball bat" to "Bate",
            "baseball glove" to "Guante", "skateboard" to "Skate", "surfboard" to "Tabla de surf",
            "tennis racket" to "Raqueta", "bottle" to "Botella", "wine glass" to "Copa", "cup" to "Taza",
            "fork" to "Tenedor", "knife" to "Cuchillo", "spoon" to "Cuchara", "bowl" to "Bowl",
            "banana" to "Plátano", "apple" to "Manzana", "sandwich" to "Sándwich", "orange" to "Naranja",
            "broccoli" to "Brócoli", "carrot" to "Zanahoria", "hot dog" to "Completo", "pizza" to "Pizza",
            "donut" to "Dona", "cake" to "Torta", "chair" to "Silla", "couch" to "Sillón",
            "potted plant" to "Planta", "bed" to "Cama", "dining table" to "Mesa", "toilet" to "WC",
            "tv" to "Pantalla", "laptop" to "Notebook", "mouse" to "Mouse", "remote" to "Control remoto",
            "keyboard" to "Teclado", "cell phone" to "Celular", "microwave" to "Microondas",
            "oven" to "Horno", "toaster" to "Tostador", "sink" to "Lavaplatos", "refrigerator" to "Refrigerador",
            "book" to "Libro", "clock" to "Reloj", "vase" to "Florero", "scissors" to "Tijeras",
            "teddy bear" to "Peluche", "hair drier" to "Secador", "toothbrush" to "Cepillo de dientes"
        )
    }

    private val executor = Executors.newSingleThreadExecutor()
    private var detector: ObjectDetector? = null
    private var tracked = ArrayList<Box>()
    private var nextId = 1

    val available: Boolean get() = detector != null

    @Volatile
    var busy = false
        private set

    init {
        try {
            val options = ObjectDetector.ObjectDetectorOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath(MODEL).build())
                .setRunningMode(RunningMode.IMAGE)
                .setMaxResults(6)
                .setScoreThreshold(0.4f)
                .build()
            detector = ObjectDetector.createFromOptions(context, options)
        } catch (e: Throwable) {
            detector = null
        }
    }

    /** Convierte el frame (y lo cierra enseguida), detecta en segundo plano y llama a done. */
    fun process(image: Image, rotation: Int, done: (List<Box>) -> Unit) {
        val det = detector
        if (det == null) {
            image.close()
            return
        }
        busy = true
        val bmp: Bitmap
        try {
            bmp = toUprightBitmap(image, rotation)
        } catch (e: Throwable) {
            busy = false
            return
        } finally {
            image.close()
        }
        executor.execute {
            try {
                val result = det.detect(BitmapImageBuilder(bmp).build())
                val w = bmp.width.toFloat()
                val h = bmp.height.toFloat()
                val raw = result.detections().map { d ->
                    val b = d.boundingBox()
                    val name = d.categories().firstOrNull()?.categoryName() ?: ""
                    Box(
                        RectF(b.left / w, b.top / h, b.right / w, b.bottom / h),
                        null, name, PRIORITY.contains(name)
                    )
                }
                done(track(raw))
            } catch (e: Throwable) {
                // frame perdido, no pasa nada
            } finally {
                bmp.recycle()
                busy = false
            }
        }
    }

    private fun toUprightBitmap(image: Image, rotation: Int): Bitmap {
        val w = image.width
        val h = image.height
        val yuv = Mat(h + h / 2, w, CvType.CV_8UC1)
        yuv.put(0, 0, YuvUtils.toNv21(image))
        val rgba = Mat()
        Imgproc.cvtColor(yuv, rgba, Imgproc.COLOR_YUV2RGBA_NV21)
        yuv.release()
        val code = when (rotation) {
            90 -> Core.ROTATE_90_CLOCKWISE
            180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_COUNTERCLOCKWISE
            else -> -1
        }
        val up: Mat
        if (code >= 0) {
            up = Mat()
            Core.rotate(rgba, up, code)
            rgba.release()
        } else {
            up = rgba
        }
        val bmp = Bitmap.createBitmap(up.cols(), up.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(up, bmp)
        up.release()
        return bmp
    }

    /** Seguimiento simple: si un objeto se parece en posición a uno anterior, conserva su id. */
    private fun track(raw: List<Box>): List<Box> {
        val out = ArrayList<Box>()
        val prev = ArrayList(tracked)
        for (b in raw) {
            var bestIdx = -1
            var bestIou = 0.3f
            for (i in prev.indices) {
                val v = iou(prev[i].rect, b.rect)
                if (v > bestIou) {
                    bestIou = v
                    bestIdx = i
                }
            }
            val id = if (bestIdx >= 0) prev.removeAt(bestIdx).id else nextId++
            out.add(Box(b.rect, id, ES[b.label] ?: b.label, b.priority))
        }
        tracked = out
        return out
    }

    private fun iou(a: RectF, b: RectF): Float {
        val l = maxOf(a.left, b.left)
        val t = maxOf(a.top, b.top)
        val r = minOf(a.right, b.right)
        val bt = minOf(a.bottom, b.bottom)
        if (r <= l || bt <= t) return 0f
        val inter = (r - l) * (bt - t)
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union > 0f) inter / union else 0f
    }

    fun close() {
        try {
            detector?.close()
        } catch (_: Throwable) {
        }
        executor.shutdown()
    }
}
