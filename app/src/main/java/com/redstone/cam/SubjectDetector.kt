package com.redstone.cam

import android.graphics.RectF
import android.media.Image
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions

/** Reconocimiento de objetos en vivo (ML Kit, funciona sin internet). */
class SubjectDetector {

    /** rect va normalizado 0..1 en la imagen ya girada a vertical (igual que la vista previa). */
    data class Box(val rect: RectF, val id: Int?, val label: String?)

    private val detector = ObjectDetection.getClient(
        ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.STREAM_MODE)
            .enableMultipleObjects()
            .enableClassification()
            .build()
    )

    @Volatile
    var busy = false
        private set

    /** Procesa el frame y lo cierra al terminar. */
    fun process(image: Image, rotation: Int, done: (List<Box>) -> Unit) {
        busy = true
        val w: Float
        val h: Float
        if (rotation % 180 == 0) {
            w = image.width.toFloat()
            h = image.height.toFloat()
        } else {
            w = image.height.toFloat()
            h = image.width.toFloat()
        }
        val input = try {
            InputImage.fromMediaImage(image, rotation)
        } catch (e: Exception) {
            image.close()
            busy = false
            return
        }
        detector.process(input)
            .addOnSuccessListener { objects ->
                val boxes = objects.map { o ->
                    val b = o.boundingBox
                    Box(
                        RectF(b.left / w, b.top / h, b.right / w, b.bottom / h),
                        o.trackingId,
                        traducir(o.labels.firstOrNull()?.text)
                    )
                }
                done(boxes)
            }
            .addOnCompleteListener {
                image.close()
                busy = false
            }
    }

    /** Las categorías de ML Kit vienen en inglés. */
    private fun traducir(label: String?): String? = when (label?.lowercase()) {
        null, "" -> null
        "fashion good" -> "Ropa / accesorio"
        "home good" -> "Objeto del hogar"
        "food" -> "Comida"
        "place" -> "Lugar"
        "plant" -> "Planta"
        else -> label
    }

    fun close() {
        detector.close()
    }
}
