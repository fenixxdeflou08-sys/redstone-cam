package com.redstone.cam

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import android.view.View.MeasureSpec
import android.widget.FrameLayout

/** Contenedor con proporción fija 3:4 (vertical), igual que el sensor. */
class AspectFrameLayout(context: Context, attrs: AttributeSet?) : FrameLayout(context, attrs) {
    private val ratio = 4f / 3f

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        var w = MeasureSpec.getSize(widthMeasureSpec)
        var h = (w * ratio).toInt()
        val maxH = MeasureSpec.getSize(heightMeasureSpec)
        if (MeasureSpec.getMode(heightMeasureSpec) != MeasureSpec.UNSPECIFIED && h > maxH && maxH > 0) {
            h = maxH
            w = (h / ratio).toInt()
        }
        super.onMeasure(
            MeasureSpec.makeMeasureSpec(w, MeasureSpec.EXACTLY),
            MeasureSpec.makeMeasureSpec(h, MeasureSpec.EXACTLY)
        )
    }
}

/** Dibuja los objetos reconocidos; el sujeto fijado va en rojo. */
class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    var boxes: List<SubjectDetector.Box> = emptyList()
    var selectedId: Int? = null
    var extraScale = 1f
    var focusX = -1f
    var focusY = -1f

    private val density = resources.displayMetrics.density

    private val paintBox = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f * density
        color = Color.argb(200, 255, 255, 255)
    }
    private val paintSel = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
        color = Color.rgb(229, 57, 53)
    }
    private val paintText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 13f * density
        setShadowLayer(3f, 0f, 0f, Color.BLACK)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        for (b in boxes) {
            val l = w / 2f + (b.rect.left - 0.5f) * w * extraScale
            val t = h / 2f + (b.rect.top - 0.5f) * h * extraScale
            val r = w / 2f + (b.rect.right - 0.5f) * w * extraScale
            val bt = h / 2f + (b.rect.bottom - 0.5f) * h * extraScale
            val selected = b.id != null && b.id == selectedId
            canvas.drawRoundRect(RectF(l, t, r, bt), 10f * density, 10f * density, if (selected) paintSel else paintBox)
            val label = if (selected) "SUJETO · " + (b.label ?: "") else b.label
            if (label != null) canvas.drawText(label, l + 6f * density, t - 6f * density, paintText)
        }
        if (focusX >= 0f && focusY >= 0f) {
            canvas.drawCircle(focusX, focusY, 28f * density, paintBox)
        }
    }
}
