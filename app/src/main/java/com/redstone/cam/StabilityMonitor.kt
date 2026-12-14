package com.redstone.cam

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.SystemClock
import kotlin.math.sqrt

/** Usa el giroscopio para disparar recién cuando el teléfono está quieto. */
class StabilityMonitor(context: Context) : SensorEventListener {

    private val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gyro: Sensor? = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val size = 256
    private val times = LongArray(size)
    private val mags = FloatArray(size)
    private var idx = 0
    private var count = 0

    fun start() {
        gyro?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
    }

    fun stop() {
        sm.unregisterListener(this)
    }

    @Synchronized
    override fun onSensorChanged(event: SensorEvent) {
        val x = event.values[0]
        val y = event.values[1]
        val z = event.values[2]
        times[idx] = SystemClock.elapsedRealtime()
        mags[idx] = sqrt(x * x + y * y + z * z)
        idx = (idx + 1) % size
        if (count < size) count++
    }

    /** true si en los últimos windowMs el giro nunca superó thresh (rad/s). */
    @Synchronized
    fun isStable(windowMs: Long, thresh: Float): Boolean {
        if (gyro == null) return true
        val now = SystemClock.elapsedRealtime()
        for (i in 0 until count) {
            val j = (idx - 1 - i + size) % size
            if (now - times[j] > windowMs) return true
            if (mags[j] > thresh) return false
        }
        return false
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
}
