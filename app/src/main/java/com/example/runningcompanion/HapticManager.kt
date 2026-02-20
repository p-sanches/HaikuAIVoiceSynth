package com.example.runningcompanion

import android.content.Context
import android.os.VibrationEffect
import android.os.Vibrator
import android.util.Log

class HapticManager(context: Context) {
    companion object {
        private const val TAG = "HapticManager"

        // Amplitude range: 0–255
        // Low rumble: barely perceptible continuous vibration
        private const val AMPLITUDE_LOW = 15
        // Medium: noticeably stronger for LLM processing
        private const val AMPLITUDE_MEDIUM = 55
    }

    private val vibrator = context.getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
    private val hasAmplitudeControl = vibrator.hasAmplitudeControl()

    fun lowRumble() {
        if (!hasAmplitudeControl) {
            Log.w(TAG, "Device does not support amplitude control")
            return
        }
        // Continuous repeating pattern: 0ms off, 500ms on
        val effect = VibrationEffect.createWaveform(
            longArrayOf(0, 500),
            intArrayOf(0, AMPLITUDE_LOW),
            0 // repeat from index 0
        )
        vibrator.vibrate(effect)
    }

    fun mediumRumble() {
        if (!hasAmplitudeControl) return
        val effect = VibrationEffect.createWaveform(
            longArrayOf(0, 500),
            intArrayOf(0, AMPLITUDE_MEDIUM),
            0
        )
        vibrator.vibrate(effect)
    }

    fun stop() {
        vibrator.cancel()
    }
}
