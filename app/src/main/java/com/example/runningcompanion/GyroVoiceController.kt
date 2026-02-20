package com.example.runningcompanion

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.media.MediaPlayer
import android.media.PlaybackParams
import android.util.Log

/**
 * Maps sensor axes to real-time voice morphing parameters.
 *
 * Uses TWO sensors:
 *   Gravity sensor (absolute tilt position — holds value when still):
 *     Y (tilt forward/back) → pitch shift
 *     X (tilt left/right) → delay amount (0–500ms echo)
 *   Gyroscope (rotation rate — only active while moving):
 *     Z (spin/rotate) → speed
 *     magnitude(X,Y,Z) → background white noise volume
 *
 * Layer 1 (real-time, ~50Hz): pitch, speed via MediaPlayer
 * Layer 2 (per-chunk DSP): delay read by KokoroTtsEngine
 * Background: continuous white noise AudioTrack, volume = gyro movement
 */
class GyroVoiceController(context: Context) : SensorEventListener {

    companion object {
        private const val TAG = "GyroVoiceController"
        private const val EMA_ALPHA = 0.08f

        // Pitch: gravity Y maps to 0.5x–2.0x
        private const val PITCH_MIN = 0.5f
        private const val PITCH_MAX = 2.0f
        private const val PITCH_CENTER = 1.0f

        // Speed: gyro Z-axis maps to 1.0x–2.0x
        private const val SPEED_MIN = 1.0f
        private const val SPEED_MAX = 2.0f

        // Delay: gravity X maps 0–500ms
        private const val DELAY_MAX_MS = 500f

        // Background brown noise: gyro magnitude maps volume 0.0–0.50
        private const val NOISE_VOLUME_MAX = 0.50f

        // Gravity range for mapping (m/s²) — 9.8 = fully tilted 90°
        private const val GRAVITY_RANGE = 9.8f

        // Gyroscope range (rad/s) — typical hand movement
        private const val GYRO_RANGE = 3.0f

        // AudioTrack config for continuous noise
        private const val NOISE_SAMPLE_RATE = 16000
    }

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gyroscope: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val gravitySensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GRAVITY)

    val hasSensors: Boolean get() = gyroscope != null && gravitySensor != null

    // Smoothed gyro values (rad/s) — for speed and noise
    @Volatile private var smoothGyroZ = 0f
    @Volatile private var smoothGyroMag = 0f

    // Smoothed gravity values (m/s²) — for pitch and delay
    @Volatile private var smoothGravX = 0f
    @Volatile private var smoothGravY = 0f

    // Mapped parameters (read by UI and TTS engine)
    @Volatile var pitch = PITCH_CENTER; private set
    @Volatile var speed = SPEED_MIN; private set
    @Volatile var delayMs = 0f; private set
    @Volatile var noiseLevel = 0f; private set  // 0.0–1.0 normalized for UI

    /** Set this to the currently playing MediaPlayer. Null it on completion/error. */
    @Volatile var activePlayer: MediaPlayer? = null

    private var isRunning = false

    // Continuous background noise
    private var noiseTrack: AudioTrack? = null
    private var noiseThread: Thread? = null
    @Volatile private var noiseRunning = false

    fun start() {
        if (!hasSensors) {
            Log.w(TAG, "Missing sensors (gyro=${gyroscope != null}, gravity=${gravitySensor != null}) — voice morph disabled")
            return
        }
        if (isRunning) return
        sensorManager.registerListener(this, gyroscope, SensorManager.SENSOR_DELAY_GAME)
        sensorManager.registerListener(this, gravitySensor, SensorManager.SENSOR_DELAY_GAME)
        startNoiseTrack()
        isRunning = true
        Log.d(TAG, "Sensor listeners started (gyroscope + gravity)")
    }

    fun stop() {
        if (!isRunning) return
        sensorManager.unregisterListener(this)
        stopNoiseTrack()
        isRunning = false
        activePlayer = null
        // Reset to defaults
        smoothGyroZ = 0f; smoothGyroMag = 0f
        smoothGravX = 0f; smoothGravY = 0f
        pitch = PITCH_CENTER; speed = SPEED_MIN
        delayMs = 0f; noiseLevel = 0f
        Log.d(TAG, "Sensor listeners stopped")
    }

    /** Snapshot of current parameters for UI display. */
    data class Snapshot(
        val pitch: Float,
        val speed: Float,
        val delayMs: Float,
        val noiseLevel: Float,
        val hasSensors: Boolean
    )

    fun snapshot(): Snapshot = Snapshot(pitch, speed, delayMs, noiseLevel, hasSensors)

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_GRAVITY -> onGravity(event)
            Sensor.TYPE_GYROSCOPE -> onGyroscope(event)
        }
        applyToPlayer()
    }

    private fun onGravity(event: SensorEvent) {
        val rawX = event.values[0]
        val rawY = event.values[1]

        smoothGravX = smoothGravX + EMA_ALPHA * (rawX - smoothGravX)
        smoothGravY = smoothGravY + EMA_ALPHA * (rawY - smoothGravY)

        // Gravity Y → pitch (0.5x–2.0x, centered when flat)
        val yNorm = (smoothGravY / GRAVITY_RANGE).coerceIn(-1f, 1f)
        pitch = if (yNorm >= 0) {
            PITCH_CENTER + yNorm * (PITCH_MAX - PITCH_CENTER)
        } else {
            PITCH_CENTER + yNorm * (PITCH_CENTER - PITCH_MIN)
        }

        // Gravity X → delay amount (0–500ms, absolute tilt)
        val xNorm = (kotlin.math.abs(smoothGravX) / GRAVITY_RANGE).coerceIn(0f, 1f)
        delayMs = xNorm * DELAY_MAX_MS
    }

    private fun onGyroscope(event: SensorEvent) {
        val rawX = event.values[0]
        val rawY = event.values[1]
        val rawZ = event.values[2]

        // Smooth Z for speed
        smoothGyroZ = smoothGyroZ + EMA_ALPHA * (rawZ - smoothGyroZ)

        // Smooth magnitude for noise
        val mag = kotlin.math.sqrt(rawX * rawX + rawY * rawY + rawZ * rawZ)
        smoothGyroMag = smoothGyroMag + EMA_ALPHA * (mag - smoothGyroMag)

        // Gyro Z → speed (1.0x–2.0x)
        val zNorm = (kotlin.math.abs(smoothGyroZ) / GYRO_RANGE).coerceIn(0f, 1f)
        speed = SPEED_MIN + zNorm * (SPEED_MAX - SPEED_MIN)

        // Gyro magnitude → noise volume (still=silent, moving=loud)
        val magNorm = (smoothGyroMag / GYRO_RANGE).coerceIn(0f, 1f)
        noiseLevel = magNorm
        try {
            noiseTrack?.setVolume(magNorm * NOISE_VOLUME_MAX)
        } catch (_: Exception) {}
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    /** Apply current pitch/speed to the active MediaPlayer. Race-safe. */
    fun applyToPlayer() {
        val mp = activePlayer ?: return
        try {
            mp.playbackParams = PlaybackParams()
                .setPitch(pitch)
                .setSpeed(speed)
        } catch (e: IllegalStateException) {
            // Player was released between null-check and call — harmless
        } catch (e: Exception) {
            Log.w(TAG, "Failed to apply params to player", e)
        }
    }

    private fun startNoiseTrack() {
        val bufSize = AudioTrack.getMinBufferSize(
            NOISE_SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(NOISE_SAMPLE_RATE)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(bufSize)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()

        track.setVolume(0f) // start silent
        track.play()
        noiseTrack = track
        noiseRunning = true

        noiseThread = Thread {
            val buffer = ShortArray(bufSize / 2)
            val rng = java.util.Random()
            var brownState = 0f // random walk state for brown noise
            while (noiseRunning) {
                for (i in buffer.indices) {
                    // Brown noise: integrate white noise (random walk), leak to prevent drift
                    brownState = brownState * 0.998f + (rng.nextFloat() * 2f - 1f) * 0.05f
                    brownState = brownState.coerceIn(-1f, 1f)
                    buffer[i] = (brownState * 32767f).toInt().toShort()
                }
                track.write(buffer, 0, buffer.size)
            }
        }.apply {
            isDaemon = true
            name = "GyroNoise"
            start()
        }
        Log.d(TAG, "Background noise AudioTrack started")
    }

    private fun stopNoiseTrack() {
        noiseRunning = false
        noiseThread?.join(500)
        noiseThread = null
        try {
            noiseTrack?.stop()
            noiseTrack?.release()
        } catch (_: Exception) {}
        noiseTrack = null
        Log.d(TAG, "Background noise AudioTrack stopped")
    }
}
