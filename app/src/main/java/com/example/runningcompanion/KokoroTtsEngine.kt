package com.example.runningcompanion

import android.content.Context
import android.media.MediaPlayer
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import kotlin.coroutines.resume
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random

/**
 * Kokoro-82M TTS engine using ONNX Runtime.
 * Replaces Android's built-in TextToSpeech with on-device neural TTS.
 *
 * Pipeline: text → Phonemizer → KokoroTokenizer → ONNX inference → MediaPlayer playback
 */
class KokoroTtsEngine(private val context: Context) {
    companion object {
        private const val TAG = "KokoroTtsEngine"
        private const val ONNX_MODEL_NAME = "model_quantized.onnx"
        private const val VOICE_FILE_NAME = "af_nicole.bin"
        private const val SAMPLE_RATE = 24000
        private const val VOICE_DIM = 256
        private const val VOICE_ENTRIES = 510 // style vectors for token lengths 0..509
    }

    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var phonemizer: Phonemizer? = null
    private var voiceData: FloatArray? = null // flat array: VOICE_ENTRIES * VOICE_DIM floats
    @Volatile
    private var currentPlayer: MediaPlayer? = null

    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
    private val queue = Channel<SpeakRequest>(Channel.UNLIMITED)
    private var queueJob: Job? = null

    var isReady = false
        private set

    /** Callback fired on the main thread when an utterance finishes playing. */
    var onUtteranceDone: ((utteranceId: String) -> Unit)? = null

    /** Callback fired on the main thread when an utterance fails. */
    var onUtteranceError: ((utteranceId: String) -> Unit)? = null

    /** Optional gyroscope controller for real-time voice morphing. */
    var gyroController: GyroVoiceController? = null

    private data class SpeakRequest(
        val text: String,
        val utteranceId: String,
        val flush: Boolean,
        val isFinal: Boolean = false
    )

    /**
     * Initialize the engine: load ONNX model, voice embedding, and phonemizer.
     * Call from a coroutine on IO/Default dispatcher.
     */
    suspend fun initialize(): Boolean = withContext(Dispatchers.IO) {
        try {
            // Load phonemizer (CMU dict)
            phonemizer = Phonemizer(context)

            // Load ONNX model
            val modelFile = findFile(ONNX_MODEL_NAME)
            if (modelFile == null) {
                Log.e(TAG, "ONNX model not found. Push it to the device with:\n" +
                        "  adb push $ONNX_MODEL_NAME /data/local/tmp/$ONNX_MODEL_NAME")
                return@withContext false
            }

            ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
            }
            ortSession = ortEnv!!.createSession(modelFile.absolutePath, opts)
            Log.d(TAG, "ONNX model loaded from ${modelFile.absolutePath}")

            // Load voice embedding
            val voiceFile = findFile(VOICE_FILE_NAME)
            if (voiceFile == null) {
                Log.e(TAG, "Voice file not found. Push it to the device with:\n" +
                        "  adb push $VOICE_FILE_NAME /data/local/tmp/$VOICE_FILE_NAME")
                return@withContext false
            }

            val bytes = voiceFile.readBytes()
            val expected = VOICE_ENTRIES * VOICE_DIM * 4 // float32
            if (bytes.size != expected) {
                Log.e(TAG, "Voice file size mismatch: ${bytes.size} bytes (expected $expected)")
                return@withContext false
            }
            voiceData = FloatArray(VOICE_ENTRIES * VOICE_DIM)
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                .get(voiceData!!)
            Log.d(TAG, "Voice embedding loaded: af_nicole (${VOICE_ENTRIES}x${VOICE_DIM})")

            // Start queue processor
            queueJob = scope.launch { processQueue() }

            isReady = true
            Log.d(TAG, "KokoroTtsEngine initialized successfully")
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize KokoroTtsEngine", e)
            false
        }
    }

    /**
     * Queue text for synthesis and playback.
     * @param text The text to speak.
     * @param utteranceId Unique ID for tracking completion.
     * @param flush If true, clear the queue and stop current playback before queuing.
     */
    fun speak(text: String, utteranceId: String, flush: Boolean = false, isFinal: Boolean = false) {
        if (!isReady) {
            Log.w(TAG, "Engine not ready, ignoring speak request")
            return
        }
        scope.launch {
            if (flush) {
                while (queue.tryReceive().isSuccess) { /* discard */ }
                stopCurrentPlayer()
            }
            queue.send(SpeakRequest(text, utteranceId, flush, isFinal))
        }
    }

    /** Stop all playback and clear the queue. */
    fun stop() {
        scope.launch {
            while (queue.tryReceive().isSuccess) { /* discard */ }
            stopCurrentPlayer()
        }
    }

    /** Release all resources. */
    fun shutdown() {
        stop()
        queueJob?.cancel()
        scope.cancel()
        stopCurrentPlayer()
        ortSession?.close()
        ortEnv?.close()
        ortSession = null
        ortEnv = null
        phonemizer = null
        voiceData = null
        isReady = false
    }

    /** Stop and release the current MediaPlayer. Safe to call multiple times. */
    private fun stopCurrentPlayer() {
        try {
            currentPlayer?.let { mp ->
                if (mp.isPlaying) mp.stop()
                mp.release()
            }
        } catch (e: Exception) {
            Log.w(TAG, "Error stopping MediaPlayer", e)
        }
        currentPlayer = null
    }

    private suspend fun processQueue() {
        for (request in queue) {
            try {
                if (request.text.isNotBlank()) {
                    synthesizeAndPlay(request)
                }
                if (request.isFinal) {
                    withContext(Dispatchers.Main) {
                        onUtteranceDone?.invoke(request.utteranceId)
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "TTS failed for utterance ${request.utteranceId}", e)
                if (request.isFinal) {
                    withContext(Dispatchers.Main) {
                        onUtteranceError?.invoke(request.utteranceId)
                    }
                }
            }
        }
    }

    private suspend fun synthesizeAndPlay(request: SpeakRequest) {
        val text = request.text.trim()
        if (text.isEmpty()) return

        // 1. Phonemize
        val phonemes = phonemizer!!.phonemize(text)
        Log.d(TAG, "Phonemes: $phonemes")

        // 2. Tokenize
        val tokens = KokoroTokenizer.tokenize(phonemes)
        val contentLen = KokoroTokenizer.contentLength(tokens)
        Log.d(TAG, "Tokens: ${tokens.size} (content: $contentLen)")

        if (contentLen == 0) {
            Log.w(TAG, "No tokens produced for text: $text")
            return
        }

        // 3. Select style vector based on content token count — shape [1, 256]
        val styleIdx = contentLen.coerceIn(0, VOICE_ENTRIES - 1)
        val style = Array(1) { FloatArray(VOICE_DIM) }
        val offset = styleIdx * VOICE_DIM
        System.arraycopy(voiceData!!, offset, style[0], 0, VOICE_DIM)

        // 4. ONNX inference
        var audio = runInference(tokens, style)
        if (audio == null || audio.isEmpty()) {
            Log.w(TAG, "ONNX inference produced no audio")
            return
        }

        // 5. Apply audio effect
        audio = applyEffect(audio)

        // 6. Play via MediaPlayer (writes WAV to temp file, plays, waits for completion)
        playAudio(audio)
    }

    private fun runInference(tokens: LongArray, style: Array<FloatArray>): FloatArray? {
        val env = ortEnv ?: return null
        val session = ortSession ?: return null

        // input_ids: shape [1, N]
        val tokensTensor = OnnxTensor.createTensor(
            env,
            arrayOf(tokens) // [1][N]
        )

        // style: shape [1, 256]
        val styleTensor = OnnxTensor.createTensor(env, style)

        // speed: shape [1]
        val speedTensor = OnnxTensor.createTensor(env, floatArrayOf(1.0f))

        val inputs = mapOf(
            "input_ids" to tokensTensor,
            "style" to styleTensor,
            "speed" to speedTensor
        )

        return try {
            val results = session.run(inputs)
            // Output: audio shape [1, num_samples]
            val outputTensor = results[0]
            val audioArray = outputTensor.value
            // The output is float[][] (2D array)
            @Suppress("UNCHECKED_CAST")
            val audio2d = audioArray as? Array<FloatArray>
            audio2d?.get(0)
        } catch (e: Exception) {
            Log.e(TAG, "ONNX inference error", e)
            null
        } finally {
            tokensTensor.close()
            styleTensor.close()
            speedTensor.close()
        }
    }

    /**
     * Play audio samples via MediaPlayer by writing a temporary WAV file.
     * This uses a completely different audio path from AudioTrack, which
     * is broken on some devices (playbackHeadPosition stuck at 0).
     * Suspends until playback completes.
     */
    private suspend fun playAudio(audio: FloatArray) {
        // Convert float [-1.0, 1.0] to 16-bit PCM
        val pcm16 = ShortArray(audio.size)
        var peak = 0f
        for (i in audio.indices) {
            val clamped = audio[i].coerceIn(-1f, 1f)
            val abs = if (clamped < 0) -clamped else clamped
            if (abs > peak) peak = abs
            pcm16[i] = (clamped * 32767f).toInt().toShort()
        }
        Log.d(TAG, "Playing ${audio.size} samples (${audio.size / SAMPLE_RATE.toFloat()}s), peak=${"%.4f".format(peak)}")

        // Write to temporary WAV file
        val wavFile = File(context.cacheDir, "tts_chunk_${System.nanoTime()}.wav")
        try {
            writeWav(wavFile, pcm16)
            Log.d(TAG, "WAV written: ${wavFile.length()} bytes → ${wavFile.absolutePath}")

            // Play with MediaPlayer and suspend until done
            suspendCancellableCoroutine<Unit> { cont ->
                val mp = MediaPlayer()
                currentPlayer = mp
                try {
                    mp.setDataSource(wavFile.absolutePath)
                    mp.setOnCompletionListener {
                        Log.d(TAG, "MediaPlayer completed")
                        gyroController?.let { gc -> if (gc.activePlayer === it) gc.activePlayer = null }
                        it.release()
                        if (currentPlayer === it) currentPlayer = null
                        wavFile.delete()
                        if (cont.isActive) cont.resume(Unit)
                    }
                    mp.setOnErrorListener { player, what, extra ->
                        Log.e(TAG, "MediaPlayer error: what=$what, extra=$extra")
                        gyroController?.let { gc -> if (gc.activePlayer === player) gc.activePlayer = null }
                        player.release()
                        if (currentPlayer === player) currentPlayer = null
                        wavFile.delete()
                        if (cont.isActive) cont.resume(Unit)
                        true
                    }
                    mp.prepare()
                    mp.start()
                    Log.d(TAG, "MediaPlayer started, duration=${mp.duration}ms")

                    // Wire gyroscope controller to this player for real-time voice morphing
                    gyroController?.let { gc ->
                        gc.activePlayer = mp
                        gc.applyToPlayer() // apply initial gyro params immediately
                    }

                    cont.invokeOnCancellation {
                        gyroController?.let { gc -> if (gc.activePlayer === mp) gc.activePlayer = null }
                        try {
                            mp.stop()
                            mp.release()
                        } catch (_: Exception) {}
                        if (currentPlayer === mp) currentPlayer = null
                        wavFile.delete()
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "MediaPlayer setup failed", e)
                    mp.release()
                    if (currentPlayer === mp) currentPlayer = null
                    wavFile.delete()
                    if (cont.isActive) cont.resume(Unit)
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "playAudio failed", e)
            wavFile.delete()
        }
    }

    /**
     * Write 16-bit PCM mono samples as a WAV file.
     */
    private fun writeWav(file: File, pcm16: ShortArray) {
        val dataSize = pcm16.size * 2  // 2 bytes per sample
        val fileSize = 44 + dataSize   // WAV header is 44 bytes
        FileOutputStream(file).use { fos ->
            val buf = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            // RIFF header
            buf.put("RIFF".toByteArray())
            buf.putInt(fileSize - 8)        // chunk size
            buf.put("WAVE".toByteArray())
            // fmt sub-chunk
            buf.put("fmt ".toByteArray())
            buf.putInt(16)                  // sub-chunk size (PCM)
            buf.putShort(1)                 // audio format: PCM
            buf.putShort(1)                 // num channels: mono
            buf.putInt(SAMPLE_RATE)         // sample rate
            buf.putInt(SAMPLE_RATE * 2)     // byte rate (sampleRate * channels * bitsPerSample/8)
            buf.putShort(2)                 // block align (channels * bitsPerSample/8)
            buf.putShort(16)                // bits per sample
            // data sub-chunk
            buf.put("data".toByteArray())
            buf.putInt(dataSize)
            fos.write(buf.array())

            // Write PCM data
            val dataBuf = ByteBuffer.allocate(dataSize).order(ByteOrder.LITTLE_ENDIAN)
            for (sample in pcm16) {
                dataBuf.putShort(sample)
            }
            fos.write(dataBuf.array())
        }
    }

    // ── Audio effects ──────────────────────────────────────────────────

    enum class AudioEffect { NORMAL, WHISPER, REVERB }

    /** Which effect to apply. Set to null for random selection. */
    var activeEffect: AudioEffect? = null

    private fun applyEffect(audio: FloatArray): FloatArray {
        val effect = activeEffect ?: AudioEffect.entries[Random.nextInt(AudioEffect.entries.size)]
        Log.d(TAG, "Applying effect: $effect")
        var result = when (effect) {
            AudioEffect.NORMAL -> audio
            AudioEffect.WHISPER -> applyWhisper(audio)
            AudioEffect.REVERB -> applyReverb(audio)
        }

        // Layer gyro-controlled delay on top of existing effect
        // (background noise is handled by continuous AudioTrack in GyroVoiceController)
        val gc = gyroController
        if (gc != null && gc.hasSensors) {
            val delayMs = gc.delayMs
            Log.d(TAG, "Gyro delay: ${"%.0f".format(delayMs)}ms")
            if (delayMs > 1f) {
                result = applyDelay(result, delayMs)
            }
        }

        return result
    }

    /**
     * Whisper effect: reduce volume + add soft breathiness noise.
     */
    private fun applyWhisper(audio: FloatArray): FloatArray {
        val result = FloatArray(audio.size)
        val voiceGain = 0.6f
        val noiseGain = 0.04f
        for (i in audio.indices) {
            val noise = (Random.nextFloat() * 2f - 1f) * noiseGain
            result[i] = (audio[i] * voiceGain + noise).coerceIn(-1f, 1f)
        }
        return result
    }

    /**
     * Simple reverb: mix delayed copies of the signal back in.
     */
    private fun applyReverb(audio: FloatArray): FloatArray {
        val result = audio.copyOf()
        // Three delay taps at different times and decay levels
        val taps = arrayOf(
            Pair(SAMPLE_RATE / 12, 0.25f),  // ~83ms, 25% mix
            Pair(SAMPLE_RATE / 6, 0.15f),   // ~167ms, 15% mix
            Pair(SAMPLE_RATE / 3, 0.08f)    // ~333ms, 8% mix
        )
        for ((delay, gain) in taps) {
            for (i in delay until result.size) {
                result[i] = (result[i] + audio[i - delay] * gain).coerceIn(-1f, 1f)
            }
        }
        return result
    }

    /**
     * Feedback delay — the echo feeds back into itself, creating repeating
     * decaying echoes. Much more prominent than a single tap.
     */
    private fun applyDelay(audio: FloatArray, delayMs: Float): FloatArray {
        val delaySamples = (delayMs / 1000f * SAMPLE_RATE).toInt().coerceIn(1, audio.size - 1)
        val result = audio.copyOf()
        val feedback = 0.55f // each repeat is 55% of previous — several audible echoes
        for (i in delaySamples until result.size) {
            // feed result back (not original), so echoes compound
            result[i] = (result[i] + result[i - delaySamples] * feedback).coerceIn(-1f, 1f)
        }
        return result
    }

    private fun findFile(name: String): File? {
        val candidates = listOf(
            File(context.filesDir, name),
            File(context.getExternalFilesDir(null), name),
            File("/data/local/tmp", name),
            File("/sdcard/Download", name),
        )
        return candidates.firstOrNull { it.exists() && it.canRead() }
    }
}
