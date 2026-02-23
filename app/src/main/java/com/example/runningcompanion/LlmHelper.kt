package com.example.runningcompanion

import android.content.Context
import android.util.Log
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

class LlmHelper(private val context: Context) {
    companion object {
        private const val TAG = "LlmHelper"
        private const val MODEL_NAME = "gemma-2b-it-cpu-int4.bin"
        private const val MAX_TOKENS = 512
    }

    private var llmInference: LlmInference? = null
    @Volatile
    private var partialResultCallback: ((String, Boolean) -> Unit)? = null
    var isReady = false
        private set

    // Rolling conversation history (last N exchanges for continuity)
    private val history = mutableListOf<Pair<String, String>>() // (userMessage, haikuResponse)
    private val maxHistory = 3

    suspend fun initialize(): Boolean = withContext(Dispatchers.IO) {
        val modelFile = findModelFile()
        if (modelFile == null) {
            Log.e(TAG, "Model file not found. Push it to the device with:\n" +
                    "  adb push $MODEL_NAME /data/local/tmp/$MODEL_NAME\n" +
                    "  OR\n" +
                    "  adb push $MODEL_NAME /sdcard/Android/data/${context.packageName}/files/$MODEL_NAME")
            return@withContext false
        }

        Log.d(TAG, "Loading model from: ${modelFile.absolutePath}")
        try {
            val options = LlmInference.LlmInferenceOptions.builder()
                .setModelPath(modelFile.absolutePath)
                .setMaxTokens(MAX_TOKENS)
                .setResultListener { partialResult, done ->
                    partialResultCallback?.invoke(partialResult, done)
                }
                .build()

            llmInference = LlmInference.createFromOptions(context, options)
            isReady = true
            Log.d(TAG, "LLM initialized successfully")
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize LLM", e)
            false
        }
    }

    fun generateResponseStreaming(
        userMessage: String,
        onPartialResult: (partialResult: String, done: Boolean) -> Unit
    ) {
        if (!isReady || llmInference == null) {
            onPartialResult("LLM not ready", true)
            return
        }

        // Build prompt with rolling history for continuity
        val prompt = buildString {
            // Replay recent exchanges as prior turns
            for ((prevUser, prevHaiku) in history) {
                append("<start_of_turn>user\n$prevUser<end_of_turn>\n")
                append("<start_of_turn>model\n$prevHaiku<end_of_turn>\n")
            }
            // Current turn
            append("<start_of_turn>user\nRespond with a haiku about: $userMessage\n")
            append("The haiku must use words and imagery from what I said. Be vivid and specific, not generic. ")
            append("Output ONLY the three lines of the haiku, no introduction or commentary.<end_of_turn>\n")
            append("<start_of_turn>model\n")
        }

        // Filter out preamble like "Sure, here's a haiku about..."
        // Accumulate tokens until we see a newline, then check if it's a preamble line
        var buffer = ""
        var fullResponse = ""
        var preambleStripped = false
        partialResultCallback = { partial, done ->
            buffer += partial
            fullResponse += partial
            if (!preambleStripped && !done) {
                // Wait until we have enough to check for preamble
                val newlineIdx = buffer.indexOf('\n')
                if (newlineIdx >= 0) {
                    val firstLine = buffer.substring(0, newlineIdx).trim().lowercase()
                    val isPreamble = firstLine.startsWith("sure") ||
                            firstLine.startsWith("here") ||
                            firstLine.startsWith("of course") ||
                            firstLine.contains("haiku about") ||
                            firstLine.contains("haiku for")
                    preambleStripped = true
                    if (isPreamble) {
                        // Drop the preamble line, forward the rest
                        val rest = buffer.substring(newlineIdx + 1)
                        buffer = ""
                        if (rest.isNotEmpty()) onPartialResult(rest, false)
                    } else {
                        // Not a preamble, forward everything
                        val fwd = buffer
                        buffer = ""
                        onPartialResult(fwd, false)
                    }
                }
            } else {
                // Already past preamble check, forward directly
                val fwd = buffer
                buffer = ""
                onPartialResult(fwd, done)
            }
            // Flush remaining buffer on done
            if (done && buffer.isNotEmpty()) {
                if (!preambleStripped) {
                    // Never saw a newline — just forward it all
                    onPartialResult(buffer, true)
                    buffer = ""
                }
            }
            // Store in history when done
            if (done) {
                val haiku = fullResponse.trim()
                if (haiku.isNotEmpty()) {
                    history.add(Pair(userMessage, haiku))
                    if (history.size > maxHistory) history.removeAt(0)
                }
            }
        }

        try {
            llmInference!!.generateResponseAsync(prompt)
        } catch (e: Exception) {
            Log.e(TAG, "LLM streaming inference failed", e)
            partialResultCallback = null
            onPartialResult("Sorry, I couldn't process that.", true)
        }
    }

    fun close() {
        llmInference?.close()
        llmInference = null
        isReady = false
    }

    private fun findModelFile(): File? {
        // Search in several common locations
        val candidates = listOf(
            File(context.filesDir, MODEL_NAME),
            File(context.getExternalFilesDir(null), MODEL_NAME),
            File("/data/local/tmp", MODEL_NAME),
            File("/sdcard/Download", MODEL_NAME),
        )
        return candidates.firstOrNull { it.exists() && it.canRead() }
    }
}
