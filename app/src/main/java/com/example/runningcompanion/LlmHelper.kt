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

        val prompt = "<start_of_turn>user\nWrite a haiku about rain<end_of_turn>\n<start_of_turn>model\nGentle morning rain\nPetals open to the light\nSpring has come again<end_of_turn>\n<start_of_turn>user\nWrite a haiku about $userMessage<end_of_turn>\n<start_of_turn>model\n"
        partialResultCallback = onPartialResult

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
