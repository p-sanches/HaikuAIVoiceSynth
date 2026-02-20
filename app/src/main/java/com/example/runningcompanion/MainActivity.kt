package com.example.runningcompanion

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.example.runningcompanion.ui.theme.RunningCompanionTheme
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    companion object {
        private const val TAG = "MainActivity"
    }

    private var speechRecognizer: SpeechRecognizer? = null
    private var kokoroTts: KokoroTtsEngine? = null
    private var llmHelper: LlmHelper? = null
    private var gyroController: GyroVoiceController? = null

    private var isTtsReady by mutableStateOf(false)
    private var isModelLoaded by mutableStateOf(false)
    private var isModelLoading by mutableStateOf(false)
    private var isConversationActive by mutableStateOf(false)
    private var isListening by mutableStateOf(false)
    private var isThinking by mutableStateOf(false)
    private var isSpeaking by mutableStateOf(false)
    private var conversationLog by mutableStateOf("")
    private var gyroSnapshot by mutableStateOf<GyroVoiceController.Snapshot?>(null)
    @Volatile
    private var finalUtteranceId: String? = null

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            Log.d(TAG, "RECORD_AUDIO permission granted")
        } else {
            Log.e(TAG, "RECORD_AUDIO permission denied")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        if (ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }

        initSpeechRecognizer()
        loadModel()

        setContent {
            RunningCompanionTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    RecordingScreen(
                        isConversationActive = isConversationActive,
                        isModelLoaded = isModelLoaded,
                        isModelLoading = isModelLoading,
                        isListening = isListening,
                        isThinking = isThinking,
                        isSpeaking = isSpeaking,
                        conversationLog = conversationLog,
                        gyroSnapshot = gyroSnapshot,
                        onStartConversation = { startConversation() },
                        onStopConversation = { stopConversation() }
                    )
                }
            }
        }
    }

    private fun initSpeechRecognizer() {
        speechRecognizer = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            SpeechRecognizer.isOnDeviceRecognitionAvailable(this)
        ) {
            Log.d(TAG, "Using on-device speech recognizer")
            SpeechRecognizer.createOnDeviceSpeechRecognizer(this)
        } else if (SpeechRecognizer.isRecognitionAvailable(this)) {
            Log.d(TAG, "Using standard speech recognizer with offline preference")
            SpeechRecognizer.createSpeechRecognizer(this)
        } else {
            Log.e(TAG, "No speech recognition available on this device")
            null
        }
    }

    private fun initKokoroTts() {
        kokoroTts = KokoroTtsEngine(this)
        kokoroTts!!.activeEffect = KokoroTtsEngine.AudioEffect.NORMAL
        gyroController = GyroVoiceController(this)
        kokoroTts!!.gyroController = gyroController
        kokoroTts!!.onUtteranceDone = { utteranceId ->
            // Already on main thread (dispatched by KokoroTtsEngine)
            if (utteranceId == finalUtteranceId) {
                isSpeaking = false
                finalUtteranceId = null
                if (isConversationActive) {
                    startListening()
                }
            }
        }
        kokoroTts!!.onUtteranceError = { utteranceId ->
            if (utteranceId == finalUtteranceId) {
                isSpeaking = false
                finalUtteranceId = null
                if (isConversationActive) {
                    startListening()
                }
            }
        }
    }

    private fun loadModel() {
        isModelLoading = true
        llmHelper = LlmHelper(this)
        initKokoroTts()
        lifecycleScope.launch {
            // Initialize LLM and Kokoro TTS in parallel
            val llmJob = launch { llmHelper!!.initialize().also { success ->
                if (!success) {
                    runOnUiThread {
                        conversationLog += "[System] LLM model not found. Push gemma-2b-it-cpu-int4.bin to device.\n\n"
                    }
                }
            }}
            val ttsJob = launch { kokoroTts!!.initialize().also { success ->
                if (success) {
                    isTtsReady = true
                } else {
                    runOnUiThread {
                        conversationLog += "[System] Kokoro TTS not found. Push kokoro_v1_0_quantized.onnx and af_nicole.bin to device.\n\n"
                    }
                }
            }}
            llmJob.join()
            ttsJob.join()
            isModelLoaded = llmHelper!!.isReady && kokoroTts!!.isReady
            isModelLoading = false
        }
    }

    private fun speakChunk(text: String, utteranceId: String, flush: Boolean = false, isFinal: Boolean = false) {
        if (isTtsReady && text.isNotBlank()) {
            kokoroTts?.speak(text.trim(), utteranceId, flush, isFinal)
            Log.d(TAG, "Queued TTS [$utteranceId${if (isFinal) " FINAL" else ""}]: ${text.trim()}")
        }
    }

    private fun createRecognizerIntent(): Intent {
        return Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "en-US")
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            // Reduce silence detection delays (defaults are ~1.5-2s)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 600L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 400L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS, 500L)
        }
    }

    private fun startConversation() {
        if (ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
            return
        }
        if (!isModelLoaded) {
            Log.e(TAG, "Model not loaded")
            return
        }
        isConversationActive = true
        gyroController?.start()
        // Poll gyro snapshot at ~10fps for UI
        lifecycleScope.launch {
            while (isConversationActive) {
                gyroSnapshot = gyroController?.snapshot()
                delay(100)
            }
            gyroSnapshot = null
        }
        startListening()
    }

    private fun stopConversation() {
        isConversationActive = false
        isListening = false
        isThinking = false
        isSpeaking = false
        speechRecognizer?.stopListening()
        kokoroTts?.stop()
        gyroController?.stop()
    }

    private fun startListening() {
        if (!isConversationActive || speechRecognizer == null) return

        val intent = createRecognizerIntent()

        speechRecognizer?.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {
                isListening = true
                Log.d(TAG, "Ready for speech")
            }

            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}

            override fun onEndOfSpeech() {
                isListening = false
            }

            override fun onError(error: Int) {
                isListening = false
                val msg = when (error) {
                    SpeechRecognizer.ERROR_NO_MATCH -> "No speech detected"
                    SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "Speech timeout"
                    SpeechRecognizer.ERROR_AUDIO -> "Audio recording error"
                    SpeechRecognizer.ERROR_CLIENT -> "Client error"
                    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Missing permission"
                    SpeechRecognizer.ERROR_NETWORK -> "Network error"
                    SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "Network timeout"
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Recognizer busy"
                    SpeechRecognizer.ERROR_SERVER -> "Server error"
                    else -> "Unknown error ($error)"
                }
                Log.e(TAG, "Speech error: $msg")

                // Restart on transient errors (silence timeout, no match)
                if (isConversationActive && error != SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) {
                    startListening()
                }
            }

            override fun onResults(results: Bundle?) {
                isListening = false
                val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                if (!matches.isNullOrEmpty()) {
                    val userText = matches[0]
                    conversationLog += "You: $userText\n"
                    processWithLlm(userText)
                } else if (isConversationActive) {
                    // No speech content, keep listening
                    startListening()
                }
            }

            override fun onPartialResults(partialResults: Bundle?) {
                val matches = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                if (!matches.isNullOrEmpty()) {
                    Log.d(TAG, "Partial: ${matches[0]}")
                }
            }

            override fun onEvent(eventType: Int, params: Bundle?) {}
        })

        speechRecognizer?.startListening(intent)
    }

    private fun processWithLlm(userText: String) {
        isThinking = true

        var buffer = ""
        var fullResponse = ""
        var chunkIndex = 0

        llmHelper?.generateResponseStreaming(userText) { partialResult, done ->
            runOnUiThread {
                buffer += partialResult
                fullResponse += partialResult

                // Find last sentence boundary in buffer
                val sentenceEndRegex = Regex("[.!?\\n]")
                val lastMatch = sentenceEndRegex.findAll(buffer).lastOrNull()

                var sentFinalChunk = false
                if (lastMatch != null || done) {
                    val splitPos = if (done) buffer.length else lastMatch!!.range.last + 1
                    val textToSpeak = buffer.substring(0, splitPos)
                    buffer = buffer.substring(splitPos)

                    if (textToSpeak.isNotBlank()) {
                        if (chunkIndex == 0) {
                            isThinking = false
                            isSpeaking = true
                        }
                        val id = "stream_$chunkIndex"
                        speakChunk(textToSpeak, id, flush = chunkIndex == 0, isFinal = done)
                        if (done) sentFinalChunk = true
                        chunkIndex++
                    }
                }

                if (done) {
                    // Mark the last queued utterance so the listener knows when to restart listening
                    finalUtteranceId = if (chunkIndex > 0) "stream_${chunkIndex - 1}" else null
                    conversationLog += "Assistant: ${fullResponse.trim()}\n\n"

                    // If the final LLM callback had no remaining text to speak,
                    // the last chunk was already sent without isFinal — send a
                    // drain-only marker so the AudioTrack gets properly drained.
                    if (!sentFinalChunk && chunkIndex > 0) {
                        kokoroTts?.speak("", finalUtteranceId!!, isFinal = true)
                    }

                    // Edge case: LLM produced no speakable text
                    if (chunkIndex == 0) {
                        isThinking = false
                        isSpeaking = false
                        if (isConversationActive) startListening()
                    }
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (isConversationActive) {
            stopConversation()
        }
        gyroController?.stop()
        speechRecognizer?.destroy()
        kokoroTts?.shutdown()
        llmHelper?.close()
    }
}

@Composable
fun RecordingScreen(
    isConversationActive: Boolean,
    isModelLoaded: Boolean,
    isModelLoading: Boolean,
    isListening: Boolean,
    isThinking: Boolean,
    isSpeaking: Boolean,
    conversationLog: String,
    gyroSnapshot: GyroVoiceController.Snapshot?,
    onStartConversation: () -> Unit,
    onStopConversation: () -> Unit
) {
    val statusText = when {
        isModelLoading -> "Loading models..."
        !isModelLoaded -> "Model not loaded"
        !isConversationActive -> "Ready"
        isListening -> "Listening..."
        isThinking -> "Thinking..."
        isSpeaking -> "Speaking..."
        else -> "..."
    }

    val scrollState = rememberScrollState()
    LaunchedEffect(conversationLog) {
        scrollState.animateScrollTo(scrollState.maxValue)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text(
            text = statusText,
            style = MaterialTheme.typography.headlineMedium,
            modifier = Modifier.padding(top = 32.dp)
        )

        if (isModelLoading) {
            CircularProgressIndicator()
        }

        Card(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .padding(vertical = 16.dp)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(16.dp)
            ) {
                Text(
                    text = "Conversation:",
                    style = MaterialTheme.typography.titleMedium,
                    modifier = Modifier.padding(bottom = 8.dp)
                )
                Text(
                    text = conversationLog.ifEmpty { "Start a conversation with your running companion..." },
                    style = MaterialTheme.typography.bodyLarge,
                    modifier = Modifier
                        .fillMaxSize()
                        .verticalScroll(scrollState)
                )
            }
        }

        // Voice Morph gyroscope status card
        if (gyroSnapshot != null && gyroSnapshot.hasSensors && isConversationActive) {
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.secondaryContainer
                )
            ) {
                Column(modifier = Modifier.padding(12.dp)) {
                    Text(
                        text = "Voice Morph",
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onSecondaryContainer
                    )
                    Spacer(modifier = Modifier.height(4.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = "Pitch: ${"%.2f".format(gyroSnapshot.pitch)}x",
                            style = MaterialTheme.typography.bodySmall
                        )
                        Text(
                            text = "Speed: ${"%.2f".format(gyroSnapshot.speed)}x",
                            style = MaterialTheme.typography.bodySmall
                        )
                        Text(
                            text = "Delay: ${"%.0f".format(gyroSnapshot.delayMs)}ms",
                            style = MaterialTheme.typography.bodySmall
                        )
                        Text(
                            text = "Noise: ${"%.0f".format(gyroSnapshot.noiseLevel * 100)}%",
                            style = MaterialTheme.typography.bodySmall
                        )
                    }
                }
            }
        }

        if (!isConversationActive) {
            Button(
                onClick = onStartConversation,
                enabled = isModelLoaded,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(80.dp)
            ) {
                Text(
                    if (isModelLoaded) "Start Conversation" else "Waiting for model...",
                    style = MaterialTheme.typography.headlineSmall
                )
            }
        } else {
            Button(
                onClick = onStopConversation,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(80.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.error
                )
            ) {
                Text("Stop", style = MaterialTheme.typography.headlineSmall)
            }
        }
    }
}
