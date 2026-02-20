package com.example.runningcompanion

import android.content.Context
import android.util.Log

/**
 * Text-to-IPA phonemizer for Kokoro TTS.
 * Tier 1: CMU dictionary lookup (~125K words).
 * Tier 2: Simple letter-by-letter spelling fallback for OOV words.
 */
class Phonemizer(context: Context) {
    companion object {
        private const val TAG = "Phonemizer"

        // Contraction suffixes: key → IPA suffix (null = auto-detect for possessive 's)
        private val CONTRACTION_SUFFIXES = listOf(
            "'S" to null,    // possessive or "is"/"has" — suffix depends on final phoneme
            "'LL" to "əl",   // will
            "'RE" to "ɚ",    // are
            "'VE" to "əv",   // have
            "'D" to "d",     // would/had
            "'M" to "əm",    // am
            "'T" to "t",     // not (won't, can't, etc.)
        )

        // Basic English letter-to-IPA map for OOV fallback (spelling pronunciation)
        private val LETTER_IPA = mapOf(
            'a' to "eɪ", 'b' to "biː", 'c' to "siː", 'd' to "diː",
            'e' to "iː", 'f' to "ɛf", 'g' to "dʒiː", 'h' to "eɪtʃ",
            'i' to "aɪ", 'j' to "dʒeɪ", 'k' to "keɪ", 'l' to "ɛl",
            'm' to "ɛm", 'n' to "ɛn", 'o' to "oʊ", 'p' to "piː",
            'q' to "kjuː", 'r' to "ɑːɹ", 's' to "ɛs", 't' to "tiː",
            'u' to "juː", 'v' to "viː", 'w' to "dʌbəljuː", 'x' to "ɛks",
            'y' to "waɪ", 'z' to "ziː"
        )
    }

    private val dictionary = HashMap<String, String>(130_000)

    init {
        loadDictionary(context)
    }

    private fun loadDictionary(context: Context) {
        try {
            val resId = context.resources.getIdentifier("cmudict_ipa", "raw", context.packageName)
            if (resId == 0) {
                Log.e(TAG, "cmudict_ipa.txt not found in res/raw")
                return
            }
            context.resources.openRawResource(resId).bufferedReader().useLines { lines ->
                lines.filter { !it.startsWith(";;;") }.forEach { line ->
                    val parts = line.split("\t", limit = 2)
                    if (parts.size == 2) {
                        dictionary[parts[0]] = parts[1]
                    }
                }
            }
            Log.d(TAG, "CMU dictionary loaded: ${dictionary.size} entries")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load CMU dictionary", e)
        }
    }

    /**
     * Convert text to IPA phoneme string suitable for Kokoro tokenization.
     */
    fun phonemize(text: String): String {
        val normalized = normalizeText(text)
        // Split into words (keeping apostrophe contractions together) and non-words.
        // e.g. "collaboration's great!" → ["collaboration's", " ", "great", "!"]
        val segments = Regex("[a-zA-Z]+(?:'[a-zA-Z]+)*|[^a-zA-Z]+")
            .findAll(normalized).map { it.value }.filter { it.isNotBlank() }.toList()

        val result = StringBuilder()
        for ((index, segment) in segments.withIndex()) {
            if (segment.matches(Regex("[^a-zA-Z']+"))) {
                // Punctuation/symbols — pass through directly
                result.append(segment)
            } else {
                if (index > 0 && result.isNotEmpty() && result.last() != ' ') {
                    result.append(" ")
                }
                val ipa = convertWord(segment)
                result.append(adjustStressMarkers(ipa))
            }
        }

        return postProcess(result.toString())
    }

    private fun convertWord(word: String): String {
        val key = word.replace(Regex("[^a-zA-Z']"), "").uppercase()
        val entry = dictionary[key]
        if (entry != null) {
            // Take first pronunciation variant (before comma)
            return entry.split(",").first().trim().replace("ˌ", "")
        }

        // Handle contractions/possessives not in dict by looking up base word
        for ((suffix, ipaSuffix) in CONTRACTION_SUFFIXES) {
            if (key.endsWith(suffix)) {
                val base = key.removeSuffix(suffix)
                val baseEntry = dictionary[base]
                if (baseEntry != null) {
                    val baseIpa = baseEntry.split(",").first().trim().replace("ˌ", "")
                    val resolvedSuffix = if (ipaSuffix == null) possessiveSuffix(baseIpa) else ipaSuffix
                    return baseIpa + resolvedSuffix
                }
            }
        }

        // Fallback: spell out letter by letter (for acronyms, unknown words)
        Log.w(TAG, "OOV word, spelling out: $word")
        return word.lowercase().mapNotNull { LETTER_IPA[it] }.joinToString(" ")
    }

    /**
     * Determine the correct possessive/plural 's pronunciation based on the
     * final phoneme of the base word.
     */
    private fun possessiveSuffix(ipa: String): String {
        // Skip trailing length marks to find the last real phoneme
        val last = ipa.lastOrNull { it != 'ː' && it != 'ˑ' } ?: return "z"
        val sibilants = setOf('s', 'z', 'ʃ', 'ʒ', 'ʧ', 'ʤ')
        val voiceless = setOf('p', 't', 'k', 'f', 'θ')
        return when (last) {
            in sibilants -> "ɪz"
            in voiceless -> "s"
            else -> "z"
        }
    }

    /**
     * Move stress markers (ˈ ˌ) to immediately before the nearest following vowel,
     * matching Kokoro's expected phoneme format.
     */
    private fun adjustStressMarkers(input: String): String {
        val vowels = setOf(
            'a', 'e', 'i', 'o', 'u',
            'ɑ', 'ɐ', 'ɒ', 'æ', 'ɔ', 'ə', 'ɘ', 'ɚ', 'ɛ', 'ɜ', 'ɝ', 'ɞ',
            'ɪ', 'ɨ', 'ø', 'ɵ', 'œ', 'ɶ', 'ʉ', 'ʊ', 'ʌ',
            'A', 'E', 'I', 'O', 'U', 'ː', 'ˑ'
        )

        val buf = StringBuilder(input)
        var i = 0
        while (i < buf.length) {
            if (buf[i] == 'ˈ' || buf[i] == 'ˌ') {
                val stressChar = buf[i]
                val stressIdx = i
                for (j in stressIdx + 1 until buf.length) {
                    if (buf[j] in vowels) {
                        buf.deleteCharAt(stressIdx)
                        buf.insert(j - 1, stressChar)
                        i = j
                        break
                    }
                }
            }
            i++
        }
        return buf.toString()
    }

    private fun normalizeText(text: String): String {
        var t = text.trim()
            .replace('\u2018', '\'').replace('\u2019', '\'') // ' '
            .replace('\u201c', '"').replace('\u201d', '"')   // " "
            .replace('\u00ab', '"').replace('\u00bb', '"')   // « »
            // CJK punctuation to ASCII
            .replace("、", ", ").replace("。", ". ")
            .replace("！", "! ").replace("，", ", ")
            .replace("：", ": ").replace("；", "; ")
            .replace("？", "? ")
        // Common abbreviations
        t = t.replace(Regex("\\bDr\\.(?= [A-Z])"), "Doctor")
            .replace(Regex("\\bMr\\.(?= [A-Z])"), "Mister")
            .replace(Regex("\\bMs\\.(?= [A-Z])"), "Miss")
            .replace(Regex("\\bMrs\\.(?= [A-Z])"), "Missus")
            .replace(Regex("\\betc\\.(?! [A-Z])"), "etcetera")
        // Numbers: remove commas in numbers, convert ranges
        t = t.replace(Regex("(?<=\\d),(?=\\d)"), "")
            .replace(Regex("(?<=\\d)-(?=\\d)"), " to ")
        return t
    }

    private fun postProcess(phonemes: String): String {
        return phonemes
            .replace("r", "ɹ")
            .replace("x", "k")
            .replace("ʲ", "j")
            .replace("ɬ", "l")
            .replace("g", "ɡ")  // ASCII g → IPA ɡ (U+0261) — Kokoro vocab uses IPA form
            .replace("ɝ", "ɚ")  // rhotacized ɜ → ɚ (U+025A) — Kokoro uses ɚ not ɝ
            .trim()
    }
}
