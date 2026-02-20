package com.example.runningcompanion

import android.util.Log

/**
 * Character-level tokenizer for Kokoro-82M.
 * Maps individual IPA characters to token IDs using the vocab from Kokoro config.json.
 */
object KokoroTokenizer {
    private const val TAG = "KokoroTokenizer"
    private const val PAD_TOKEN = 0L
    private const val MAX_CONTENT_TOKENS = 510

    // Full vocab from hexgrad/Kokoro-82M config.json (178 tokens)
    private val VOCAB: Map<Char, Long> = mapOf(
        ';' to 1, ':' to 2, ',' to 3, '.' to 4, '!' to 5, '?' to 6,
        '\u2014' to 9,   // —  em dash
        '\u2026' to 10,  // …  ellipsis
        '"' to 11, '(' to 12, ')' to 13,
        '\u201c' to 14,  // "  left double quotation
        '\u201d' to 15,  // "  right double quotation
        ' ' to 16,
        '\u0303' to 17,  // ̃  combining tilde
        '\u02a3' to 18,  // ʣ
        '\u02a5' to 19,  // ʥ
        '\u02a6' to 20,  // ʦ
        '\u02a8' to 21,  // ʨ
        '\u1d5d' to 22,  // ᵝ
        '\uab67' to 23,  // ꭧ
        'A' to 24, 'I' to 25, 'O' to 31, 'Q' to 33, 'S' to 35, 'T' to 36,
        'W' to 39, 'Y' to 41,
        '\u1d4a' to 42,  // ᵊ
        'a' to 43, 'b' to 44, 'c' to 45, 'd' to 46, 'e' to 47, 'f' to 48,
        'h' to 50, 'i' to 51, 'j' to 52, 'k' to 53, 'l' to 54, 'm' to 55,
        'n' to 56, 'o' to 57, 'p' to 58, 'q' to 59, 'r' to 60, 's' to 61,
        't' to 62, 'u' to 63, 'v' to 64, 'w' to 65, 'x' to 66, 'y' to 67,
        'z' to 68,
        '\u0251' to 69,  // ɑ
        '\u0250' to 70,  // ɐ
        '\u0252' to 71,  // ɒ
        '\u00e6' to 72,  // æ
        '\u03b2' to 75,  // β
        '\u0254' to 76,  // ɔ
        '\u0255' to 77,  // ɕ
        '\u00e7' to 78,  // ç
        '\u0256' to 80,  // ɖ
        '\u00f0' to 81,  // ð
        '\u02a4' to 82,  // ʤ
        '\u0259' to 83,  // ə
        '\u025a' to 85,  // ɚ
        '\u025b' to 86,  // ɛ
        '\u025c' to 87,  // ɜ
        '\u025f' to 90,  // ɟ
        '\u0261' to 92,  // ɡ
        '\u0265' to 99,  // ɥ
        '\u0268' to 101, // ɨ
        '\u026a' to 102, // ɪ
        '\u029d' to 103, // ʝ
        '\u026f' to 110, // ɯ
        '\u0270' to 111, // ɰ
        '\u014b' to 112, // ŋ
        '\u0273' to 113, // ɳ
        '\u0272' to 114, // ɲ
        '\u0274' to 115, // ɴ
        '\u00f8' to 116, // ø
        '\u0278' to 118, // ɸ
        '\u03b8' to 119, // θ
        '\u0153' to 120, // œ
        '\u0279' to 123, // ɹ
        '\u027e' to 125, // ɾ
        '\u027b' to 126, // ɻ
        '\u0281' to 128, // ʁ
        '\u027d' to 129, // ɽ
        '\u0282' to 130, // ʂ
        '\u0283' to 131, // ʃ
        '\u0288' to 132, // ʈ
        '\u02a7' to 133, // ʧ
        '\u028a' to 135, // ʊ
        '\u028b' to 136, // ʋ
        '\u028c' to 138, // ʌ
        '\u0263' to 139, // ɣ
        '\u0264' to 140, // ɤ
        '\u03c7' to 142, // χ
        '\u028e' to 143, // ʎ
        '\u0292' to 147, // ʒ
        '\u0294' to 148, // ʔ
        '\u02c8' to 156, // ˈ  primary stress
        '\u02cc' to 157, // ˌ  secondary stress
        '\u02d0' to 158, // ː  length mark
        '\u02b0' to 162, // ʰ  aspiration
        '\u02b2' to 164, // ʲ  palatalization
        '\u2193' to 169, // ↓
        '\u2192' to 171, // →
        '\u2197' to 172, // ↗
        '\u2198' to 173, // ↘
        '\u1d7b' to 177  // ᵻ
    )

    /**
     * Tokenize an IPA phoneme string into padded int64 token IDs.
     * Unknown characters are skipped with a warning.
     * Returns [0, ...tokens, 0] with max length 512.
     */
    fun tokenize(phonemes: String): LongArray {
        val tokens = mutableListOf<Long>()
        for (ch in phonemes) {
            val id = VOCAB[ch]
            if (id != null) {
                tokens.add(id)
            } else {
                Log.w(TAG, "Unknown phoneme character: '$ch' (U+${"%04X".format(ch.code)}), skipping")
            }
        }

        if (tokens.size > MAX_CONTENT_TOKENS) {
            Log.w(TAG, "Token count ${tokens.size} exceeds max $MAX_CONTENT_TOKENS, truncating")
            return LongArray(MAX_CONTENT_TOKENS + 2) { i ->
                when (i) {
                    0 -> PAD_TOKEN
                    MAX_CONTENT_TOKENS + 1 -> PAD_TOKEN
                    else -> tokens[i - 1]
                }
            }
        }

        // Pad: [0, ...tokens, 0]
        val padded = LongArray(tokens.size + 2)
        padded[0] = PAD_TOKEN
        for (i in tokens.indices) {
            padded[i + 1] = tokens[i]
        }
        padded[padded.size - 1] = PAD_TOKEN
        return padded
    }

    /** Number of content tokens (without padding) for a given padded array. */
    fun contentLength(paddedTokens: LongArray): Int = paddedTokens.size - 2
}
