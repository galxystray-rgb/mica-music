package com.mica.music.audio.vocalsep

/**
 * Runtime settings for on-device vocal/accompaniment separation.
 *
 * Audio quality contract:
 * - [enabled] defaults to `false` so ordinary Hi-Fi / offload / bit-exact playback is untouched.
 * - When enabled on a song with a cached vocal stem, live playback mixes:
 *   `out = vocalGain * vocal + accompanimentGain * (orig - vocal)`
 *   on Shared PCM paths only (USB Exclusive paths always bypass this processor).
 */
data class VocalSeparationSettings(
    val enabled: Boolean = false,
    val vocalGainPercent: Int = DEFAULT_VOCAL_GAIN_PERCENT,
    val accompanimentGainPercent: Int = DEFAULT_ACCOMPANIMENT_GAIN_PERCENT,
    val selectedModelId: String = MdxNetModelPresets.DEFAULT_MODEL_ID,
) {
    fun sanitized(): VocalSeparationSettings = copy(
        vocalGainPercent = vocalGainPercent.coerceIn(MIN_GAIN_PERCENT, MAX_GAIN_PERCENT),
        accompanimentGainPercent = accompanimentGainPercent.coerceIn(MIN_GAIN_PERCENT, MAX_GAIN_PERCENT),
        selectedModelId = selectedModelId.trim().ifEmpty { MdxNetModelPresets.DEFAULT_MODEL_ID },
    )

    val vocalLinearGain: Float
        get() = vocalGainPercent.coerceIn(MIN_GAIN_PERCENT, MAX_GAIN_PERCENT) / 100f

    val accompanimentLinearGain: Float
        get() = accompanimentGainPercent.coerceIn(MIN_GAIN_PERCENT, MAX_GAIN_PERCENT) / 100f

    /** True when user enabled separation and requested non-identity stem gains. */
    fun isMixingRequired(): Boolean =
        enabled && (vocalGainPercent != NEUTRAL_GAIN_PERCENT || accompanimentGainPercent != NEUTRAL_GAIN_PERCENT)

    companion object {
        const val MIN_GAIN_PERCENT = 0
        const val MAX_GAIN_PERCENT = 150
        const val NEUTRAL_GAIN_PERCENT = 100
        const val DEFAULT_VOCAL_GAIN_PERCENT = 0
        const val DEFAULT_ACCOMPANIMENT_GAIN_PERCENT = 100
    }
}
