package com.mica.music.data.preferences

import android.content.Context
import com.mica.music.audio.vocalsep.MdxNetModelPresets
import com.mica.music.audio.vocalsep.VocalSeparationSettings

/**
 * Persistent preferences for on-device vocal/accompaniment separation.
 *
 * Audio quality rule: [VocalSeparationSettings.enabled] defaults to `false` and must never
 * alter ordinary playback until the user explicitly enables it on a Shared PCM session.
 */
object VocalSeparationPreferences {
    const val KEY_ENABLED = "vocal_sep_enabled"
    private const val KEY_VOCAL_GAIN = "vocal_sep_vocal_gain_percent"
    private const val KEY_ACCOMP_GAIN = "vocal_sep_accomp_gain_percent"
    private const val KEY_MODEL_ID = "vocal_sep_selected_model_id"
    private const val KEY_CACHE_MAX_MB = "vocal_sep_cache_max_mb"
    private const val KEY_BENCH_MODEL_ID = "vocal_sep_bench_model_id"
    private const val KEY_BENCH_PROVIDER = "vocal_sep_bench_provider"
    private const val KEY_BENCH_LOAD_MS = "vocal_sep_bench_load_ms"
    private const val KEY_BENCH_FIRST_CHUNK_MS = "vocal_sep_bench_first_chunk_ms"
    private const val KEY_BENCH_TOTAL_MS = "vocal_sep_bench_total_ms"
    private const val KEY_BENCH_AUDIO_MS = "vocal_sep_bench_audio_ms"
    private const val KEY_BENCH_RTF = "vocal_sep_bench_rtf"
    private const val KEY_BENCH_PEAK_RSS_MB = "vocal_sep_bench_peak_rss_mb"
    private const val KEY_BENCH_TIMESTAMP_MS = "vocal_sep_bench_timestamp_ms"

    const val DEFAULT_CACHE_MAX_MB = 256
    const val MIN_CACHE_MAX_MB = 64
    const val MAX_CACHE_MAX_MB = 1024

    data class BenchmarkRecord(
        val modelId: String,
        val provider: String,
        val modelLoadMs: Long,
        val firstChunkMs: Long,
        val totalSeparationMs: Long,
        val audioDurationMs: Long,
        val rtf: Float,
        val peakRssMb: Int,
        val recordedAtMs: Long,
    )

    fun settings(context: Context): VocalSeparationSettings {
        val prefs = MicaSettingsStore.prefs(context)
        return VocalSeparationSettings(
            enabled = prefs.getBoolean(KEY_ENABLED, false),
            vocalGainPercent = prefs.getInt(KEY_VOCAL_GAIN, VocalSeparationSettings.DEFAULT_VOCAL_GAIN_PERCENT),
            accompanimentGainPercent = prefs.getInt(
                KEY_ACCOMP_GAIN,
                VocalSeparationSettings.DEFAULT_ACCOMPANIMENT_GAIN_PERCENT,
            ),
            selectedModelId = prefs.getString(KEY_MODEL_ID, MdxNetModelPresets.DEFAULT_MODEL_ID)
                ?: MdxNetModelPresets.DEFAULT_MODEL_ID,
        ).sanitized()
    }

    fun save(context: Context, settings: VocalSeparationSettings) {
        val sanitized = settings.sanitized()
        MicaSettingsStore.prefs(context).edit()
            .putBoolean(KEY_ENABLED, sanitized.enabled)
            .putInt(KEY_VOCAL_GAIN, sanitized.vocalGainPercent)
            .putInt(KEY_ACCOMP_GAIN, sanitized.accompanimentGainPercent)
            .putString(KEY_MODEL_ID, sanitized.selectedModelId)
            .apply()
    }

    fun cacheMaxMb(context: Context): Int =
        MicaSettingsStore.prefs(context)
            .getInt(KEY_CACHE_MAX_MB, DEFAULT_CACHE_MAX_MB)
            .coerceIn(MIN_CACHE_MAX_MB, MAX_CACHE_MAX_MB)

    fun setCacheMaxMb(context: Context, maxMb: Int) {
        MicaSettingsStore.prefs(context).edit()
            .putInt(KEY_CACHE_MAX_MB, maxMb.coerceIn(MIN_CACHE_MAX_MB, MAX_CACHE_MAX_MB))
            .apply()
    }

    fun lastBenchmark(context: Context): BenchmarkRecord? {
        val prefs = MicaSettingsStore.prefs(context)
        val recordedAt = prefs.getLong(KEY_BENCH_TIMESTAMP_MS, 0L)
        if (recordedAt <= 0L) return null
        val modelId = prefs.getString(KEY_BENCH_MODEL_ID, "").orEmpty()
        if (modelId.isBlank()) return null
        return BenchmarkRecord(
            modelId = modelId,
            provider = prefs.getString(KEY_BENCH_PROVIDER, "CPU").orEmpty().ifBlank { "CPU" },
            modelLoadMs = prefs.getLong(KEY_BENCH_LOAD_MS, 0L),
            firstChunkMs = prefs.getLong(KEY_BENCH_FIRST_CHUNK_MS, 0L),
            totalSeparationMs = prefs.getLong(KEY_BENCH_TOTAL_MS, 0L),
            audioDurationMs = prefs.getLong(KEY_BENCH_AUDIO_MS, 0L),
            rtf = prefs.getFloat(KEY_BENCH_RTF, 0f),
            peakRssMb = prefs.getInt(KEY_BENCH_PEAK_RSS_MB, 0),
            recordedAtMs = recordedAt,
        )
    }

    fun saveBenchmark(context: Context, record: BenchmarkRecord) {
        MicaSettingsStore.prefs(context).edit()
            .putString(KEY_BENCH_MODEL_ID, record.modelId)
            .putString(KEY_BENCH_PROVIDER, record.provider)
            .putLong(KEY_BENCH_LOAD_MS, record.modelLoadMs)
            .putLong(KEY_BENCH_FIRST_CHUNK_MS, record.firstChunkMs)
            .putLong(KEY_BENCH_TOTAL_MS, record.totalSeparationMs)
            .putLong(KEY_BENCH_AUDIO_MS, record.audioDurationMs)
            .putFloat(KEY_BENCH_RTF, record.rtf)
            .putInt(KEY_BENCH_PEAK_RSS_MB, record.peakRssMb)
            .putLong(KEY_BENCH_TIMESTAMP_MS, record.recordedAtMs)
            .apply()
    }

    fun isDspEnabled(context: Context): Boolean = settings(context).isMixingRequired()
}
