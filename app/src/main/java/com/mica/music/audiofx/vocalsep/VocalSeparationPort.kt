package com.mica.music.audiofx.vocalsep

import com.mica.music.audio.vocalsep.MdxNetModelSpec
import com.mica.music.audio.vocalsep.VocalSeparationSettings
import com.mica.music.data.Song
import com.mica.music.data.preferences.VocalSeparationPreferences
import kotlinx.coroutines.flow.StateFlow

data class VocalModelEntry(
    val spec: MdxNetModelSpec,
    val installed: Boolean,
    val installedBytes: Long = 0L,
    val sha256Prefix: String = "",
)

data class VocalModelDownloadState(
    val modelId: String,
    val downloadedBytes: Long = 0L,
    val totalBytes: Long = 0L,
) {
    val progress: Float
        get() = if (totalBytes > 0L) (downloadedBytes.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else 0f
}

data class VocalSeparationJobState(
    val running: Boolean = false,
    val songId: String? = null,
    val songTitle: String = "",
    val completedChunks: Int = 0,
    val totalChunks: Int = 0,
    val liveRtf: Float = 0f,
) {
    val progress: Float
        get() = if (totalChunks > 0) (completedChunks.toFloat() / totalChunks.toFloat()).coerceIn(0f, 1f) else 0f
}

data class VocalSeparationUiState(
    val deviceSupported: Boolean = true,
    val settings: VocalSeparationSettings = VocalSeparationSettings(),
    val models: List<VocalModelEntry> = emptyList(),
    val activeDownload: VocalModelDownloadState? = null,
    val job: VocalSeparationJobState = VocalSeparationJobState(),
    val cachedSongIds: Set<String> = emptySet(),
    val cacheUsedBytes: Long = 0L,
    val cacheMaxMb: Int = VocalSeparationPreferences.DEFAULT_CACHE_MAX_MB,
    val activePlaybackSongId: String? = null,
    val activePlaybackStemReady: Boolean = false,
    val usbExclusiveBypassed: Boolean = false,
    val lastBenchmark: VocalSeparationPreferences.BenchmarkRecord? = null,
    val lastError: String? = null,
) {
    val selectedModelInstalled: Boolean
        get() = models.any { it.spec.id == settings.selectedModelId && it.installed }

    val selectedModel: VocalModelEntry?
        get() = models.firstOrNull { it.spec.id == settings.selectedModelId }
}

/**
 * UI-facing port for on-device vocal/accompaniment separation.
 * Keeps `ui/` decoupled from `media/` per `DataLayerDependencyStructureTest`.
 */
interface VocalSeparationPort {
    val state: StateFlow<VocalSeparationUiState>

    fun refreshState()

    fun updateSettings(next: VocalSeparationSettings)

    fun separateSong(song: Song): Boolean

    fun cancelSeparation()

    fun downloadPresetModel(modelId: String): Boolean

    fun cancelDownload()

    suspend fun importCustomModel(
        uriString: String,
        displayName: String,
        outputIsVocals: Boolean = true,
    ): Result<VocalModelEntry>

    fun deleteModel(modelId: String): Boolean

    fun setCacheMaxMb(maxMb: Int)

    fun clearCache()

    fun isSongSeparated(song: Song): Boolean

    fun clearError()
}
