package com.mica.music.media.vocalsep

import android.content.Context
import android.net.Uri
import android.os.Debug
import androidx.media3.common.C
import androidx.media3.common.audio.AudioProcessor
import androidx.media3.common.util.UnstableApi
import androidx.media3.decoder.ffmpeg.OfflineFfmpegPcmDecoder
import com.mica.music.audio.vocalsep.MdxChunkedSeparator
import com.mica.music.audio.vocalsep.MdxNetModelPresets
import com.mica.music.audio.vocalsep.MdxNetModelSpec
import com.mica.music.audio.vocalsep.StreamingStereoResampler
import com.mica.music.audio.vocalsep.VocalSeparationSettings
import com.mica.music.audio.vocalsep.VocalStemFileFormat
import com.mica.music.audio.vocalsep.VocalStemLiveMixer
import com.mica.music.audiofx.vocalsep.VocalModelEntry
import com.mica.music.audiofx.vocalsep.VocalModelDownloadState
import com.mica.music.audiofx.vocalsep.VocalSeparationJobState
import com.mica.music.audiofx.vocalsep.VocalSeparationPort
import com.mica.music.audiofx.vocalsep.VocalSeparationUiState
import com.mica.music.data.DsdSupport
import com.mica.music.data.Song
import com.mica.music.data.SongSource
import com.mica.music.data.preferences.UsbHybridOutputMode
import com.mica.music.data.preferences.UsbHybridPreferences
import com.mica.music.data.preferences.VocalSeparationPreferences
import com.mica.music.media.DsdDecimationAudioProcessor
import com.mica.music.media.DsdDecimationOutputMode
import com.mica.music.media.ape.ApeExtractor
import com.mica.music.media.dsf.DsfExtractor
import com.mica.music.media.loudness.LoudnessScanManager
import com.mica.music.media.loudness.OfflineMicaExtractorPcmDecoder
import com.mica.music.util.DiagnosticLog
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Process-scoped manager for on-device vocal/accompaniment separation, model management,
 * bounded LRU stem caching, and live stem binding.
 *
 * Mirrors [LoudnessScanManager] lifecycle: leaving Settings or Now Playing sheets does not
 * cancel an active separation or model download.
 */
@UnstableApi
internal object VocalSeparationManager {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val separationMutex = Mutex()
    private val _state = MutableStateFlow(VocalSeparationUiState())
    val state: StateFlow<VocalSeparationUiState> = _state.asStateFlow()

    val liveMixer = VocalStemLiveMixer()

    /** Wired by [com.mica.music.media.MicaMediaService] to toggle AudioPipelineCoordinator offload. */
    @Volatile
    var onDspActiveChanged: ((Boolean) -> Unit)? = null

    @Volatile
    private var initialized = false
    @Volatile
    private var appContext: Context? = null
    @Volatile
    private var modelStore: VocalModelStore? = null
    @Volatile
    private var cacheStore: VocalStemCacheStore? = null
    @Volatile
    private var backend: VocalInferenceBackend = OnnxRuntimeVocalBackend

    @Volatile
    private var activeJob: Job? = null
    private val separationCancelled = AtomicBoolean(false)

    @Volatile
    private var downloadJob: Job? = null
    private val downloadCancelled = AtomicBoolean(false)

    @Volatile
    private var activePlaybackSong: Song? = null

    @Synchronized
    fun ensureInitialized(context: Context) {
        val ctx = context.applicationContext
        if (initialized && appContext != null) return
        appContext = ctx
        modelStore = VocalModelStore(File(ctx.filesDir, "vocal_models"))
        cacheStore = VocalStemCacheStore(File(ctx.cacheDir, "vocal_stems"))
        val savedSettings = VocalSeparationPreferences.settings(ctx)
        liveMixer.updateSettings(savedSettings)
        initialized = true
        publishSnapshotLocked(ctx)
    }

    fun refreshState(context: Context) {
        ensureInitialized(context)
        publishSnapshot(context.applicationContext)
    }

    fun updateSettings(context: Context, next: VocalSeparationSettings) {
        ensureInitialized(context)
        val ctx = context.applicationContext
        val sanitized = next.sanitized()
        val prevModelId = VocalSeparationPreferences.settings(ctx).selectedModelId
        VocalSeparationPreferences.save(ctx, sanitized)
        liveMixer.updateSettings(sanitized)
        if (prevModelId != sanitized.selectedModelId || sanitized.enabled) {
            rebindActivePlaybackSong(ctx)
        } else if (!sanitized.enabled) {
            notifyDspState()
        }
        publishSnapshot(ctx)
    }

    fun bindPlaybackSong(context: Context, song: Song?) {
        ensureInitialized(context)
        activePlaybackSong = song
        rebindActivePlaybackSong(context.applicationContext)
        publishSnapshot(context.applicationContext)
    }

    fun isSongSeparated(context: Context, song: Song): Boolean {
        ensureInitialized(context)
        val ctx = context.applicationContext
        val cache = cacheStore ?: return false
        val models = modelStore ?: return false
        val settings = VocalSeparationPreferences.settings(ctx)
        val entry = models.findModel(settings.selectedModelId)?.takeIf { it.installed } ?: return false
        val key = cacheKeyFor(cache, song, entry)
        return cache.findStemByKey(key) != null
    }

    @Synchronized
    fun startSeparation(context: Context, song: Song): Boolean {
        ensureInitialized(context)
        val ctx = context.applicationContext
        if (activeJob?.isActive == true) return false
        if (!backend.isDeviceSupported()) {
            _state.value = _state.value.copy(
                lastError = "Device ABI is not arm64-v8a; on-device vocal separation is unsupported.",
            )
            return false
        }
        val models = modelStore ?: return false
        val cache = cacheStore ?: return false
        val settings = VocalSeparationPreferences.settings(ctx)
        val modelEntry = models.findModel(settings.selectedModelId)?.takeIf { it.installed }
        if (modelEntry == null) {
            _state.value = _state.value.copy(
                lastError = "Selected vocal separation model is not downloaded yet.",
            )
            return false
        }
        val installedPair = models.installedModelFile(modelEntry.spec.id) ?: return false

        separationCancelled.set(false)
        activeJob = scope.launch {
            separationMutex.withLock {
                runSeparationInternal(
                    context = ctx,
                    song = song,
                    modelEntry = modelEntry,
                    modelFile = installedPair.second,
                    cache = cache,
                )
            }
        }
        return true
    }

    fun cancelSeparation() {
        separationCancelled.set(true)
        activeJob?.cancel()
    }

    @Synchronized
    fun downloadPresetModel(context: Context, modelId: String): Boolean {
        ensureInitialized(context)
        val ctx = context.applicationContext
        if (downloadJob?.isActive == true) return false
        val spec = MdxNetModelPresets.byId(modelId) ?: return false
        val store = modelStore ?: return false

        downloadCancelled.set(false)
        _state.value = _state.value.copy(
            activeDownload = VocalModelDownloadState(
                modelId = modelId,
                downloadedBytes = 0L,
                totalBytes = spec.expectedSizeBytes ?: 0L,
            ),
            lastError = null,
        )
        downloadJob = scope.launch {
            try {
                val result = store.downloadPresetModel(
                    spec = spec,
                    onProgress = { downloaded, total ->
                        _state.value = _state.value.copy(
                            activeDownload = VocalModelDownloadState(
                                modelId = modelId,
                                downloadedBytes = downloaded,
                                totalBytes = total,
                            ),
                        )
                    },
                    isCancelled = { downloadCancelled.get() },
                )
                result.onSuccess {
                    // Auto-select downloaded model if current selected model wasn't installed yet
                    val cur = VocalSeparationPreferences.settings(ctx)
                    val curInstalled = store.findModel(cur.selectedModelId)?.installed == true
                    if (!curInstalled) {
                        VocalSeparationPreferences.save(ctx, cur.copy(selectedModelId = modelId))
                        liveMixer.updateSettings(VocalSeparationPreferences.settings(ctx))
                    }
                    rebindActivePlaybackSong(ctx)
                }.onFailure { err ->
                    _state.value = _state.value.copy(
                        lastError = err.message ?: err.javaClass.simpleName,
                    )
                }
            } catch (_: CancellationException) {
                // User cancelled download
            } finally {
                _state.value = _state.value.copy(activeDownload = null)
                publishSnapshot(ctx)
            }
        }
        return true
    }

    fun cancelDownload() {
        downloadCancelled.set(true)
        downloadJob?.cancel()
    }

    suspend fun importCustomModel(
        context: Context,
        uriString: String,
        displayName: String,
        outputIsVocals: Boolean,
    ): Result<VocalModelEntry> = withContext(Dispatchers.IO) {
        ensureInitialized(context)
        val ctx = context.applicationContext
        val store = modelStore ?: return@withContext Result.failure(IllegalStateException("ModelStore missing"))
        val uri = Uri.parse(uriString)
        val result = store.importCustomModel(
            context = ctx,
            uri = uri,
            displayName = displayName,
            outputIsVocals = outputIsVocals,
            inspectShape = { file -> backend.inspectTensorShape(file) },
        )
        result.onSuccess { imported ->
            val current = VocalSeparationPreferences.settings(ctx)
            VocalSeparationPreferences.save(ctx, current.copy(selectedModelId = imported.spec.id))
            liveMixer.updateSettings(VocalSeparationPreferences.settings(ctx))
            rebindActivePlaybackSong(ctx)
        }.onFailure { err ->
            _state.value = _state.value.copy(lastError = err.message ?: err.javaClass.simpleName)
        }
        publishSnapshot(ctx)
        result
    }

    fun deleteModel(context: Context, modelId: String): Boolean {
        ensureInitialized(context)
        val ctx = context.applicationContext
        val store = modelStore ?: return false
        scope.launch {
            store.deleteModel(modelId)
            rebindActivePlaybackSong(ctx)
            publishSnapshot(ctx)
        }
        return true
    }

    fun setCacheMaxMb(context: Context, maxMb: Int) {
        ensureInitialized(context)
        val ctx = context.applicationContext
        VocalSeparationPreferences.setCacheMaxMb(ctx, maxMb)
        val budgetBytes = VocalSeparationPreferences.cacheMaxMb(ctx).toLong() * 1024L * 1024L
        scope.launch {
            cacheStore?.trimToBudget(budgetBytes)
            rebindActivePlaybackSong(ctx)
            publishSnapshot(ctx)
        }
    }

    fun clearCache(context: Context) {
        ensureInitialized(context)
        val ctx = context.applicationContext
        liveMixer.clearActiveStem()
        notifyDspState()
        scope.launch {
            cacheStore?.clear()
            publishSnapshot(ctx)
        }
    }

    fun clearError() {
        _state.value = _state.value.copy(lastError = null)
    }

    private suspend fun runSeparationInternal(
        context: Context,
        song: Song,
        modelEntry: VocalModelEntry,
        modelFile: File,
        cache: VocalStemCacheStore,
    ) {
        val spec = modelEntry.spec
        val cacheKey = cacheKeyFor(cache, song, modelEntry)
        val startGeneration = cache.currentGeneration()
        val tempSourceFile = File(context.cacheDir, "vocal_sep_src_${System.nanoTime()}.f32")
        val partStemFile = cache.partFileForKey(cacheKey, startGeneration)

        _state.value = _state.value.copy(
            job = VocalSeparationJobState(
                running = true,
                songId = song.id,
                songTitle = song.title,
                completedChunks = 0,
                totalChunks = 0,
                liveRtf = 0f,
            ),
            lastError = null,
        )

        var peakRssMb = currentRssMb()
        val overallStartNs = System.nanoTime()

        try {
            check(song.source == SongSource.LIBRARY || song.source == SongSource.TRANSIENT_EXTERNAL) {
                "Only local tracks are supported for on-device separation."
            }
            val totalFrames = decodeSongToTemp44kStereoFloat(context, song, spec.sampleRateHz, tempSourceFile)
            if (separationCancelled.get()) throw CancellationException("Separation cancelled")
            check(totalFrames > 0) { "Decoded audio contains no PCM frames" }
            peakRssMb = maxOf(peakRssMb, currentRssMb())

            val audioDurationMs = (totalFrames.toLong() * 1_000L) / spec.sampleRateHz.toLong()
            val loadStartNs = System.nanoTime()
            val session = backend.openSession(modelFile, spec)
            val modelLoadMs = (System.nanoTime() - loadStartNs) / 1_000_000L
            peakRssMb = maxOf(peakRssMb, currentRssMb())

            var firstChunkMs = 0L
            var cumulativeChunkWorkMs = 0L

            session.use { ortSession ->
                RandomAccessFile(tempSourceFile, "r").use { srcRaf ->
                    VocalStemFileFormat.Writer(partStemFile, spec.sampleRateHz, 2).use { writer ->
                        val readScratchBytes = ByteArray(spec.chunkSamples * 2 * Float.SIZE_BYTES)
                        val separator = MdxChunkedSeparator(spec) { inTensor, outTensor ->
                            ortSession.infer(inTensor, outTensor)
                        }
                        separator.separate(
                            totalFrames = totalFrames,
                            readSourceFrames = { startFrame, frameCount, dst ->
                                readFloatStereoFrames(srcRaf, startFrame, frameCount, dst, readScratchBytes)
                            },
                            onVocalFramesReady = { interleavedVocal, count ->
                                writer.writeFloatFrames(interleavedVocal, count)
                            },
                            onChunkComplete = { metrics ->
                                val chunkMs = metrics.stftMs + metrics.inferMs + metrics.istftMs
                                if (metrics.chunkIndex == 0) firstChunkMs = chunkMs
                                cumulativeChunkWorkMs += chunkMs
                                peakRssMb = maxOf(peakRssMb, currentRssMb())
                                val processedAudioMs = ((metrics.chunkIndex + 1).toLong() * spec.chunkStepSamples * 1_000L / spec.sampleRateHz)
                                    .coerceAtMost(audioDurationMs.coerceAtLeast(1L))
                                val liveRtf = if (processedAudioMs > 0L) {
                                    cumulativeChunkWorkMs.toFloat() / processedAudioMs.toFloat()
                                } else {
                                    0f
                                }
                                _state.value = _state.value.copy(
                                    job = VocalSeparationJobState(
                                        running = true,
                                        songId = song.id,
                                        songTitle = song.title,
                                        completedChunks = metrics.chunkIndex + 1,
                                        totalChunks = metrics.totalChunks,
                                        liveRtf = liveRtf,
                                    ),
                                )
                            },
                            isCancelled = { separationCancelled.get() },
                        )
                        if (separationCancelled.get()) throw CancellationException("Separation cancelled")
                        writer.finish()
                    }
                }
                val totalSeparationMs = (System.nanoTime() - overallStartNs) / 1_000_000L
                val finalRtf = if (audioDurationMs > 0L) {
                    totalSeparationMs.toFloat() / audioDurationMs.toFloat()
                } else {
                    0f
                }

                val maxCacheBytes = VocalSeparationPreferences.cacheMaxMb(context).toLong() * 1024L * 1024L
                val committed = cache.commitStem(
                    expectedGeneration = startGeneration,
                    songId = song.id,
                    cacheKey = cacheKey,
                    partFile = partStemFile,
                    maxCacheBytes = maxCacheBytes,
                )
                if (committed) {
                    val bench = VocalSeparationPreferences.BenchmarkRecord(
                        modelId = spec.id,
                        provider = ortSession.providerName,
                        modelLoadMs = modelLoadMs,
                        firstChunkMs = firstChunkMs,
                        totalSeparationMs = totalSeparationMs,
                        audioDurationMs = audioDurationMs,
                        rtf = finalRtf,
                        peakRssMb = peakRssMb,
                        recordedAtMs = System.currentTimeMillis(),
                    )
                    VocalSeparationPreferences.saveBenchmark(context, bench)
                    DiagnosticLog.event(
                        "VocalSep",
                        "done song=${song.id.takeLast(12)} model=${spec.id} provider=${ortSession.providerName} " +
                            "loadMs=$modelLoadMs firstChunkMs=$firstChunkMs totalMs=$totalSeparationMs " +
                            "audioMs=$audioDurationMs rtf=${"%.2f".format(finalRtf)} peakRssMb=$peakRssMb",
                    )
                    rebindActivePlaybackSong(context)
                }
            }
        } catch (_: CancellationException) {
            runCatching { partStemFile.delete() }
            DiagnosticLog.event("VocalSep", "cancelled song=${song.id.takeLast(12)}")
        } catch (error: Throwable) {
            runCatching { partStemFile.delete() }
            DiagnosticLog.event(
                "VocalSep",
                "failed song=${song.id.takeLast(12)} err=${error.javaClass.simpleName}: ${error.message}",
            )
            _state.value = _state.value.copy(
                lastError = error.message ?: error.javaClass.simpleName,
            )
        } finally {
            runCatching { tempSourceFile.delete() }
            _state.value = _state.value.copy(job = VocalSeparationJobState())
            publishSnapshot(context)
        }
    }

    private fun decodeSongToTemp44kStereoFloat(
        context: Context,
        song: Song,
        targetSampleRate: Int,
        outFile: File,
    ): Int {
        val uri = Uri.parse(song.mediaUri)
        val isDsd = DsdSupport.isDsdSong(song)
        val extension = song.fileName.substringAfterLast('.', "").lowercase()
        var totalFrames = 0

        RandomAccessFile(outFile, "rw").use { raf ->
            raf.setLength(0L)
            val consumer = Stereo44kPcmFileConsumer(
                context = context,
                dsd = isDsd,
                targetSampleRate = targetSampleRate,
                raf = raf,
                isCancelled = { separationCancelled.get() },
            )
            when {
                isDsd -> {
                    check(LoudnessScanManager.hasDsfHeader(context, uri)) {
                        "Only DSF DSD files are supported for separation."
                    }
                    OfflineMicaExtractorPcmDecoder.decode(context, uri, DsfExtractor(), consumer)
                }
                extension == "ape" || song.metadata.playbackMimeType.contains("ape", ignoreCase = true) ->
                    OfflineMicaExtractorPcmDecoder.decode(context, uri, ApeExtractor(), consumer)
                else -> OfflineFfmpegPcmDecoder.decode(context, uri, consumer)
            }
            consumer.finish()
            totalFrames = consumer.writtenFrames
        }
        return totalFrames
    }

    private class Stereo44kPcmFileConsumer(
        private val context: Context,
        private val dsd: Boolean,
        private val targetSampleRate: Int,
        private val raf: RandomAccessFile,
        private val isCancelled: () -> Boolean,
    ) : OfflineFfmpegPcmDecoder.PcmConsumer {
        private var inputChannels = 2
        private var resampler: StreamingStereoResampler? = null
        private var dsdProcessor: DsdDecimationAudioProcessor? = null
        private var dsdInputBuf = ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder())
        private var dsdFloatScratch = FloatArray(0)
        private var stereoScratch = FloatArray(0)
        private var writeByteScratch = ByteArray(0)
        var writtenFrames: Int = 0
            private set

        override fun onFormat(sampleRateHz: Int, channelCount: Int) {
            inputChannels = channelCount.coerceAtLeast(1)
            if (!dsd) {
                resampler = StreamingStereoResampler(sampleRateHz, targetSampleRate)
                return
            }
            val processor = DsdDecimationAudioProcessor(
                context = context,
                decimationOutputMode = DsdDecimationOutputMode.FloatPcm,
                forcedTargetSampleRateHz = 88_200,
            )
            val output = processor.configure(
                AudioProcessor.AudioFormat(sampleRateHz, inputChannels, C.ENCODING_PCM_FLOAT),
            )
            dsdProcessor = processor.takeIf { it.isActive }
            inputChannels = output.channelCount.coerceAtLeast(1)
            resampler = StreamingStereoResampler(output.sampleRate, targetSampleRate)
        }

        override fun onPcm(interleaved: FloatArray, sampleCount: Int): Boolean {
            if (isCancelled()) return false
            val processor = dsdProcessor
            if (processor == null) {
                feedNormalizedStereo(interleaved, sampleCount)
                return !isCancelled()
            }
            val requiredBytes = sampleCount * Float.SIZE_BYTES
            if (dsdInputBuf.capacity() < requiredBytes) {
                dsdInputBuf = ByteBuffer.allocateDirect(requiredBytes).order(ByteOrder.nativeOrder())
            } else {
                dsdInputBuf.clear()
            }
            repeat(sampleCount) { i -> dsdInputBuf.putFloat(interleaved[i]) }
            dsdInputBuf.flip()
            processor.queueInput(dsdInputBuf)
            drainDsd(processor)
            return !isCancelled()
        }

        fun finish() {
            dsdProcessor?.let { processor ->
                processor.queueEndOfStream()
                drainDsd(processor)
            }
        }

        private fun drainDsd(processor: DsdDecimationAudioProcessor) {
            while (true) {
                val out = processor.output
                if (!out.hasRemaining()) return
                val count = out.remaining() / Float.SIZE_BYTES
                if (dsdFloatScratch.size < count) dsdFloatScratch = FloatArray(count)
                val dup = out.duplicate().order(ByteOrder.nativeOrder())
                repeat(count) { i -> dsdFloatScratch[i] = dup.float }
                feedNormalizedStereo(dsdFloatScratch, count)
                out.position(out.limit())
            }
        }

        private fun feedNormalizedStereo(interleaved: FloatArray, sampleCount: Int) {
            val ch = inputChannels
            val frames = sampleCount / ch
            if (frames <= 0) return
            val stereo: FloatArray = if (ch == 2) {
                interleaved
            } else {
                val needed = frames * 2
                if (stereoScratch.size < needed) stereoScratch = FloatArray(needed)
                for (f in 0 until frames) {
                    val base = f * ch
                    val left = interleaved[base]
                    val right = if (ch >= 2) interleaved[base + 1] else left
                    stereoScratch[f * 2] = left
                    stereoScratch[f * 2 + 1] = right
                }
                stereoScratch
            }
            resampler?.process(stereo, frames) { outStereo, outFrames ->
                writeStereoFloatBlock(outStereo, outFrames)
            }
        }

        private fun writeStereoFloatBlock(stereo: FloatArray, frameCount: Int) {
            if (frameCount <= 0) return
            val sampleCount = frameCount * 2
            val byteCount = sampleCount * Float.SIZE_BYTES
            if (writeByteScratch.size < byteCount) {
                writeByteScratch = ByteArray(byteCount)
            }
            val bb = ByteBuffer.wrap(writeByteScratch, 0, byteCount).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until sampleCount) {
                bb.putFloat(stereo[i])
            }
            raf.write(writeByteScratch, 0, byteCount)
            writtenFrames += frameCount
        }
    }

    private fun readFloatStereoFrames(
        raf: RandomAccessFile,
        startFrame: Int,
        frameCount: Int,
        dst: FloatArray,
        scratchBytes: ByteArray,
    ) {
        val bytesToRead = frameCount * 2 * Float.SIZE_BYTES
        val buf = if (scratchBytes.size >= bytesToRead) scratchBytes else ByteArray(bytesToRead)
        raf.seek(startFrame.toLong() * 2L * Float.SIZE_BYTES)
        var offset = 0
        while (offset < bytesToRead) {
            val read = raf.read(buf, offset, bytesToRead - offset)
            if (read <= 0) break
            offset += read
        }
        val bb = ByteBuffer.wrap(buf, 0, offset).order(ByteOrder.LITTLE_ENDIAN)
        val floatsRead = offset / Float.SIZE_BYTES
        for (i in 0 until floatsRead) {
            dst[i] = bb.float
        }
        if (floatsRead < frameCount * 2) {
            dst.fill(0f, floatsRead, frameCount * 2)
        }
    }

    private fun rebindActivePlaybackSong(context: Context) {
        val song = activePlaybackSong
        val cache = cacheStore
        val models = modelStore
        val settings = VocalSeparationPreferences.settings(context)
        if (song == null || cache == null || models == null) {
            liveMixer.clearActiveStem()
            notifyDspState()
            return
        }
        val modelEntry = models.findModel(settings.selectedModelId)?.takeIf { it.installed }
        if (modelEntry == null) {
            liveMixer.clearActiveStem()
            notifyDspState()
            return
        }
        val key = cacheKeyFor(cache, song, modelEntry)
        val stemFile = cache.findStemForSong(song.id, key)
        liveMixer.bindStem(song.id, stemFile)
        notifyDspState()
    }

    private fun notifyDspState() {
        val active = liveMixer.isActiveForPlayback()
        onDspActiveChanged?.invoke(active)
    }

    private fun cacheKeyFor(
        cache: VocalStemCacheStore,
        song: Song,
        modelEntry: VocalModelEntry,
    ): String = cache.buildCacheKey(
        songId = song.id,
        sourceSizeBytes = song.sizeBytes,
        sourceModifiedMs = song.dateModifiedMs,
        modelId = modelEntry.spec.id,
        modelSha256Prefix = modelEntry.sha256Prefix,
    )

    private fun publishSnapshot(context: Context) {
        synchronized(this) {
            publishSnapshotLocked(context)
        }
    }

    private fun publishSnapshotLocked(context: Context) {
        val settings = VocalSeparationPreferences.settings(context)
        val models = modelStore?.listModels().orEmpty()
        val cache = cacheStore
        val usbMode = UsbHybridPreferences.outputMode(context)
        val usbExclusive = usbMode != UsbHybridOutputMode.SharedPcm
        val activeSong = activePlaybackSong
        val stemReady = activeSong != null && liveMixer.activeSongId() == activeSong.id
        _state.value = _state.value.copy(
            deviceSupported = backend.isDeviceSupported(),
            settings = settings,
            models = models,
            cachedSongIds = cache?.cachedSongIdsSnapshot().orEmpty(),
            cacheUsedBytes = cache?.totalUsedBytes() ?: 0L,
            cacheMaxMb = VocalSeparationPreferences.cacheMaxMb(context),
            activePlaybackSongId = activeSong?.id,
            activePlaybackStemReady = stemReady,
            usbExclusiveBypassed = usbExclusive,
            lastBenchmark = VocalSeparationPreferences.lastBenchmark(context),
        )
    }

    private fun currentRssMb(): Int {
        val statusRssKb = runCatching {
            File("/proc/self/status").useLines { lines ->
                lines.firstOrNull { it.startsWith("VmRSS:") }
                    ?.substringAfter(':')
                    ?.trim()
                    ?.substringBefore(' ')
                    ?.toLongOrNull()
            }
        }.getOrNull()
        if (statusRssKb != null && statusRssKb > 0L) {
            return (statusRssKb / 1024L).toInt()
        }
        val nativeMb = (Debug.getNativeHeapAllocatedSize() / (1024L * 1024L)).toInt()
        val javaMb = ((Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / (1024L * 1024L)).toInt()
        return (nativeMb + javaMb).coerceAtLeast(0)
    }
}

@UnstableApi
internal class MediaVocalSeparationPort(
    private val context: Context,
) : VocalSeparationPort {
    override val state: StateFlow<VocalSeparationUiState>
        get() {
            VocalSeparationManager.ensureInitialized(context)
            return VocalSeparationManager.state
        }

    override fun refreshState() = VocalSeparationManager.refreshState(context)

    override fun updateSettings(next: VocalSeparationSettings) =
        VocalSeparationManager.updateSettings(context, next)

    override fun separateSong(song: Song): Boolean =
        VocalSeparationManager.startSeparation(context, song)

    override fun cancelSeparation() = VocalSeparationManager.cancelSeparation()

    override fun downloadPresetModel(modelId: String): Boolean =
        VocalSeparationManager.downloadPresetModel(context, modelId)

    override fun cancelDownload() = VocalSeparationManager.cancelDownload()

    override suspend fun importCustomModel(
        uriString: String,
        displayName: String,
        outputIsVocals: Boolean,
    ): Result<VocalModelEntry> =
        VocalSeparationManager.importCustomModel(context, uriString, displayName, outputIsVocals)

    override fun deleteModel(modelId: String): Boolean =
        VocalSeparationManager.deleteModel(context, modelId)

    override fun setCacheMaxMb(maxMb: Int) =
        VocalSeparationManager.setCacheMaxMb(context, maxMb)

    override fun clearCache() = VocalSeparationManager.clearCache(context)

    override fun isSongSeparated(song: Song): Boolean =
        VocalSeparationManager.isSongSeparated(context, song)

    override fun clearError() = VocalSeparationManager.clearError()
}
