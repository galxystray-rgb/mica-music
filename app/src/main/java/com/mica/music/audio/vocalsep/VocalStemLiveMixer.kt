package com.mica.music.audio.vocalsep

import android.media.AudioFormat
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.roundToInt

/**
 * Lock-free live PCM stem mixer for Shared PCM playback paths.
 *
 * Given an original stereo PCM buffer at [mediaPositionUs] and a bound cached vocal stem file,
 * mixes in place:
 *
 * `accompaniment = original - vocal`
 * `output = vocalGain * vocal + accompanimentGain * accompaniment`
 * `       = accompanimentGain * original + (vocalGain - accompanimentGain) * vocal`
 *
 * Properties:
 * - Zero audio alteration (bit-exact passthrough) whenever disabled or no stem matches active song.
 * - Preserves frequencies above the model's 44.1 kHz Nyquist inside the accompaniment subtraction.
 * - Generation-fenced stem swap: stale readers or retired stems are closed cleanly without
 *   blocking the ExoPlayer audio thread.
 */
class VocalStemLiveMixer {

    private class ActiveStem(
        val generation: Long,
        val songId: String,
        val stemPath: String,
        val reader: VocalStemFileFormat.Reader,
    )

    private val generationCounter = AtomicLong(0L)
    private val settingsRef = AtomicReference(VocalSeparationSettings())
    private val activeStemRef = AtomicReference<ActiveStem?>(null)

    // Audio-thread-owned smoothing and scratch buffers
    private var currentVocalGain = 1.0
    private var currentAccompGain = 1.0
    private var gainRampInitialized = false
    private var stemScratch = FloatArray(0)
    private var lastConfiguredSampleRate = 44_100
    private var smoothingCoeff = smoothingCoefficient(44_100)

    fun updateSettings(next: VocalSeparationSettings) {
        settingsRef.set(next.sanitized())
    }

    fun currentSettings(): VocalSeparationSettings = settingsRef.get()

    /**
     * Binds a cached vocal stem file for [songId] under a new generation token.
     * Pass `null` [stemFile] to detach (passthrough).
     */
    fun bindStem(songId: String?, stemFile: File?): Long {
        val gen = generationCounter.incrementAndGet()
        val current = activeStemRef.get()
        if (songId != null && stemFile != null &&
            current != null && current.songId == songId && current.stemPath == stemFile.absolutePath
        ) {
            return current.generation
        }

        val next = if (songId != null && stemFile != null && stemFile.isFile) {
            runCatching {
                ActiveStem(
                    generation = gen,
                    songId = songId,
                    stemPath = stemFile.absolutePath,
                    reader = VocalStemFileFormat.Reader.open(stemFile),
                )
            }.getOrNull()
        } else {
            null
        }

        val previous = activeStemRef.getAndSet(next)
        if (previous != null && previous !== next) {
            previous.reader.close()
        }
        return gen
    }

    fun clearActiveStem() {
        bindStem(null, null)
    }

    fun activeSongId(): String? = activeStemRef.get()?.songId

    fun isActiveForPlayback(): Boolean {
        val settings = settingsRef.get()
        return settings.isMixingRequired() && activeStemRef.get() != null
    }

    fun resetSmoothing() {
        gainRampInitialized = false
    }

    /**
     * Mixes [source] PCM into [destination] at [mediaPositionUs].
     * Returns `true` if signal was modified, `false` if caller should forward [source] untouched.
     */
    fun processBuffer(
        source: ByteBuffer,
        destination: ByteBuffer,
        androidEncoding: Int,
        sampleRateHz: Int,
        channelCount: Int,
        mediaPositionUs: Long,
    ): Boolean {
        if (channelCount != 2 || sampleRateHz <= 0 || mediaPositionUs < 0L) return false
        val settings = settingsRef.get()
        if (!settings.isMixingRequired()) {
            gainRampInitialized = false
            return false
        }
        val stem = activeStemRef.get() ?: run {
            gainRampInitialized = false
            return false
        }
        if (stem.reader.header.channelCount != 2) return false

        val bytesPerSample = bytesPerSample(androidEncoding)
        if (bytesPerSample == 0) return false
        val bytesPerFrame = bytesPerSample * channelCount
        val totalBytes = source.remaining()
        val frameCount = totalBytes / bytesPerFrame
        if (frameCount <= 0) return false

        if (sampleRateHz != lastConfiguredSampleRate) {
            lastConfiguredSampleRate = sampleRateHz
            smoothingCoeff = smoothingCoefficient(sampleRateHz)
        }

        val stemRate = stem.reader.header.sampleRateHz
        val startStemPos = mediaPositionUs.toDouble() * stemRate.toDouble() / 1_000_000.0
        val stepPerLiveFrame = stemRate.toDouble() / sampleRateHz.toDouble()
        val firstStemFrame = floor(startStemPos).toLong()
        val lastStemFrame = floor(startStemPos + (frameCount - 1) * stepPerLiveFrame).toLong() + 1L
        val stemReadFrames = ((lastStemFrame - firstStemFrame + 1L).coerceIn(1L, 1_048_576L)).toInt()

        val neededFloats = stemReadFrames * 2
        if (stemScratch.size < neededFloats) {
            stemScratch = FloatArray(neededFloats)
        }
        val readFrames = stem.reader.readFloatFrames(firstStemFrame, stemReadFrames, stemScratch)
        if (readFrames <= 0) {
            if (stem !== activeStemRef.get()) return false
            // Beyond stem end: treat vocal as 0 (pure accompaniment scaling)
            stemScratch.fill(0f, 0, neededFloats)
        }

        val targetVocal = settings.vocalLinearGain.toDouble()
        val targetAccomp = settings.accompanimentLinearGain.toDouble()
        if (!gainRampInitialized) {
            currentVocalGain = targetVocal
            currentAccompGain = targetAccomp
            gainRampInitialized = true
        }

        val readBuf = source.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        destination.clear()
        destination.order(ByteOrder.LITTLE_ENDIAN)

        val alpha = smoothingCoeff
        for (i in 0 until frameCount) {
            currentVocalGain += (targetVocal - currentVocalGain) * alpha
            currentAccompGain += (targetAccomp - currentAccompGain) * alpha

            val stemRel = (startStemPos + i * stepPerLiveFrame) - firstStemFrame
            val idx0 = floor(stemRel).toInt().coerceIn(0, stemReadFrames - 1)
            val idx1 = (idx0 + 1).coerceIn(0, stemReadFrames - 1)
            val frac = (stemRel - idx0).toFloat().coerceIn(0f, 1f)

            val vL = stemScratch[idx0 * 2] + (stemScratch[idx1 * 2] - stemScratch[idx0 * 2]) * frac
            val vR = stemScratch[idx0 * 2 + 1] + (stemScratch[idx1 * 2 + 1] - stemScratch[idx0 * 2 + 1]) * frac

            val origL = readSample(readBuf, androidEncoding)
            val origR = readSample(readBuf, androidEncoding)

            val deltaGain = currentVocalGain - currentAccompGain
            val outL = softClamp(origL * currentAccompGain + vL * deltaGain)
            val outR = softClamp(origR * currentAccompGain + vR * deltaGain)

            writeSample(destination, androidEncoding, outL)
            writeSample(destination, androidEncoding, outR)
        }

        // Copy any trailing partial bytes untouched (defensive)
        val remainder = totalBytes - frameCount * bytesPerFrame
        for (r in 0 until remainder) {
            destination.put(readBuf.get())
        }
        destination.flip()
        return true
    }

    private fun softClamp(sample: Double): Double {
        val absVal = abs(sample)
        if (absVal <= 0.98) return sample
        // Gentle soft-clip knee above 0.98 so boosted stems (up to 150%) avoid harsh digital clipping
        val excess = absVal - 0.98
        val shaped = 0.98 + 0.02 * (excess / (excess + 0.02))
        return if (sample >= 0.0) shaped else -shaped
    }

    private fun readSample(buf: ByteBuffer, encoding: Int): Double = when (encoding) {
        AudioFormat.ENCODING_PCM_16BIT -> buf.short.toDouble() / 32768.0
        AudioFormat.ENCODING_PCM_24BIT_PACKED -> {
            val b0 = buf.get().toInt() and 0xFF
            val b1 = buf.get().toInt() and 0xFF
            val b2 = buf.get().toInt()
            val signed = (b2 shl 16) or (b1 shl 8) or b0
            signed.toDouble() / 8_388_608.0
        }
        AudioFormat.ENCODING_PCM_32BIT -> buf.int.toDouble() / 2_147_483_648.0
        AudioFormat.ENCODING_PCM_FLOAT -> buf.float.toDouble()
        else -> 0.0
    }

    private fun writeSample(buf: ByteBuffer, encoding: Int, sample: Double) {
        val clamped = sample.coerceIn(-1.0, 1.0)
        when (encoding) {
            AudioFormat.ENCODING_PCM_16BIT -> {
                val s = (clamped * 32767.0).roundToInt().coerceIn(-32768, 32767)
                buf.putShort(s.toShort())
            }
            AudioFormat.ENCODING_PCM_24BIT_PACKED -> {
                val s = (clamped * 8_388_607.0).roundToInt().coerceIn(-8_388_608, 8_388_607)
                buf.put((s and 0xFF).toByte())
                buf.put(((s ushr 8) and 0xFF).toByte())
                buf.put(((s ushr 16) and 0xFF).toByte())
            }
            AudioFormat.ENCODING_PCM_32BIT -> {
                val s = (clamped * 2_147_483_647.0).toLong().coerceIn(Int.MIN_VALUE.toLong(), Int.MAX_VALUE.toLong())
                buf.putInt(s.toInt())
            }
            AudioFormat.ENCODING_PCM_FLOAT -> buf.putFloat(clamped.toFloat())
        }
    }

    companion object {
        private fun bytesPerSample(encoding: Int): Int = when (encoding) {
            AudioFormat.ENCODING_PCM_16BIT -> 2
            AudioFormat.ENCODING_PCM_24BIT_PACKED -> 3
            AudioFormat.ENCODING_PCM_32BIT -> 4
            AudioFormat.ENCODING_PCM_FLOAT -> 4
            else -> 0
        }

        private fun smoothingCoefficient(sampleRateHz: Int): Double {
            val tauSeconds = 0.015 // 15 ms smooth ramp
            return 1.0 - exp(-1.0 / (sampleRateHz.coerceAtLeast(1) * tauSeconds))
        }
    }
}
