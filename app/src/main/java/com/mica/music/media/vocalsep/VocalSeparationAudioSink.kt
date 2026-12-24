package com.mica.music.media.vocalsep

import androidx.media3.common.C
import androidx.media3.common.Format
import androidx.media3.common.MimeTypes
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.audio.ForwardingAudioSink
import com.mica.music.audio.vocalsep.VocalStemLiveMixer
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Shared-PCM [ForwardingAudioSink] that mixes a cached vocal stem into live playback
 * aligned to `(presentationTimeUs - outputStreamOffsetUs)`.
 *
 * Audio quality guarantees:
 * - Never installed on USB Exclusive (`UsbDirectPcm`, `UsbDop`, `UsbNativeDsdExperimental`) sinks.
 * - When disabled or no stem is bound for the active song, forwards [buffer] directly without
 *   copying or mutating bytes (bit-exact passthrough).
 * - Handles partial consumption backpressure from the inner sink without duplicating DSP work.
 */
@UnstableApi
internal class VocalSeparationAudioSink(
    sink: AudioSink,
    private val mixer: VocalStemLiveMixer,
) : ForwardingAudioSink(sink) {

    private var androidEncoding = android.media.AudioFormat.ENCODING_INVALID
    private var sampleRateHz = 0
    private var channelCount = 0
    private var linearStereoPcm = false
    private var outputStreamOffsetUs = 0L

    private var mixedBuffer: ByteBuffer = ByteBuffer.allocateDirect(0).order(ByteOrder.LITTLE_ENDIAN)
    private var hasPendingMixed = false
    private var pendingPresentationTimeUs = C.TIME_UNSET
    private var pendingEncodedAccessUnitCount = 1

    @Throws(AudioSink.ConfigurationException::class)
    override fun configure(inputFormat: Format, specifiedBufferSize: Int, outputChannels: IntArray?) {
        androidEncoding = media3EncodingToAndroid(inputFormat.pcmEncoding)
        sampleRateHz = inputFormat.sampleRate
        channelCount = inputFormat.channelCount
        linearStereoPcm = MimeTypes.AUDIO_RAW == inputFormat.sampleMimeType &&
            channelCount == 2 &&
            androidEncoding != android.media.AudioFormat.ENCODING_INVALID
        clearPending()
        mixer.resetSmoothing()
        super.configure(inputFormat, specifiedBufferSize, outputChannels)
    }

    override fun setOutputStreamOffsetUs(outputStreamOffsetUs: Long) {
        this.outputStreamOffsetUs = outputStreamOffsetUs
        super.setOutputStreamOffsetUs(outputStreamOffsetUs)
    }

    @Throws(AudioSink.InitializationException::class, AudioSink.WriteException::class)
    override fun handleBuffer(
        buffer: ByteBuffer,
        presentationTimeUs: Long,
        encodedAccessUnitCount: Int,
    ): Boolean {
        if (hasPendingMixed) {
            val accepted = super.handleBuffer(
                mixedBuffer,
                pendingPresentationTimeUs,
                pendingEncodedAccessUnitCount,
            )
            if (!accepted) {
                return false
            }
            hasPendingMixed = false
            if (!buffer.hasRemaining()) {
                return true
            }
        }

        if (!linearStereoPcm || !buffer.hasRemaining() || !mixer.isActiveForPlayback()) {
            return super.handleBuffer(buffer, presentationTimeUs, encodedAccessUnitCount)
        }

        val mediaPositionUs = (presentationTimeUs - outputStreamOffsetUs).coerceAtLeast(0L)
        val neededBytes = buffer.remaining()
        if (mixedBuffer.capacity() < neededBytes) {
            mixedBuffer = ByteBuffer.allocateDirect(neededBytes).order(ByteOrder.LITTLE_ENDIAN)
        } else {
            mixedBuffer.clear()
        }

        val modified = mixer.processBuffer(
            source = buffer,
            destination = mixedBuffer,
            androidEncoding = androidEncoding,
            sampleRateHz = sampleRateHz,
            channelCount = channelCount,
            mediaPositionUs = mediaPositionUs,
        )
        if (!modified) {
            return super.handleBuffer(buffer, presentationTimeUs, encodedAccessUnitCount)
        }

        // Consume caller's input buffer now that we own the mixed copy
        buffer.position(buffer.limit())
        val accepted = super.handleBuffer(mixedBuffer, presentationTimeUs, encodedAccessUnitCount)
        if (!accepted) {
            hasPendingMixed = true
            pendingPresentationTimeUs = presentationTimeUs
            pendingEncodedAccessUnitCount = encodedAccessUnitCount
            return false
        }
        return true
    }

    override fun hasPendingData(): Boolean = hasPendingMixed || super.hasPendingData()

    override fun handleDiscontinuity() {
        clearPending()
        mixer.resetSmoothing()
        super.handleDiscontinuity()
    }

    override fun flush() {
        clearPending()
        mixer.resetSmoothing()
        super.flush()
    }

    override fun reset() {
        clearPending()
        outputStreamOffsetUs = 0L
        mixer.resetSmoothing()
        super.reset()
    }

    override fun release() {
        clearPending()
        super.release()
    }

    private fun clearPending() {
        hasPendingMixed = false
        mixedBuffer.clear().limit(0)
        pendingPresentationTimeUs = C.TIME_UNSET
        pendingEncodedAccessUnitCount = 1
    }

    private fun media3EncodingToAndroid(encoding: Int): Int = when (encoding) {
        C.ENCODING_PCM_16BIT -> android.media.AudioFormat.ENCODING_PCM_16BIT
        C.ENCODING_PCM_24BIT -> android.media.AudioFormat.ENCODING_PCM_24BIT_PACKED
        C.ENCODING_PCM_32BIT -> android.media.AudioFormat.ENCODING_PCM_32BIT
        C.ENCODING_PCM_FLOAT -> android.media.AudioFormat.ENCODING_PCM_FLOAT
        else -> android.media.AudioFormat.ENCODING_INVALID
    }
}
