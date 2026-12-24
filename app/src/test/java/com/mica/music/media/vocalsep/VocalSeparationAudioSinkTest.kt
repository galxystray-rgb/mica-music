package com.mica.music.media.vocalsep

import androidx.media3.common.C
import androidx.media3.common.Format
import androidx.media3.common.MimeTypes
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.audio.AudioSink
import com.mica.music.audio.vocalsep.VocalSeparationSettings
import com.mica.music.audio.vocalsep.VocalStemFileFormat
import com.mica.music.audio.vocalsep.VocalStemLiveMixer
import io.mockk.every
import io.mockk.mockk
import io.mockk.slot
import io.mockk.verify
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

@UnstableApi
class VocalSeparationAudioSinkTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun pcmFloatFormat(sampleRate: Int = 44_100, channelCount: Int = 2): Format =
        Format.Builder()
            .setSampleMimeType(MimeTypes.AUDIO_RAW)
            .setPcmEncoding(C.ENCODING_PCM_FLOAT)
            .setSampleRate(sampleRate)
            .setChannelCount(channelCount)
            .build()

    private fun writeConstantVocalStem(frames: Int, vocalValue: Float): File {
        val file = tempFolder.newFile("stem_${System.nanoTime()}.mica-vstem")
        VocalStemFileFormat.Writer(file, 44_100, 2).use { writer ->
            val pcm = FloatArray(frames * 2) { vocalValue }
            writer.writeFloatFrames(pcm, frames)
            writer.finish()
        }
        return file
    }

    private fun stereoFloatBuffer(frames: Int, value: Float): ByteBuffer =
        ByteBuffer.allocateDirect(frames * 2 * Float.SIZE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
            .apply {
                repeat(frames * 2) { putFloat(value) }
                flip()
            }

    @Test
    fun disabledMixer_forwardsExactSourceBufferBitExact() {
        val inner = mockk<AudioSink>(relaxed = true)
        val captured = slot<ByteBuffer>()
        every { inner.handleBuffer(capture(captured), any(), any()) } returns true

        val mixer = VocalStemLiveMixer()
        val stem = writeConstantVocalStem(1024, 0.25f)
        mixer.bindStem("song-1", stem)
        // Default settings: enabled = false -> bit-exact passthrough
        val sink = VocalSeparationAudioSink(inner, mixer)
        sink.configure(pcmFloatFormat(), 0, null)

        val source = stereoFloatBuffer(64, 0.5f)
        assertTrue(sink.handleBuffer(source, 0L, 1))
        assertSame(source, captured.captured)
        assertEquals(0.5f, captured.captured.getFloat(0), 0f)
    }

    @Test
    fun activeMixer_subtractsOffsetAlignedVocalInKaraokeMode() {
        val inner = mockk<AudioSink>(relaxed = true)
        val captured = slot<ByteBuffer>()
        every { inner.handleBuffer(capture(captured), any(), any()) } returns true

        // Stem has 0.0 for first 100 frames, then 0.30 for frames 100..299
        val stemFile = tempFolder.newFile("offset_stem.mica-vstem")
        VocalStemFileFormat.Writer(stemFile, 44_100, 2).use { writer ->
            val pcm = FloatArray(300 * 2)
            for (f in 100 until 300) {
                pcm[f * 2] = 0.30f
                pcm[f * 2 + 1] = 0.30f
            }
            writer.writeFloatFrames(pcm, 300)
            writer.finish()
        }

        val mixer = VocalStemLiveMixer()
        mixer.bindStem("song-offset", stemFile)
        mixer.updateSettings(
            VocalSeparationSettings(
                enabled = true,
                vocalGainPercent = 0,
                accompanimentGainPercent = 100,
            ),
        )

        val sink = VocalSeparationAudioSink(inner, mixer)
        sink.configure(pcmFloatFormat(), 0, null)
        val streamOffsetUs = 1_000_000L
        sink.setOutputStreamOffsetUs(streamOffsetUs)

        // Frame 150 in media timeline is ~3401 us; presentationTimeUs = streamOffsetUs + 3401
        val mediaUs = (150L * 1_000_000L) / 44_100L
        val source = stereoFloatBuffer(32, 0.50f)
        assertTrue(sink.handleBuffer(source, streamOffsetUs + mediaUs, 1))

        assertNotSame(source, captured.captured)
        val out = captured.captured.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        // Expected: orig (0.50) - vocal (0.30) = 0.20
        assertTrue(abs(out.getFloat(0) - 0.20f) < 0.01f)
    }

    @Test
    fun partialInnerWrite_drainsPendingMixedBufferWithoutDroppingOrRemixing() {
        val inner = mockk<AudioSink>(relaxed = true)
        val totalOutputBytes = 64 * 2 * Float.SIZE_BYTES
        var consumedBytes = 0
        every { inner.handleBuffer(any(), any(), any()) } answers {
            val buf = firstArg<ByteBuffer>()
            if (buf.remaining() > 128) {
                buf.position(buf.position() + 128)
                consumedBytes += 128
                false
            } else {
                consumedBytes += buf.remaining()
                buf.position(buf.limit())
                true
            }
        }

        val mixer = VocalStemLiveMixer()
        mixer.bindStem("song-bp", writeConstantVocalStem(1024, 0.20f))
        mixer.updateSettings(
            VocalSeparationSettings(
                enabled = true,
                vocalGainPercent = 0,
                accompanimentGainPercent = 100,
            ),
        )

        val sink = VocalSeparationAudioSink(inner, mixer)
        sink.configure(pcmFloatFormat(), 0, null)

        val source = stereoFloatBuffer(64, 0.60f)
        // First call mixes, consumes source, inner takes 128 bytes and returns false
        assertFalse(sink.handleBuffer(source, 0L, 1))
        assertEquals(source.limit(), source.position())
        assertTrue(sink.hasPendingData())

        // Subsequent retries drain remaining chunks until accepted
        var guard = 0
        while (!sink.handleBuffer(source, 0L, 1) && guard++ < 10) {
            assertTrue(sink.hasPendingData())
        }
        assertEquals(totalOutputBytes, consumedBytes)
        verify(atLeast = 2) { inner.handleBuffer(any(), 0L, 1) }
    }

    @Test
    fun flushClearsPendingMixedBuffer() {
        val inner = mockk<AudioSink>(relaxed = true)
        every { inner.handleBuffer(any(), any(), any()) } returns false
        every { inner.hasPendingData() } returns false

        val mixer = VocalStemLiveMixer()
        mixer.bindStem("song-flush", writeConstantVocalStem(1024, 0.20f))
        mixer.updateSettings(
            VocalSeparationSettings(
                enabled = true,
                vocalGainPercent = 0,
                accompanimentGainPercent = 100,
            ),
        )

        val sink = VocalSeparationAudioSink(inner, mixer)
        sink.configure(pcmFloatFormat(), 0, null)

        val source = stereoFloatBuffer(32, 0.50f)
        assertFalse(sink.handleBuffer(source, 0L, 1))
        assertTrue(sink.hasPendingData())

        sink.flush()
        assertFalse(sink.hasPendingData())
    }
}
