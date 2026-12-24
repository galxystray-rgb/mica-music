package com.mica.music.audio.vocalsep

import android.media.AudioFormat
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VocalSeparationDspTest {

    @Test
    fun mixedRadixFftRoundTripIsExactFor4096_6144_7680() {
        for (size in listOf(64, 192, 480, 4_096, 6_144, 7_680)) {
            val fft = MixedRadixFft(size)
            val origRe = FloatArray(size) { i ->
                (0.6 * sin(2.0 * PI * 7 * i / size) + 0.3 * sin(2.0 * PI * 31 * i / size)).toFloat()
            }
            val origIm = FloatArray(size) { i ->
                (0.2 * sin(2.0 * PI * 13 * i / size)).toFloat()
            }
            val re = origRe.copyOf()
            val im = origIm.copyOf()

            fft.forward(re, im)
            fft.inverse(re, im)

            var maxErr = 0f
            for (i in 0 until size) {
                maxErr = maxOf(maxErr, abs(re[i] - origRe[i]), abs(im[i] - origIm[i]))
            }
            assertTrue("FFT size=$size maxErr=$maxErr too large", maxErr < 1e-4f)
        }
    }

    @Test
    fun mdxStftRoundTripReconstructsBandlimitedStereoSignal() {
        // Use a compact 2-3-5 spec with full bin retention (dimF = nFft/2 + 1) to verify exact COLA
        val spec = MdxNetModelSpec(
            id = "test_spec",
            displayName = "Test",
            fileName = "test.onnx",
            downloadUrl = null,
            expectedSizeBytes = null,
            expectedSha256 = null,
            nFft = 384, // 3 * 128
            hopLength = 64,
            dimF = 193,
            dimT = 32,
            edgeTrimSamples = 192,
            overlapRatio = 0.10f,
            compensation = 1.0f,
            outputIsVocals = true,
        )
        val processor = MdxStftProcessor(spec)
        val samples = spec.chunkSamples
        val input = FloatArray(samples * 2)
        for (i in 0 until samples) {
            input[i * 2] = (0.5 * sin(2.0 * PI * 440.0 * i / 44_100.0)).toFloat()
            input[i * 2 + 1] = (0.4 * sin(2.0 * PI * 880.0 * i / 44_100.0)).toFloat()
        }
        val tensor = FloatArray(processor.tensorElementCount)
        val reconstructed = FloatArray(samples * 2)

        processor.stft(input, tensor)
        processor.istft(tensor, reconstructed)

        var maxErr = 0f
        for (i in 128 until (samples - 128)) {
            maxErr = maxOf(
                maxErr,
                abs(reconstructed[i * 2] - input[i * 2]),
                abs(reconstructed[i * 2 + 1] - input[i * 2 + 1]),
            )
        }
        assertTrue("STFT->iSTFT interior reconstruction error $maxErr too large", maxErr < 1e-3f)
    }

    @Test
    fun mdxChunkedSeparatorStitchesMultipleChunksWithoutBoundaryDiscontinuity() {
        val spec = MdxNetModelSpec(
            id = "chunk_test",
            displayName = "Chunk Test",
            fileName = "chunk.onnx",
            downloadUrl = null,
            expectedSizeBytes = null,
            expectedSha256 = null,
            nFft = 256,
            hopLength = 64,
            dimF = 129,
            dimT = 16, // chunkSamples = 960, edgeTrim = 128, useful = 704, step = 634
            edgeTrimSamples = 128,
            overlapRatio = 0.10f,
            compensation = 1.0f,
            outputIsVocals = true,
        )
        val totalFrames = 2_500
        val source = FloatArray(totalFrames * 2) { idx ->
            val frame = idx / 2
            val freq = if (idx % 2 == 0) 330.0 else 550.0
            (0.5 * sin(2.0 * PI * freq * frame / 44_100.0)).toFloat()
        }

        // Identity model: outputTensor = inputTensor
        val separator = MdxChunkedSeparator(spec) { input, output ->
            System.arraycopy(input, 0, output, 0, input.size)
        }
        val collected = FloatArray(totalFrames * 2)
        var cursor = 0
        separator.separate(
            totalFrames = totalFrames,
            readSourceFrames = { startFrame, count, dst ->
                System.arraycopy(source, startFrame * 2, dst, 0, count * 2)
            },
            onVocalFramesReady = { interleaved, count ->
                System.arraycopy(interleaved, 0, collected, cursor * 2, count * 2)
                cursor += count
            },
        )
        assertEquals(totalFrames, cursor)

        var maxErr = 0f
        for (f in 200 until (totalFrames - 200)) {
            maxErr = maxOf(
                maxErr,
                abs(collected[f * 2] - source[f * 2]),
                abs(collected[f * 2 + 1] - source[f * 2 + 1]),
            )
        }
        assertTrue("Multi-chunk overlap-add error $maxErr too large", maxErr < 2e-3f)
    }

    @Test
    fun stemFileFormatAndLiveMixerSupportSeekableAccompanimentSubtractionAndBitExactBypass() {
        val tempFile = File.createTempFile("mica-vstem-test", VocalStemFileFormat.FILE_EXTENSION)
        try {
            val frames = 1_024
            val vocal = FloatArray(frames * 2)
            for (i in 0 until frames) {
                vocal[i * 2] = 0.25f
                vocal[i * 2 + 1] = -0.25f
            }
            VocalStemFileFormat.Writer(tempFile, 44_100, 2).use { writer ->
                writer.writeFloatFrames(vocal, frames)
                val header = writer.finish()
                assertEquals(frames.toLong(), header.totalFrames)
            }

            // Build original stereo float PCM: L = 0.75, R = 0.25 (so accompaniment = orig - vocal = 0.50, 0.50)
            val testFrames = 128
            val srcBytes = ByteArray(testFrames * 2 * Float.SIZE_BYTES)
            val srcBuf = ByteBuffer.wrap(srcBytes).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until testFrames) {
                srcBuf.putFloat(0.75f)
                srcBuf.putFloat(0.25f)
            }
            srcBuf.rewind()
            val dstBuf = ByteBuffer.allocate(srcBytes.size).order(ByteOrder.LITTLE_ENDIAN)

            val mixer = VocalStemLiveMixer()
            mixer.bindStem("song-1", tempFile)

            // 1. Default disabled -> returns false (bit-exact passthrough)
            assertFalse(
                mixer.processBuffer(
                    source = srcBuf,
                    destination = dstBuf,
                    androidEncoding = AudioFormat.ENCODING_PCM_FLOAT,
                    sampleRateHz = 44_100,
                    channelCount = 2,
                    mediaPositionUs = 5_000L,
                ),
            )

            // 2. Enabled with 0% vocal, 100% accompaniment -> outputs orig - vocal = (0.50, 0.50)
            mixer.updateSettings(
                VocalSeparationSettings(enabled = true, vocalGainPercent = 0, accompanimentGainPercent = 100),
            )
            assertTrue(
                mixer.processBuffer(
                    source = srcBuf,
                    destination = dstBuf,
                    androidEncoding = AudioFormat.ENCODING_PCM_FLOAT,
                    sampleRateHz = 44_100,
                    channelCount = 2,
                    mediaPositionUs = 5_000L,
                ),
            )
            val outL = dstBuf.float
            val outR = dstBuf.float
            assertEquals(0.50f, outL, 1e-3f)
            assertEquals(0.50f, outR, 1e-3f)

            // 3. Vocals only (100% vocal, 0% accompaniment) -> outputs vocal = (0.25, -0.25)
            mixer.resetSmoothing()
            mixer.updateSettings(
                VocalSeparationSettings(enabled = true, vocalGainPercent = 100, accompanimentGainPercent = 0),
            )
            srcBuf.rewind()
            assertTrue(
                mixer.processBuffer(
                    source = srcBuf,
                    destination = dstBuf,
                    androidEncoding = AudioFormat.ENCODING_PCM_FLOAT,
                    sampleRateHz = 44_100,
                    channelCount = 2,
                    mediaPositionUs = 5_000L,
                ),
            )
            assertEquals(0.25f, dstBuf.float, 1e-3f)
            assertEquals(-0.25f, dstBuf.float, 1e-3f)

            // 4. Neutral gains (100% / 100%) -> returns false (bit-exact passthrough)
            mixer.updateSettings(
                VocalSeparationSettings(enabled = true, vocalGainPercent = 100, accompanimentGainPercent = 100),
            )
            srcBuf.rewind()
            assertFalse(
                mixer.processBuffer(
                    source = srcBuf,
                    destination = dstBuf,
                    androidEncoding = AudioFormat.ENCODING_PCM_FLOAT,
                    sampleRateHz = 44_100,
                    channelCount = 2,
                    mediaPositionUs = 5_000L,
                ),
            )

            mixer.clearActiveStem()
        } finally {
            tempFile.delete()
        }
    }
}
