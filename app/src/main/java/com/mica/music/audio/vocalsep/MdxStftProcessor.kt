package com.mica.music.audio.vocalsep

import java.util.Arrays
import kotlin.math.PI
import kotlin.math.cos

/**
 * Stereo STFT / iSTFT and chunked overlap-add processor matching the UVR MDX-Net tensor contract.
 *
 * Tensor layout: `[1, 4, dimF, dimT]` flattened in row-major order:
 * - plane 0: Left real
 * - plane 1: Left imag
 * - plane 2: Right real
 * - plane 3: Right imag
 *
 * Uses periodic Hann window (`0.5 * (1 - cos(2*pi*n / nFft))`), `center = true` reflect padding,
 * and COLA window-squared normalization on inverse STFT.
 */
class MdxStftProcessor(
    val spec: MdxNetModelSpec,
) {
    val nFft: Int = spec.nFft
    val hopLength: Int = spec.hopLength
    val dimF: Int = spec.dimF
    val dimT: Int = spec.dimT
    val chunkSamples: Int = spec.chunkSamples
    val tensorElementCount: Int = 4 * dimF * dimT

    private val halfFft: Int = nFft / 2
    private val paddedLength: Int = chunkSamples + nFft
    private val fft = MixedRadixFft(nFft)
    private val window = FloatArray(nFft) { n ->
        (0.5 * (1.0 - cos(2.0 * PI * n / nFft))).toFloat()
    }
    private val windowSquared = FloatArray(nFft) { n -> window[n] * window[n] }

    // Reusable per-instance scratch arrays (single-threaded worker owns one processor instance)
    private val paddedLeft = FloatArray(paddedLength)
    private val paddedRight = FloatArray(paddedLength)
    private val frameRe = FloatArray(nFft)
    private val frameIm = FloatArray(nFft)
    private val normBuffer = FloatArray(paddedLength)

    init {
        require(dimF in 1..(nFft / 2 + 1)) { "dimF=$dimF exceeds nFft/2+1=${nFft / 2 + 1}" }
        require(dimT >= 2) { "dimT must be >= 2, got $dimT" }
    }

    /**
     * Computes stereo STFT of [interleavedStereo] (length >= `chunkSamples * 2`) into [outTensor]
     * (length >= `4 * dimF * dimT`).
     */
    fun stft(interleavedStereo: FloatArray, outTensor: FloatArray) {
        require(interleavedStereo.size >= chunkSamples * 2)
        require(outTensor.size >= tensorElementCount)

        deinterleaveAndReflectPad(interleavedStereo, paddedLeft, paddedRight)

        val planeStride = dimF * dimT
        val planeLRe = 0
        val planeLIm = planeStride
        val planeRRe = planeStride * 2
        val planeRIm = planeStride * 3

        for (t in 0 until dimT) {
            val start = t * hopLength

            // Left channel
            for (n in 0 until nFft) {
                frameRe[n] = paddedLeft[start + n] * window[n]
                frameIm[n] = 0f
            }
            fft.forward(frameRe, frameIm)
            for (f in 0 until dimF) {
                val idx = f * dimT + t
                outTensor[planeLRe + idx] = frameRe[f]
                outTensor[planeLIm + idx] = frameIm[f]
            }

            // Right channel
            for (n in 0 until nFft) {
                frameRe[n] = paddedRight[start + n] * window[n]
                frameIm[n] = 0f
            }
            fft.forward(frameRe, frameIm)
            for (f in 0 until dimF) {
                val idx = f * dimT + t
                outTensor[planeRRe + idx] = frameRe[f]
                outTensor[planeRIm + idx] = frameIm[f]
            }
        }
    }

    /**
     * Reconstructs stereo interleaved PCM of length `chunkSamples * 2` from [inTensor]
     * (`[1, 4, dimF, dimT]`) into [outInterleavedStereo].
     */
    fun istft(inTensor: FloatArray, outInterleavedStereo: FloatArray) {
        require(inTensor.size >= tensorElementCount)
        require(outInterleavedStereo.size >= chunkSamples * 2)

        Arrays.fill(paddedLeft, 0f)
        Arrays.fill(paddedRight, 0f)
        Arrays.fill(normBuffer, 0f)

        val planeStride = dimF * dimT
        val planeLRe = 0
        val planeLIm = planeStride
        val planeRRe = planeStride * 2
        val planeRIm = planeStride * 3
        val nyquistBin = nFft / 2

        for (t in 0 until dimT) {
            val start = t * hopLength

            // Left channel Hermitian-symmetric spectrum
            reconstructHalfSpectrum(inTensor, planeLRe, planeLIm, t, nyquistBin)
            fft.inverse(frameRe, frameIm)
            for (n in 0 until nFft) {
                val dst = start + n
                paddedLeft[dst] += frameRe[n] * window[n]
                normBuffer[dst] += windowSquared[n]
            }

            // Right channel Hermitian-symmetric spectrum
            reconstructHalfSpectrum(inTensor, planeRRe, planeRIm, t, nyquistBin)
            fft.inverse(frameRe, frameIm)
            for (n in 0 until nFft) {
                paddedRight[start + n] += frameRe[n] * window[n]
            }
        }

        for (i in 0 until chunkSamples) {
            val src = halfFft + i
            val denom = normBuffer[src]
            val inv = if (denom > 1e-8f) 1f / denom else 0f
            outInterleavedStereo[i * 2] = paddedLeft[src] * inv
            outInterleavedStereo[i * 2 + 1] = paddedRight[src] * inv
        }
    }

    private fun reconstructHalfSpectrum(
        tensor: FloatArray,
        planeRe: Int,
        planeIm: Int,
        t: Int,
        nyquistBin: Int,
    ) {
        Arrays.fill(frameRe, 0f)
        Arrays.fill(frameIm, 0f)
        for (f in 0 until dimF) {
            val idx = f * dimT + t
            val re = tensor[planeRe + idx]
            val im = tensor[planeIm + idx]
            frameRe[f] = re
            frameIm[f] = im
            if (f in 1 until nyquistBin) {
                val mirror = nFft - f
                frameRe[mirror] = re
                frameIm[mirror] = -im
            }
        }
        // DC and Nyquist bins of real signals have zero imaginary component.
        frameIm[0] = 0f
        if (nyquistBin < dimF) {
            frameIm[nyquistBin] = 0f
        }
    }

    private fun deinterleaveAndReflectPad(
        interleavedStereo: FloatArray,
        dstLeft: FloatArray,
        dstRight: FloatArray,
    ) {
        val pad = halfFft
        for (i in 0 until chunkSamples) {
            dstLeft[pad + i] = interleavedStereo[i * 2]
            dstRight[pad + i] = interleavedStereo[i * 2 + 1]
        }
        // Reflect padding matching torch.stft(..., center=True, pad_mode="reflect")
        for (i in 0 until pad) {
            val leftMirror = (pad - i).coerceIn(0, chunkSamples - 1)
            dstLeft[i] = dstLeft[pad + leftMirror]
            dstRight[i] = dstRight[pad + leftMirror]

            val rightMirror = (chunkSamples - 2 - i).coerceIn(0, chunkSamples - 1)
            dstLeft[pad + chunkSamples + i] = dstLeft[pad + rightMirror]
            dstRight[pad + chunkSamples + i] = dstRight[pad + rightMirror]
        }
    }
}

/**
 * Separates an entire stereo 44.1 kHz track in bounded chunks using [MdxStftProcessor],
 * applying edge trim, overlap-add crossfading, compensation, and stem polarity (`outputIsVocals`).
 *
 * Emits completed vocal frames progressively to [onVocalFramesReady] so callers can stream
 * straight to disk without holding the entire song's float PCM in RAM.
 */
class MdxChunkedSeparator(
    val spec: MdxNetModelSpec,
    private val runInference: (inputTensor: FloatArray, outputTensor: FloatArray) -> Unit,
) {
    data class ChunkMetrics(
        val chunkIndex: Int,
        val totalChunks: Int,
        val stftMs: Long,
        val inferMs: Long,
        val istftMs: Long,
    )

    private val stft = MdxStftProcessor(spec)
    private val chunkSamples = spec.chunkSamples
    private val edgeTrim = spec.edgeTrimSamples
    private val usefulSamples = spec.usefulChunkSamples
    private val stepSamples = spec.chunkStepSamples
    private val overlapSamples = (usefulSamples - stepSamples).coerceAtLeast(0)

    private val chunkInput = FloatArray(chunkSamples * 2)
    private val chunkOutput = FloatArray(chunkSamples * 2)
    private val inputTensor = FloatArray(stft.tensorElementCount)
    private val outputTensor = FloatArray(stft.tensorElementCount)

    /**
     * Runs chunked separation over [totalFrames] stereo frames accessed via [readSourceFrames].
     *
     * [readSourceFrames]`(startFrame, count, dstInterleaved)` fills `dstInterleaved[0 until count*2]`
     * with source frames `[startFrame, startFrame + count)` (zero-padded outside `[0, totalFrames)`).
     */
    fun separate(
        totalFrames: Int,
        readSourceFrames: (startFrame: Int, frameCount: Int, dstInterleaved: FloatArray) -> Unit,
        onVocalFramesReady: (interleavedVocal: FloatArray, frameCount: Int) -> Unit,
        onChunkComplete: (ChunkMetrics) -> Unit = {},
        isCancelled: () -> Boolean = { false },
    ) {
        if (totalFrames <= 0) return

        val totalChunks = ((totalFrames - 1) / stepSamples) + 1
        // Overlap tail carried from the previous chunk's useful region
        val prevOverlapTail = FloatArray(overlapSamples * 2)
        val emitBuffer = FloatArray(usefulSamples * 2)
        var emittedFrames = 0

        for (chunkIdx in 0 until totalChunks) {
            if (isCancelled()) return

            val usefulStart = chunkIdx * stepSamples
            val rawStart = usefulStart - edgeTrim

            // Read chunk with edge context (zero-padded before 0 or after totalFrames)
            Arrays.fill(chunkInput, 0f)
            val validStart = rawStart.coerceAtLeast(0)
            val validEnd = (rawStart + chunkSamples).coerceAtMost(totalFrames)
            if (validEnd > validStart) {
                val dstOffsetFrames = validStart - rawStart
                val readCount = validEnd - validStart
                if (dstOffsetFrames == 0) {
                    readSourceFrames(validStart, readCount, chunkInput)
                } else {
                    val temp = FloatArray(readCount * 2)
                    readSourceFrames(validStart, readCount, temp)
                    System.arraycopy(temp, 0, chunkInput, dstOffsetFrames * 2, readCount * 2)
                }
            }

            val t0 = System.nanoTime()
            stft.stft(chunkInput, inputTensor)
            val t1 = System.nanoTime()
            runInference(inputTensor, outputTensor)
            val t2 = System.nanoTime()
            stft.istft(outputTensor, chunkOutput)
            val t3 = System.nanoTime()

            // Apply model compensation and normalize to vocal stem regardless of model polarity
            val comp = spec.compensation
            val usefulBase = edgeTrim * 2
            val isFirst = chunkIdx == 0
            val isLast = chunkIdx == totalChunks - 1

            for (i in 0 until usefulSamples) {
                val idx = usefulBase + i * 2
                var vL = chunkOutput[idx] * comp
                var vR = chunkOutput[idx + 1] * comp
                if (!spec.outputIsVocals) {
                    // Model predicts instrumental; vocal = mixture - instrumental
                    vL = chunkInput[idx] - vL
                    vR = chunkInput[idx + 1] - vR
                }
                if (!isFirst && i < overlapSamples) {
                    val w = (i + 1).toFloat() / (overlapSamples + 1).toFloat()
                    val invW = 1f - w
                    emitBuffer[i * 2] = prevOverlapTail[i * 2] * invW + vL * w
                    emitBuffer[i * 2 + 1] = prevOverlapTail[i * 2 + 1] * invW + vR * w
                } else {
                    emitBuffer[i * 2] = vL
                    emitBuffer[i * 2 + 1] = vR
                }
            }

            // Save trailing overlap for next chunk, emit committed prefix immediately
            val framesToEmit = if (isLast) {
                (totalFrames - emittedFrames).coerceIn(0, usefulSamples)
            } else {
                stepSamples.coerceAtMost(totalFrames - emittedFrames)
            }

            if (!isLast && overlapSamples > 0) {
                System.arraycopy(
                    emitBuffer,
                    stepSamples * 2,
                    prevOverlapTail,
                    0,
                    overlapSamples * 2,
                )
            }

            if (framesToEmit > 0) {
                onVocalFramesReady(emitBuffer, framesToEmit)
                emittedFrames += framesToEmit
            }

            onChunkComplete(
                ChunkMetrics(
                    chunkIndex = chunkIdx,
                    totalChunks = totalChunks,
                    stftMs = (t1 - t0) / 1_000_000L,
                    inferMs = (t2 - t1) / 1_000_000L,
                    istftMs = (t3 - t2) / 1_000_000L,
                ),
            )
        }
    }
}

/**
 * Simple streaming linear stereo resampler for normalizing arbitrary track sample rates
 * (e.g. 48 / 88.2 / 96 / 192 kHz) to the model's 44.1 kHz input grid without phase drift.
 */
class StreamingStereoResampler(
    private val inputSampleRate: Int,
    private val outputSampleRate: Int,
) {
    private val ratio: Double = inputSampleRate.toDouble() / outputSampleRate.toDouble()
    private var nextInputPos: Double = 0.0
    private var consumedInputFrames: Long = 0L
    private var lastL = 0f
    private var lastR = 0f
    private var hasPrev = false

    fun process(
        interleavedStereo: FloatArray,
        inputFrameCount: Int,
        onOutput: (FloatArray, Int) -> Unit,
    ) {
        if (inputFrameCount <= 0) return
        if (inputSampleRate == outputSampleRate) {
            onOutput(interleavedStereo, inputFrameCount)
            return
        }

        val estimatedOut = ((inputFrameCount / ratio).toInt() + 4).coerceAtLeast(16)
        val out = FloatArray(estimatedOut * 2)
        var outFrames = 0
        val blockEndGlobal = consumedInputFrames + inputFrameCount

        while (nextInputPos < blockEndGlobal - 1.0) {
            val localPos = nextInputPos - consumedInputFrames
            val idx0 = kotlin.math.floor(localPos).toInt()
            val frac = (localPos - idx0).toFloat()
            val idx1 = idx0 + 1

            val l0: Float
            val r0: Float
            if (idx0 < 0 && hasPrev) {
                l0 = lastL
                r0 = lastR
            } else {
                val safe0 = idx0.coerceIn(0, inputFrameCount - 1)
                l0 = interleavedStereo[safe0 * 2]
                r0 = interleavedStereo[safe0 * 2 + 1]
            }
            val safe1 = idx1.coerceIn(0, inputFrameCount - 1)
            val l1 = interleavedStereo[safe1 * 2]
            val r1 = interleavedStereo[safe1 * 2 + 1]

            if (outFrames * 2 + 1 >= out.size) {
                onOutput(out, outFrames)
                outFrames = 0
            }
            out[outFrames * 2] = l0 + (l1 - l0) * frac
            out[outFrames * 2 + 1] = r0 + (r1 - r0) * frac
            outFrames++
            nextInputPos += ratio
        }

        if (outFrames > 0) {
            onOutput(out, outFrames)
        }

        lastL = interleavedStereo[(inputFrameCount - 1) * 2]
        lastR = interleavedStereo[(inputFrameCount - 1) * 2 + 1]
        hasPrev = true
        consumedInputFrames = blockEndGlobal
    }
}
