package com.mica.music.audio.vocalsep

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Pure-Kotlin mixed-radix Cooley-Tukey FFT supporting sizes factorizable into primes `{2, 3, 5}`.
 *
 * Covers every common audio STFT size used by MDX-Net and RoFormer models:
 * - `2048 = 2^11`, `4096 = 2^12`, `8192 = 2^13`, `16384 = 2^14`
 * - `6144 = 3 * 2^11` (`UVR_MDXNET_9482`)
 * - `7680 = 3 * 5 * 2^9` (`UVR-MDX-NET-Voc_FT`)
 *
 * Reusable across frames without per-frame heap allocations.
 */
class MixedRadixFft(val size: Int) {

    private val radices: IntArray
    private val scratchRe = FloatArray(size)
    private val scratchIm = FloatArray(size)
    private val twiddleCos: FloatArray
    private val twiddleSin: FloatArray
    private val stageOffsets: IntArray

    init {
        require(size > 0 && isSupportedSize(size)) {
            "Unsupported FFT size $size; size must factor completely into {2, 3, 5}."
        }
        radices = factorize(size)
        stageOffsets = IntArray(radices.size)
        var totalTwiddles = 0
        var subLen = 1
        for (stage in radices.indices) {
            val r = radices[stage]
            stageOffsets[stage] = totalTwiddles
            if (subLen > 1) {
                totalTwiddles += (r - 1) * subLen
            }
            subLen *= r
        }
        twiddleCos = FloatArray(totalTwiddles)
        twiddleSin = FloatArray(totalTwiddles)
        subLen = 1
        var cursor = 0
        for (stage in radices.indices) {
            val r = radices[stage]
            val groupLen = subLen * r
            if (subLen > 1) {
                val baseAngle = -2.0 * PI / groupLen
                for (k in 0 until subLen) {
                    for (j in 1 until r) {
                        val angle = baseAngle * k * j
                        twiddleCos[cursor] = cos(angle).toFloat()
                        twiddleSin[cursor] = sin(angle).toFloat()
                        cursor++
                    }
                }
            }
            subLen = groupLen
        }
    }

    /** In-place unnormalized forward DFT: `X[k] = sum_n x[n] * exp(-i 2pi k n / N)`. */
    fun forward(re: FloatArray, im: FloatArray) {
        require(re.size >= size && im.size >= size)
        transform(re, im, inverse = false)
    }

    /** In-place normalized inverse DFT: `x[n] = (1/N) sum_k X[k] * exp(+i 2pi k n / N)`. */
    fun inverse(re: FloatArray, im: FloatArray) {
        require(re.size >= size && im.size >= size)
        // Conjugate -> forward -> conjugate -> divide by N
        for (i in 0 until size) {
            im[i] = -im[i]
        }
        transform(re, im, inverse = true)
        val invN = 1f / size.toFloat()
        for (i in 0 until size) {
            re[i] *= invN
            im[i] = -im[i] * invN
        }
    }

    private fun transform(re: FloatArray, im: FloatArray, inverse: Boolean) {
        // Stockham auto-sort mixed-radix FFT: ping-pong between (re, im) and (scratchRe, scratchIm)
        var inRe = re
        var inIm = im
        var outRe = scratchRe
        var outIm = scratchIm

        var m = 1 // sub-DFT length completed so far
        for (stage in radices.indices) {
            val r = radices[stage]
            val q = size / (r * m) // number of groups remaining
            val twOffset = stageOffsets[stage]

            when (r) {
                2 -> stockhamRadix2(inRe, inIm, outRe, outIm, m, q, twOffset)
                3 -> stockhamRadix3(inRe, inIm, outRe, outIm, m, q, twOffset)
                4 -> stockhamRadix4(inRe, inIm, outRe, outIm, m, q, twOffset)
                5 -> stockhamRadix5(inRe, inIm, outRe, outIm, m, q, twOffset)
                else -> error("Unexpected radix $r")
            }

            m *= r
            val tmpRe = inRe
            inRe = outRe
            outRe = tmpRe
            val tmpIm = inIm
            inIm = outIm
            outIm = tmpIm
        }

        if (inRe !== re) {
            System.arraycopy(inRe, 0, re, 0, size)
            System.arraycopy(inIm, 0, im, 0, size)
        }
        // Keep parameter referenced for clarity
        if (inverse) Unit
    }

    private fun stockhamRadix2(
        inRe: FloatArray,
        inIm: FloatArray,
        outRe: FloatArray,
        outIm: FloatArray,
        m: Int,
        q: Int,
        twOffset: Int,
    ) {
        val halfN = q * m
        if (m == 1) {
            for (p in 0 until q) {
                val aRe = inRe[p]
                val aIm = inIm[p]
                val bRe = inRe[p + q]
                val bIm = inIm[p + q]
                val dst = p * 2
                outRe[dst] = aRe + bRe
                outIm[dst] = aIm + bIm
                outRe[dst + 1] = aRe - bRe
                outIm[dst + 1] = aIm - bIm
            }
            return
        }
        for (k in 0 until m) {
            val wRe = twiddleCos[twOffset + k]
            val wIm = twiddleSin[twOffset + k]
            for (p in 0 until q) {
                val idx0 = p * m + k
                val idx1 = idx0 + halfN
                val aRe = inRe[idx0]
                val aIm = inIm[idx0]
                val rawBRe = inRe[idx1]
                val rawBIm = inIm[idx1]
                val bRe = rawBRe * wRe - rawBIm * wIm
                val bIm = rawBRe * wIm + rawBIm * wRe
                val dst0 = (p * 2) * m + k
                val dst1 = dst0 + m
                outRe[dst0] = aRe + bRe
                outIm[dst0] = aIm + bIm
                outRe[dst1] = aRe - bRe
                outIm[dst1] = aIm - bIm
            }
        }
    }

    private fun stockhamRadix4(
        inRe: FloatArray,
        inIm: FloatArray,
        outRe: FloatArray,
        outIm: FloatArray,
        m: Int,
        q: Int,
        twOffset: Int,
    ) {
        val stride = q * m
        for (k in 0 until m) {
            val w1Re: Float
            val w1Im: Float
            val w2Re: Float
            val w2Im: Float
            val w3Re: Float
            val w3Im: Float
            if (m == 1) {
                w1Re = 1f; w1Im = 0f
                w2Re = 1f; w2Im = 0f
                w3Re = 1f; w3Im = 0f
            } else {
                val base = twOffset + k * 3
                w1Re = twiddleCos[base]; w1Im = twiddleSin[base]
                w2Re = twiddleCos[base + 1]; w2Im = twiddleSin[base + 1]
                w3Re = twiddleCos[base + 2]; w3Im = twiddleSin[base + 2]
            }
            for (p in 0 until q) {
                val i0 = p * m + k
                val i1 = i0 + stride
                val i2 = i1 + stride
                val i3 = i2 + stride

                val x0Re = inRe[i0]; val x0Im = inIm[i0]
                val r1Re = inRe[i1]; val r1Im = inIm[i1]
                val r2Re = inRe[i2]; val r2Im = inIm[i2]
                val r3Re = inRe[i3]; val r3Im = inIm[i3]

                val x1Re = r1Re * w1Re - r1Im * w1Im
                val x1Im = r1Re * w1Im + r1Im * w1Re
                val x2Re = r2Re * w2Re - r2Im * w2Im
                val x2Im = r2Re * w2Im + r2Im * w2Re
                val x3Re = r3Re * w3Re - r3Im * w3Im
                val x3Im = r3Re * w3Im + r3Im * w3Re

                val t0Re = x0Re + x2Re; val t0Im = x0Im + x2Im
                val t1Re = x0Re - x2Re; val t1Im = x0Im - x2Im
                val t2Re = x1Re + x3Re; val t2Im = x1Im + x3Im
                val t3Re = x1Re - x3Re; val t3Im = x1Im - x3Im

                val d0 = (p * 4) * m + k
                val d1 = d0 + m
                val d2 = d1 + m
                val d3 = d2 + m

                // For forward DFT: -i * t3 = (t3Im, -t3Re)
                outRe[d0] = t0Re + t2Re; outIm[d0] = t0Im + t2Im
                outRe[d1] = t1Re + t3Im; outIm[d1] = t1Im - t3Re
                outRe[d2] = t0Re - t2Re; outIm[d2] = t0Im - t2Im
                outRe[d3] = t1Re - t3Im; outIm[d3] = t1Im + t3Re
            }
        }
    }

    private fun stockhamRadix3(
        inRe: FloatArray,
        inIm: FloatArray,
        outRe: FloatArray,
        outIm: FloatArray,
        m: Int,
        q: Int,
        twOffset: Int,
    ) {
        val stride = q * m
        for (k in 0 until m) {
            val w1Re: Float
            val w1Im: Float
            val w2Re: Float
            val w2Im: Float
            if (m == 1) {
                w1Re = 1f; w1Im = 0f
                w2Re = 1f; w2Im = 0f
            } else {
                val base = twOffset + k * 2
                w1Re = twiddleCos[base]; w1Im = twiddleSin[base]
                w2Re = twiddleCos[base + 1]; w2Im = twiddleSin[base + 1]
            }
            for (p in 0 until q) {
                val i0 = p * m + k
                val i1 = i0 + stride
                val i2 = i1 + stride

                val x0Re = inRe[i0]; val x0Im = inIm[i0]
                val r1Re = inRe[i1]; val r1Im = inIm[i1]
                val r2Re = inRe[i2]; val r2Im = inIm[i2]

                val x1Re = r1Re * w1Re - r1Im * w1Im
                val x1Im = r1Re * w1Im + r1Im * w1Re
                val x2Re = r2Re * w2Re - r2Im * w2Im
                val x2Im = r2Re * w2Im + r2Im * w2Re

                val sRe = x1Re + x2Re; val sIm = x1Im + x2Im
                val dRe = x1Re - x2Re; val dIm = x1Im - x2Im

                val mRe = x0Re - 0.5f * sRe
                val mIm = x0Im - 0.5f * sIm
                val nRe = SIN_60 * dIm // -i * (-sin60) * d -> +sin60 * dIm, -sin60 * dRe
                val nIm = -SIN_60 * dRe

                val d0 = (p * 3) * m + k
                outRe[d0] = x0Re + sRe; outIm[d0] = x0Im + sIm
                outRe[d0 + m] = mRe + nRe; outIm[d0 + m] = mIm + nIm
                outRe[d0 + 2 * m] = mRe - nRe; outIm[d0 + 2 * m] = mIm - nIm
            }
        }
    }

    private fun stockhamRadix5(
        inRe: FloatArray,
        inIm: FloatArray,
        outRe: FloatArray,
        outIm: FloatArray,
        m: Int,
        q: Int,
        twOffset: Int,
    ) {
        val stride = q * m
        for (k in 0 until m) {
            val w1Re: Float; val w1Im: Float
            val w2Re: Float; val w2Im: Float
            val w3Re: Float; val w3Im: Float
            val w4Re: Float; val w4Im: Float
            if (m == 1) {
                w1Re = 1f; w1Im = 0f
                w2Re = 1f; w2Im = 0f
                w3Re = 1f; w3Im = 0f
                w4Re = 1f; w4Im = 0f
            } else {
                val base = twOffset + k * 4
                w1Re = twiddleCos[base]; w1Im = twiddleSin[base]
                w2Re = twiddleCos[base + 1]; w2Im = twiddleSin[base + 1]
                w3Re = twiddleCos[base + 2]; w3Im = twiddleSin[base + 2]
                w4Re = twiddleCos[base + 3]; w4Im = twiddleSin[base + 3]
            }
            for (p in 0 until q) {
                val i0 = p * m + k
                val i1 = i0 + stride
                val i2 = i1 + stride
                val i3 = i2 + stride
                val i4 = i3 + stride

                val x0Re = inRe[i0]; val x0Im = inIm[i0]
                val r1Re = inRe[i1]; val r1Im = inIm[i1]
                val r2Re = inRe[i2]; val r2Im = inIm[i2]
                val r3Re = inRe[i3]; val r3Im = inIm[i3]
                val r4Re = inRe[i4]; val r4Im = inIm[i4]

                val x1Re = r1Re * w1Re - r1Im * w1Im; val x1Im = r1Re * w1Im + r1Im * w1Re
                val x2Re = r2Re * w2Re - r2Im * w2Im; val x2Im = r2Re * w2Im + r2Im * w2Re
                val x3Re = r3Re * w3Re - r3Im * w3Im; val x3Im = r3Re * w3Im + r3Im * w3Re
                val x4Re = r4Re * w4Re - r4Im * w4Im; val x4Im = r4Re * w4Im + r4Im * w4Re

                val t1Re = x1Re + x4Re; val t1Im = x1Im + x4Im
                val t2Re = x2Re + x3Re; val t2Im = x2Im + x3Im
                val t3Re = x1Re - x4Re; val t3Im = x1Im - x4Im
                val t4Re = x2Re - x3Re; val t4Im = x2Im - x3Im

                val d0 = (p * 5) * m + k
                outRe[d0] = x0Re + t1Re + t2Re
                outIm[d0] = x0Im + t1Im + t2Im

                val m1Re = x0Re + COS_72 * t1Re + COS_144 * t2Re
                val m1Im = x0Im + COS_72 * t1Im + COS_144 * t2Im
                val m2Re = x0Re + COS_144 * t1Re + COS_72 * t2Re
                val m2Im = x0Im + COS_144 * t1Im + COS_72 * t2Im

                val s1Re = SIN_72 * t3Im + SIN_144 * t4Im
                val s1Im = -(SIN_72 * t3Re + SIN_144 * t4Re)
                val s2Re = SIN_144 * t3Im - SIN_72 * t4Im
                val s2Im = -(SIN_144 * t3Re - SIN_72 * t4Re)

                outRe[d0 + m] = m1Re + s1Re; outIm[d0 + m] = m1Im + s1Im
                outRe[d0 + 4 * m] = m1Re - s1Re; outIm[d0 + 4 * m] = m1Im - s1Im
                outRe[d0 + 2 * m] = m2Re + s2Re; outIm[d0 + 2 * m] = m2Im + s2Im
                outRe[d0 + 3 * m] = m2Re - s2Re; outIm[d0 + 3 * m] = m2Im - s2Im
            }
        }
    }

    companion object {
        private const val SIN_60 = 0.8660254037844386f
        private const val COS_72 = 0.30901699437494745f
        private const val SIN_72 = 0.9510565162951535f
        private const val COS_144 = -0.8090169943749473f
        private const val SIN_144 = 0.5877852522924732f

        fun isSupportedSize(n: Int): Boolean {
            if (n <= 0) return false
            var rem = n
            while (rem % 2 == 0) rem /= 2
            while (rem % 3 == 0) rem /= 3
            while (rem % 5 == 0) rem /= 5
            return rem == 1
        }

        private fun factorize(n: Int): IntArray {
            val list = ArrayList<Int>(16)
            var rem = n
            while (rem % 4 == 0) {
                list += 4
                rem /= 4
            }
            while (rem % 2 == 0) {
                list += 2
                rem /= 2
            }
            while (rem % 3 == 0) {
                list += 3
                rem /= 3
            }
            while (rem % 5 == 0) {
                list += 5
                rem /= 5
            }
            check(rem == 1) { "Failed to factorize $n" }
            return list.toIntArray()
        }
    }
}
