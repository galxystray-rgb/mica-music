package com.mica.music.audio.vocalsep

import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

/**
 * Compact, O(1) random-access binary format for cached separated vocal stems (`.mica-vstem`).
 *
 * Layout (little-endian):
 * - `[0..3]`   Magic `"MVST"`
 * - `[4..7]`   Format version (`1`)
 * - `[8..11]`  Sample rate Hz (e.g. `44100`)
 * - `[12..15]` Channel count (e.g. `2`)
 * - `[16..23]` Total frames (`Long`)
 * - `[24..27]` Encoding (`1` = 16-bit signed PCM LE)
 * - `[28..31]` Reserved (`0`)
 * - `[32..]`   Interleaved signed 16-bit little-endian PCM frames
 *
 * Storing 16-bit stereo @ 44.1 kHz keeps cache footprint bounded (~10.5 MB/min, ~37 MB per 3.5-min
 * song) while enabling instant seek with ~64 KB heap overhead on 8 GB devices.
 */
object VocalStemFileFormat {
    const val MAGIC: Int = 0x5453564D // "MVST" in LE
    const val VERSION: Int = 1
    const val HEADER_BYTES: Int = 32
    const val ENCODING_PCM_16: Int = 1
    const val FILE_EXTENSION: String = ".mica-vstem"

    data class Header(
        val sampleRateHz: Int,
        val channelCount: Int,
        val totalFrames: Long,
        val encoding: Int = ENCODING_PCM_16,
    ) {
        val bytesPerFrame: Int get() = channelCount * 2
        val expectedFileBytes: Long get() = HEADER_BYTES.toLong() + totalFrames * bytesPerFrame
    }

    class Writer(
        private val file: File,
        private val sampleRateHz: Int,
        private val channelCount: Int = 2,
    ) : Closeable {
        private val raf = RandomAccessFile(file, "rw")
        private var totalFrames: Long = 0L
        private var byteScratch = ByteArray(0)
        private var closed = false

        init {
            raf.setLength(0L)
            writeHeader(0L)
        }

        fun writeFloatFrames(interleavedFloat: FloatArray, frameCount: Int) {
            if (frameCount <= 0) return
            val sampleCount = frameCount * channelCount
            val neededBytes = sampleCount * 2
            if (byteScratch.size < neededBytes) {
                byteScratch = ByteArray(neededBytes)
            }
            var dst = 0
            for (i in 0 until sampleCount) {
                val clamped = interleavedFloat[i].coerceIn(-1f, 1f)
                val pcm16 = (clamped * 32767f).roundToInt().coerceIn(-32768, 32767)
                byteScratch[dst++] = (pcm16 and 0xFF).toByte()
                byteScratch[dst++] = ((pcm16 ushr 8) and 0xFF).toByte()
            }
            raf.write(byteScratch, 0, neededBytes)
            totalFrames += frameCount
        }

        fun finish(): Header {
            raf.seek(0L)
            writeHeader(totalFrames)
            raf.fd.sync()
            return Header(
                sampleRateHz = sampleRateHz,
                channelCount = channelCount,
                totalFrames = totalFrames,
            )
        }

        private fun writeHeader(frames: Long) {
            val buf = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            buf.putInt(MAGIC)
            buf.putInt(VERSION)
            buf.putInt(sampleRateHz)
            buf.putInt(channelCount)
            buf.putLong(frames)
            buf.putInt(ENCODING_PCM_16)
            buf.putInt(0)
            raf.write(buf.array())
        }

        override fun close() {
            if (closed) return
            closed = true
            runCatching { raf.close() }
        }
    }

    class Reader private constructor(
        private val raf: RandomAccessFile,
        val header: Header,
    ) : Closeable {
        private var byteScratch = ByteArray(0)
        @Volatile
        private var closed = false

        /**
         * Reads up to [frameCount] stereo float frames starting at [startFrame] into
         * [outInterleavedFloat]. Out-of-range frames are zero-filled. Returns frames read from file.
         */
        @Synchronized
        fun readFloatFrames(
            startFrame: Long,
            frameCount: Int,
            outInterleavedFloat: FloatArray,
        ): Int {
            if (closed || frameCount <= 0) return 0
            val channels = header.channelCount
            val sampleCount = frameCount * channels
            require(outInterleavedFloat.size >= sampleCount)

            if (startFrame >= header.totalFrames || startFrame + frameCount <= 0L) {
                outInterleavedFloat.fill(0f, 0, sampleCount)
                return 0
            }

            val leadingZeros = if (startFrame < 0L) (-startFrame).toInt() else 0
            val fileStartFrame = startFrame.coerceAtLeast(0L)
            val maxReadable = (header.totalFrames - fileStartFrame).coerceAtMost((frameCount - leadingZeros).toLong()).toInt()
            if (maxReadable <= 0) {
                outInterleavedFloat.fill(0f, 0, sampleCount)
                return 0
            }

            if (leadingZeros > 0) {
                outInterleavedFloat.fill(0f, 0, leadingZeros * channels)
            }

            val bytesToRead = maxReadable * header.bytesPerFrame
            if (byteScratch.size < bytesToRead) {
                byteScratch = ByteArray(bytesToRead)
            }

            val fileOffset = HEADER_BYTES.toLong() + fileStartFrame * header.bytesPerFrame
            raf.seek(fileOffset)
            var totalRead = 0
            while (totalRead < bytesToRead) {
                val read = raf.read(byteScratch, totalRead, bytesToRead - totalRead)
                if (read <= 0) break
                totalRead += read
            }

            val framesActuallyRead = totalRead / header.bytesPerFrame
            var src = 0
            var dst = leadingZeros * channels
            val samplesActuallyRead = framesActuallyRead * channels
            for (i in 0 until samplesActuallyRead) {
                val lo = byteScratch[src++].toInt() and 0xFF
                val hi = byteScratch[src++].toInt()
                val s = (hi shl 8) or lo
                outInterleavedFloat[dst++] = s * INV_PCM16_SCALE
            }

            val trailingStart = (leadingZeros + framesActuallyRead) * channels
            if (trailingStart < sampleCount) {
                outInterleavedFloat.fill(0f, trailingStart, sampleCount)
            }
            return framesActuallyRead
        }

        override fun close() {
            if (closed) return
            closed = true
            synchronized(this) {
                runCatching { raf.close() }
            }
        }

        companion object {
            private const val INV_PCM16_SCALE = 1f / 32768f

            fun open(file: File): Reader {
                val raf = RandomAccessFile(file, "r")
                try {
                    if (raf.length() < HEADER_BYTES) {
                        throw IOException("Vocal stem file truncated: ${file.name}")
                    }
                    val raw = ByteArray(HEADER_BYTES)
                    raf.readFully(raw)
                    val buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
                    val magic = buf.int
                    val version = buf.int
                    val sampleRate = buf.int
                    val channels = buf.int
                    val totalFrames = buf.long
                    val encoding = buf.int
                    if (magic != MAGIC || version != VERSION || encoding != ENCODING_PCM_16) {
                        throw IOException("Invalid vocal stem header: magic=$magic ver=$version enc=$encoding")
                    }
                    if (sampleRate <= 0 || channels !in 1..2 || totalFrames < 0L) {
                        throw IOException("Corrupt vocal stem metadata: sr=$sampleRate ch=$channels frames=$totalFrames")
                    }
                    val header = Header(sampleRate, channels, totalFrames, encoding)
                    if (raf.length() < header.expectedFileBytes) {
                        throw IOException("Vocal stem file shorter than header frames: ${raf.length()} < ${header.expectedFileBytes}")
                    }
                    return Reader(raf, header)
                } catch (error: Throwable) {
                    runCatching { raf.close() }
                    throw error
                }
            }
        }
    }
}
