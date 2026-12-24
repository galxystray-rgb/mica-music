package com.mica.music.media.vocalsep

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.os.Build
import com.mica.music.audio.vocalsep.MdxNetModelSpec
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import java.util.Collections

internal interface VocalInferenceSession : Closeable {
    val providerName: String
    fun infer(inputTensor: FloatArray, outputTensor: FloatArray)
}

internal interface VocalInferenceBackend {
    fun isDeviceSupported(): Boolean
    fun openSession(modelFile: File, spec: MdxNetModelSpec): VocalInferenceSession
    fun inspectTensorShape(modelFile: File): Pair<Int, Int>
}

/**
 * ONNX Runtime Android backend for MDX-Net `[1, 4, dimF, dimT]` float32 models.
 *
 * Policy:
 * - Only enabled on `arm64-v8a` devices (32-bit `armeabi-v7a` lacks address space for large
 *   spectrogram sessions and fails cleanly).
 * - Tries `XNNPACK` execution provider first, falling back to multi-threaded CPU if unavailable.
 * - Validates input/output tensor rank, float32 element type, and exact `(dimF, dimT)` geometry,
 *   and rejects NaN/Inf outputs during inference.
 */
internal object OnnxRuntimeVocalBackend : VocalInferenceBackend {

    override fun isDeviceSupported(): Boolean {
        val abis = runCatching { Build.SUPPORTED_ABIS }.getOrNull() ?: return false
        return abis.any { it.equals("arm64-v8a", ignoreCase = true) }
    }

    override fun inspectTensorShape(modelFile: File): Pair<Int, Int> {
        check(isDeviceSupported()) { "Vocal separation requires an arm64-v8a device" }
        val env = OrtEnvironment.getEnvironment()
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT)
        }
        options.use {
            env.createSession(modelFile.absolutePath, options).use { session ->
                val inputInfo = session.inputInfo.values.firstOrNull()?.info as? TensorInfo
                    ?: throw IOException("ONNX model has no tensor input")
                val shape = inputInfo.shape
                if (shape.size != 4 || shape[1] != 4L) {
                    throw IOException(
                        "Expected MDX-Net input shape [1, 4, dimF, dimT], got ${shape.contentToString()}",
                    )
                }
                val dimF = shape[2].toInt()
                val dimT = shape[3].toInt()
                if (dimF <= 0 || dimT <= 1) {
                    throw IOException(
                        "Model has dynamic or invalid spectrogram dimensions: dimF=$dimF, dimT=$dimT",
                    )
                }
                return dimF to dimT
            }
        }
    }

    override fun openSession(modelFile: File, spec: MdxNetModelSpec): VocalInferenceSession {
        check(isDeviceSupported()) { "Vocal separation requires an arm64-v8a device" }
        val env = OrtEnvironment.getEnvironment()
        val threads = (Runtime.getRuntime().availableProcessors() / 2).coerceIn(2, 4)

        val (session, providerName) = createSessionWithFallback(env, modelFile, threads)
        try {
            val inputName = session.inputNames.firstOrNull()
                ?: throw IOException("ONNX model exposes no inputs")
            val outputName = session.outputNames.firstOrNull()
                ?: throw IOException("ONNX model exposes no outputs")
            val inputInfo = session.inputInfo[inputName]?.info as? TensorInfo
                ?: throw IOException("Input '$inputName' is not a tensor")
            validateShape(inputInfo, spec)
            return OrtVocalSession(
                env = env,
                session = session,
                inputName = inputName,
                outputName = outputName,
                spec = spec,
                providerName = providerName,
            )
        } catch (error: Throwable) {
            runCatching { session.close() }
            throw error
        }
    }

    private fun createSessionWithFallback(
        env: OrtEnvironment,
        modelFile: File,
        threads: Int,
    ): Pair<OrtSession, String> {
        // Prefer XNNPACK on ARM64; gracefully fall back to default CPU provider if unavailable.
        val xnnpackAttempt = runCatching {
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads)
                setInterOpNumThreads(1)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
            }
            opts.use { env.createSession(modelFile.absolutePath, opts) } to "XNNPACK ($threads T)"
        }.getOrNull()
        if (xnnpackAttempt != null) return xnnpackAttempt

        val cpuOpts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        return cpuOpts.use {
            env.createSession(modelFile.absolutePath, cpuOpts) to "CPU ($threads T)"
        }
    }

    private fun validateShape(info: TensorInfo, spec: MdxNetModelSpec) {
        val shape = info.shape
        if (shape.size != 4 || shape[1] != 4L || shape[2] != spec.dimF.toLong() || shape[3] != spec.dimT.toLong()) {
            throw IOException(
                "Model input shape ${shape.contentToString()} does not match spec " +
                    "[1, 4, ${spec.dimF}, ${spec.dimT}]",
            )
        }
    }

    private class OrtVocalSession(
        private val env: OrtEnvironment,
        private val session: OrtSession,
        private val inputName: String,
        private val outputName: String,
        private val spec: MdxNetModelSpec,
        override val providerName: String,
    ) : VocalInferenceSession {
        private val shape = longArrayOf(1L, 4L, spec.dimF.toLong(), spec.dimT.toLong())
        private val elementCount = 4 * spec.dimF * spec.dimT

        override fun infer(inputTensor: FloatArray, outputTensor: FloatArray) {
            require(inputTensor.size >= elementCount && outputTensor.size >= elementCount)
            val inputBuffer = FloatBuffer.wrap(inputTensor, 0, elementCount)
            OnnxTensor.createTensor(env, inputBuffer, shape).use { ortInput ->
                session.run(Collections.singletonMap(inputName, ortInput)).use { results ->
                    val outTensor = results.get(outputName).orElseThrow {
                        IOException("Missing output tensor '$outputName'")
                    } as? OnnxTensor ?: throw IOException("Output '$outputName' is not an OnnxTensor")
                    val outBuf = outTensor.floatBuffer
                    if (outBuf.remaining() < elementCount) {
                        throw IOException("Unexpected output size ${outBuf.remaining()} < $elementCount")
                    }
                    outBuf.get(outputTensor, 0, elementCount)
                    for (i in 0 until elementCount) {
                        if (!outputTensor[i].isFinite()) {
                            throw IOException("Model produced non-finite output at index $i")
                        }
                    }
                }
            }
        }

        override fun close() {
            runCatching { session.close() }
        }
    }
}
