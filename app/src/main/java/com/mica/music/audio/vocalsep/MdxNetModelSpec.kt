package com.mica.music.audio.vocalsep

/**
 * Execution contract for an MDX-Net spectrogram ONNX model (`[1, 4, dimF, dimT]`, float32).
 *
 * Planes are ordered `(L_real, L_imag, R_real, R_imag)` with periodic Hann window,
 * `center = true`, reflect padding, and bins `0 until dimF` retained from the real FFT.
 */
data class MdxNetModelSpec(
    val id: String,
    val displayName: String,
    val fileName: String,
    val downloadUrl: String?,
    val expectedSizeBytes: Long?,
    val expectedSha256: String?,
    val sampleRateHz: Int = 44_100,
    val nFft: Int,
    val hopLength: Int = 1_024,
    val dimF: Int,
    val dimT: Int = 256,
    val edgeTrimSamples: Int = nFft / 2,
    val overlapRatio: Float = 0.10f,
    val compensation: Float = 1.035f,
    val outputIsVocals: Boolean = true,
    val isBuiltInPreset: Boolean = false,
) {
    /** Total PCM samples per model window (`hopLength * (dimT - 1)`). */
    val chunkSamples: Int
        get() = hopLength * (dimT - 1)

    /** Useful center region produced per chunk after trimming edge artifacts on both sides. */
    val usefulChunkSamples: Int
        get() = (chunkSamples - 2 * edgeTrimSamples).coerceAtLeast(hopLength)

    /** Stride between adjacent chunks in samples, honoring [overlapRatio] over the useful span. */
    val chunkStepSamples: Int
        get() {
            val overlap = (usefulChunkSamples * overlapRatio.coerceIn(0f, 0.5f)).toInt()
            return (usefulChunkSamples - overlap).coerceAtLeast(hopLength)
        }
}

object MdxNetModelPresets {
    private const val UVR_RELEASE_BASE =
        "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"

    val UVR_MDXNET_9482 = MdxNetModelSpec(
        id = "uvr_mdxnet_9482",
        displayName = "UVR MDX-Net 9482 (Fast · 29.7 MB)",
        fileName = "UVR_MDXNET_9482.onnx",
        downloadUrl = "${UVR_RELEASE_BASE}UVR_MDXNET_9482.onnx",
        expectedSizeBytes = 29_704_436L,
        expectedSha256 = null,
        sampleRateHz = 44_100,
        nFft = 6_144,
        hopLength = 1_024,
        dimF = 2_048,
        dimT = 256,
        edgeTrimSamples = 3_072,
        overlapRatio = 0.10f,
        compensation = 1.035f,
        outputIsVocals = true,
        isBuiltInPreset = true,
    )

    val UVR_MDXNET_VOC_FT = MdxNetModelSpec(
        id = "uvr_mdxnet_voc_ft",
        displayName = "UVR MDX-Net Voc FT (HQ · 66.8 MB)",
        fileName = "UVR-MDX-NET-Voc_FT.onnx",
        downloadUrl = "${UVR_RELEASE_BASE}UVR-MDX-NET-Voc_FT.onnx",
        expectedSizeBytes = 66_762_490L,
        expectedSha256 = "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
        sampleRateHz = 44_100,
        nFft = 7_680,
        hopLength = 1_024,
        dimF = 3_072,
        dimT = 256,
        edgeTrimSamples = 3_840,
        overlapRatio = 0.10f,
        compensation = 1.021f,
        outputIsVocals = true,
        isBuiltInPreset = true,
    )

    const val DEFAULT_MODEL_ID = "uvr_mdxnet_9482"

    val ALL: List<MdxNetModelSpec> = listOf(
        UVR_MDXNET_9482,
        UVR_MDXNET_VOC_FT,
    )

    fun byId(id: String): MdxNetModelSpec? = ALL.firstOrNull { it.id == id }

    /**
     * Infers a valid [MdxNetModelSpec] for a user-imported `.onnx` model from its `[1, 4, dimF, dimT]`
     * input tensor shape, supporting standard UVR MDX-Net and custom Colab-trained variants.
     */
    fun inferForCustomModel(
        id: String,
        displayName: String,
        fileName: String,
        dimF: Int,
        dimT: Int,
        outputIsVocals: Boolean = true,
        nFftOverride: Int? = null,
        hopLength: Int = 1_024,
        compensation: Float = 1.035f,
    ): MdxNetModelSpec {
        val inferredNfft = nFftOverride ?: when {
            dimF == 3_072 -> 7_680
            dimF == 2_048 -> 6_144
            dimF <= 2_049 -> 4_096
            else -> {
                // Choose smallest 2-3-5 smooth FFT size >= 2 * dimF
                var candidate = (dimF * 2).coerceAtLeast(1_024)
                while (!MixedRadixFft.isSupportedSize(candidate)) {
                    candidate += 2
                }
                candidate
            }
        }
        return MdxNetModelSpec(
            id = id,
            displayName = displayName,
            fileName = fileName,
            downloadUrl = null,
            expectedSizeBytes = null,
            expectedSha256 = null,
            sampleRateHz = 44_100,
            nFft = inferredNfft,
            hopLength = hopLength,
            dimF = dimF,
            dimT = dimT,
            edgeTrimSamples = inferredNfft / 2,
            overlapRatio = 0.10f,
            compensation = compensation,
            outputIsVocals = outputIsVocals,
            isBuiltInPreset = false,
        )
    }
}
