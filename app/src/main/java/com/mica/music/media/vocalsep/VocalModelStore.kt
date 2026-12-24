package com.mica.music.media.vocalsep

import android.content.Context
import android.net.Uri
import com.mica.music.audio.vocalsep.MdxNetModelPresets
import com.mica.music.audio.vocalsep.MdxNetModelSpec
import com.mica.music.audiofx.vocalsep.VocalModelEntry
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject

/**
 * Manages on-demand downloaded preset `.onnx` models and user-imported custom `.onnx` models
 * (including user-trained Colab models). Models are never bundled into the APK.
 */
internal class VocalModelStore(
    private val modelsDir: File,
    private val httpClient: OkHttpClient = defaultHttpClient(),
) {
    private val storeMutex = Mutex()
    private val storeGeneration = AtomicLong(0L)
    private val customRegistryFile = File(modelsDir, CUSTOM_REGISTRY_NAME)

    init {
        modelsDir.mkdirs()
    }

    fun listModels(): List<VocalModelEntry> {
        val customSpecs = readCustomSpecs()
        val allSpecs = MdxNetModelPresets.ALL + customSpecs
        return allSpecs.map { spec ->
            val file = fileForSpec(spec)
            val installed = file.isFile && file.length() > 0L
            VocalModelEntry(
                spec = spec,
                installed = installed,
                installedBytes = if (installed) file.length() else 0L,
                sha256Prefix = if (installed) readSha256Prefix(file) else "",
            )
        }
    }

    fun findModel(modelId: String): VocalModelEntry? =
        listModels().firstOrNull { it.spec.id == modelId }

    fun installedModelFile(modelId: String): Pair<MdxNetModelSpec, File>? {
        val entry = findModel(modelId) ?: return null
        if (!entry.installed) return null
        val file = fileForSpec(entry.spec)
        return if (file.isFile) entry.spec to file else null
    }

    suspend fun downloadPresetModel(
        spec: MdxNetModelSpec,
        onProgress: (downloadedBytes: Long, totalBytes: Long) -> Unit,
        isCancelled: () -> Boolean,
    ): Result<VocalModelEntry> {
        val url = spec.downloadUrl
            ?: return Result.failure(IllegalArgumentException("Model ${spec.id} has no download URL"))
        val startGen = storeGeneration.get()
        modelsDir.mkdirs()
        val partFile = File(modelsDir, "${spec.fileName}.g$startGen.part")

        return try {
            val request = Request.Builder().url(url).get().build()
            val call = httpClient.newCall(request)
            val computedSha = call.execute().use { response ->
                if (!response.isSuccessful) {
                    throw IOException("HTTP ${response.code} downloading ${spec.fileName}")
                }
                val body = response.body ?: throw IOException("Empty response body for ${spec.fileName}")
                val totalBytes = body.contentLength().takeIf { it > 0L } ?: (spec.expectedSizeBytes ?: 0L)
                val digest = MessageDigest.getInstance("SHA-256")
                var downloaded = 0L
                body.byteStream().use { input ->
                    partFile.outputStream().use { output ->
                        val buffer = ByteArray(64 * 1024)
                        while (true) {
                            if (isCancelled()) {
                                call.cancel()
                                throw CancellationException("Model download cancelled")
                            }
                            val read = input.read(buffer)
                            if (read <= 0) break
                            output.write(buffer, 0, read)
                            digest.update(buffer, 0, read)
                            downloaded += read
                            onProgress(downloaded, totalBytes)
                        }
                        output.flush()
                    }
                }
                digest.digest().joinToString("") { "%02x".format(it) }
            }

            if (spec.expectedSha256 != null && !computedSha.equals(spec.expectedSha256, ignoreCase = true)) {
                throw IOException("SHA-256 mismatch for ${spec.fileName}")
            }

            storeMutex.withLock {
                if (storeGeneration.get() != startGen) {
                    runCatching { partFile.delete() }
                    throw CancellationException("Model store changed during download")
                }
                val target = fileForSpec(spec)
                if (target.exists()) target.delete()
                if (!partFile.renameTo(target)) {
                    partFile.copyTo(target, overwrite = true)
                    partFile.delete()
                }
                writeSha256Prefix(target, computedSha.take(16))
                Result.success(
                    VocalModelEntry(
                        spec = spec,
                        installed = true,
                        installedBytes = target.length(),
                        sha256Prefix = computedSha.take(16),
                    ),
                )
            }
        } catch (cancelled: CancellationException) {
            runCatching { partFile.delete() }
            throw cancelled
        } catch (error: Throwable) {
            runCatching { partFile.delete() }
            Result.failure(error)
        }
    }

    /**
     * Imports a user-supplied `.onnx` model from [uri], validates its `[1, 4, dimF, dimT]` tensor
     * shape using [inspectShape], and persists it in the custom model registry.
     */
    suspend fun importCustomModel(
        context: Context,
        uri: Uri,
        displayName: String,
        outputIsVocals: Boolean,
        inspectShape: (File) -> Pair<Int, Int>,
    ): Result<VocalModelEntry> {
        val cleanName = displayName.trim().ifEmpty { "custom_model.onnx" }
        val customId = "custom_${UUID.randomUUID().toString().replace("-", "").take(12)}"
        val storedFileName = "$customId.onnx"
        val startGen = storeGeneration.get()
        modelsDir.mkdirs()
        val partFile = File(modelsDir, "$storedFileName.g$startGen.part")

        return try {
            val digest = MessageDigest.getInstance("SHA-256")
            context.contentResolver.openInputStream(uri)?.use { input ->
                partFile.outputStream().use { output ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                        digest.update(buffer, 0, read)
                    }
                    output.flush()
                }
            } ?: throw IOException("Unable to open model URI: $uri")

            if (partFile.length() <= 0L) {
                throw IOException("Imported model file is empty")
            }

            val (dimF, dimT) = inspectShape(partFile)
            val shaPrefix = digest.digest().joinToString("") { "%02x".format(it) }.take(16)
            val spec = MdxNetModelPresets.inferForCustomModel(
                id = customId,
                displayName = cleanName.removeSuffix(".onnx"),
                fileName = storedFileName,
                dimF = dimF,
                dimT = dimT,
                outputIsVocals = outputIsVocals,
            )

            storeMutex.withLock {
                if (storeGeneration.get() != startGen) {
                    runCatching { partFile.delete() }
                    throw CancellationException("Model store changed during import")
                }
                val target = fileForSpec(spec)
                if (target.exists()) target.delete()
                if (!partFile.renameTo(target)) {
                    partFile.copyTo(target, overwrite = true)
                    partFile.delete()
                }
                writeSha256Prefix(target, shaPrefix)
                val updated = readCustomSpecs().filterNot { it.id == spec.id } + spec
                writeCustomSpecsLocked(updated)
                Result.success(
                    VocalModelEntry(
                        spec = spec,
                        installed = true,
                        installedBytes = target.length(),
                        sha256Prefix = shaPrefix,
                    ),
                )
            }
        } catch (cancelled: CancellationException) {
            runCatching { partFile.delete() }
            throw cancelled
        } catch (error: Throwable) {
            runCatching { partFile.delete() }
            Result.failure(error)
        }
    }

    suspend fun deleteModel(modelId: String): Boolean = storeMutex.withLock {
        storeGeneration.incrementAndGet()
        val preset = MdxNetModelPresets.byId(modelId)
        if (preset != null) {
            val file = fileForSpec(preset)
            val deleted = !file.exists() || file.delete()
            shaFileFor(file).delete()
            return@withLock deleted
        }
        val customs = readCustomSpecs()
        val targetSpec = customs.firstOrNull { it.id == modelId } ?: return@withLock false
        val file = fileForSpec(targetSpec)
        val deleted = !file.exists() || file.delete()
        shaFileFor(file).delete()
        writeCustomSpecsLocked(customs.filterNot { it.id == modelId })
        deleted
    }

    private fun fileForSpec(spec: MdxNetModelSpec): File = File(modelsDir, spec.fileName)

    private fun shaFileFor(modelFile: File): File = File(modelsDir, "${modelFile.name}.sha256")

    private fun readSha256Prefix(modelFile: File): String {
        val sidecar = shaFileFor(modelFile)
        if (sidecar.isFile) {
            val cached = runCatching { sidecar.readText(Charsets.UTF_8).trim() }.getOrNull()
            if (!cached.isNullOrEmpty()) return cached
        }
        return "${modelFile.length()}"
    }

    private fun writeSha256Prefix(modelFile: File, shaPrefix: String) {
        runCatching { shaFileFor(modelFile).writeText(shaPrefix, Charsets.UTF_8) }
    }

    private fun readCustomSpecs(): List<MdxNetModelSpec> {
        if (!customRegistryFile.isFile) return emptyList()
        return runCatching {
            val array = JSONArray(customRegistryFile.readText(Charsets.UTF_8))
            buildList(array.length()) {
                for (i in 0 until array.length()) {
                    val obj = array.getJSONObject(i)
                    add(
                        MdxNetModelSpec(
                            id = obj.getString("id"),
                            displayName = obj.getString("displayName"),
                            fileName = obj.getString("fileName"),
                            downloadUrl = null,
                            expectedSizeBytes = null,
                            expectedSha256 = null,
                            sampleRateHz = obj.optInt("sampleRateHz", 44_100),
                            nFft = obj.getInt("nFft"),
                            hopLength = obj.optInt("hopLength", 1_024),
                            dimF = obj.getInt("dimF"),
                            dimT = obj.getInt("dimT"),
                            edgeTrimSamples = obj.optInt("edgeTrimSamples", obj.getInt("nFft") / 2),
                            overlapRatio = obj.optDouble("overlapRatio", 0.10).toFloat(),
                            compensation = obj.optDouble("compensation", 1.035).toFloat(),
                            outputIsVocals = obj.optBoolean("outputIsVocals", true),
                            isBuiltInPreset = false,
                        ),
                    )
                }
            }
        }.getOrDefault(emptyList())
    }

    private fun writeCustomSpecsLocked(specs: List<MdxNetModelSpec>) {
        val array = JSONArray()
        for (spec in specs) {
            array.put(
                JSONObject().apply {
                    put("id", spec.id)
                    put("displayName", spec.displayName)
                    put("fileName", spec.fileName)
                    put("sampleRateHz", spec.sampleRateHz)
                    put("nFft", spec.nFft)
                    put("hopLength", spec.hopLength)
                    put("dimF", spec.dimF)
                    put("dimT", spec.dimT)
                    put("edgeTrimSamples", spec.edgeTrimSamples)
                    put("overlapRatio", spec.overlapRatio.toDouble())
                    put("compensation", spec.compensation.toDouble())
                    put("outputIsVocals", spec.outputIsVocals)
                },
            )
        }
        val part = File(modelsDir, "$CUSTOM_REGISTRY_NAME.part")
        part.writeText(array.toString(), Charsets.UTF_8)
        if (customRegistryFile.exists()) customRegistryFile.delete()
        if (!part.renameTo(customRegistryFile)) {
            part.copyTo(customRegistryFile, overwrite = true)
            part.delete()
        }
    }

    companion object {
        private const val CUSTOM_REGISTRY_NAME = "custom_models.json"

        private fun defaultHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(20, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            .followRedirects(true)
            .build()
    }
}
