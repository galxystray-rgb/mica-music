package com.mica.music.media.vocalsep

import com.mica.music.audio.vocalsep.VocalStemFileFormat
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * Bounded LRU disk cache for separated vocal stems (`.mica-vstem`).
 *
 * Concurrency & generation contract (`AGENTS.md`):
 * - Every destructive reset ([clear]) bumps [cacheGeneration].
 * - Long-running separation writes to an isolated `.part` file under a captured generation token.
 * - [commitStem] acquires [storeMutex], re-validates the generation token before atomic rename
 *   and LRU trimming, and discards stale `.part` artifacts if [clear] intervened.
 */
internal class VocalStemCacheStore(
    private val cacheDir: File,
) {
    private val storeMutex = Mutex()
    private val cacheGeneration = AtomicLong(0L)
    private val songIndexLock = Any()
    private val songIdToKey = HashMap<String, String>()

    init {
        cacheDir.mkdirs()
        rebuildSongIndex()
    }

    fun currentGeneration(): Long = cacheGeneration.get()

    fun buildCacheKey(
        songId: String,
        sourceSizeBytes: Long,
        sourceModifiedMs: Long,
        modelId: String,
        modelSha256Prefix: String,
    ): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val raw = "v1|$songId|$sourceSizeBytes|$sourceModifiedMs|$modelId|$modelSha256Prefix"
        val hash = digest.digest(raw.toByteArray(Charsets.UTF_8))
        return hash.joinToString("") { "%02x".format(it) }.take(32)
    }

    fun stemFileForKey(cacheKey: String): File =
        File(cacheDir, "$cacheKey${VocalStemFileFormat.FILE_EXTENSION}")

    fun partFileForKey(cacheKey: String, generation: Long): File {
        cacheDir.mkdirs()
        return File(cacheDir, "$cacheKey.g$generation.part")
    }

    /** Returns an existing validated stem file for [cacheKey] and touches its mtime for LRU. */
    fun findStemByKey(cacheKey: String): File? {
        val file = stemFileForKey(cacheKey)
        if (!file.isFile || file.length() < VocalStemFileFormat.HEADER_BYTES) return null
        file.setLastModified(System.currentTimeMillis())
        return file
    }

    /** Looks up a stem for [songId] under the given cache key, recording the mapping when present. */
    fun findStemForSong(songId: String, cacheKey: String): File? {
        val file = findStemByKey(cacheKey) ?: return null
        synchronized(songIndexLock) {
            songIdToKey[songId] = cacheKey
        }
        return file
    }

    /**
     * Atomically commits [partFile] as [cacheKey] if [expectedGeneration] is still current,
     * then trims oldest entries to stay within [maxCacheBytes].
     *
     * Returns `true` when committed, `false` if fenced out by a newer [clear] generation.
     */
    suspend fun commitStem(
        expectedGeneration: Long,
        songId: String,
        cacheKey: String,
        partFile: File,
        maxCacheBytes: Long,
    ): Boolean = storeMutex.withLock {
        if (cacheGeneration.get() != expectedGeneration) {
            runCatching { partFile.delete() }
            return@withLock false
        }
        if (!partFile.isFile || partFile.length() < VocalStemFileFormat.HEADER_BYTES) {
            runCatching { partFile.delete() }
            return@withLock false
        }
        cacheDir.mkdirs()
        val target = stemFileForKey(cacheKey)
        if (target.exists()) {
            target.delete()
        }
        val renamed = partFile.renameTo(target)
        if (!renamed) {
            runCatching { partFile.copyTo(target, overwrite = true) }
            runCatching { partFile.delete() }
        }
        if (!target.isFile) return@withLock false
        target.setLastModified(System.currentTimeMillis())

        // Persist lightweight sidecar index entry so cachedSongIds survives cold restarts
        writeSongLinkLocked(cacheKey, songId)
        synchronized(songIndexLock) {
            songIdToKey[songId] = cacheKey
        }

        trimToBudgetLocked(maxCacheBytes, protectedKey = cacheKey)
        true
    }

    suspend fun trimToBudget(maxCacheBytes: Long) = storeMutex.withLock {
        trimToBudgetLocked(maxCacheBytes, protectedKey = null)
    }

    /**
     * Clears all cached vocal stems and advances [cacheGeneration] so any in-flight separation
     * cannot commit stale output after clear.
     */
    suspend fun clear(): Long = storeMutex.withLock {
        val nextGen = cacheGeneration.incrementAndGet()
        cacheDir.listFiles()?.forEach { file ->
            runCatching { file.delete() }
        }
        synchronized(songIndexLock) {
            songIdToKey.clear()
        }
        nextGen
    }

    fun totalUsedBytes(): Long =
        cacheDir.listFiles()
            ?.filter { it.isFile && it.name.endsWith(VocalStemFileFormat.FILE_EXTENSION) }
            ?.sumOf(File::length)
            ?: 0L

    fun cachedSongIdsSnapshot(): Set<String> = synchronized(songIndexLock) {
        songIdToKey.entries
            .filter { (_, key) -> stemFileForKey(key).isFile }
            .mapTo(LinkedHashSet()) { it.key }
    }

    private fun trimToBudgetLocked(maxCacheBytes: Long, protectedKey: String?) {
        val budget = maxCacheBytes.coerceAtLeast(1L)
        val stems = cacheDir.listFiles()
            ?.filter { it.isFile && it.name.endsWith(VocalStemFileFormat.FILE_EXTENSION) }
            ?.sortedBy { it.lastModified() }
            .orEmpty()

        var total = stems.sumOf(File::length)
        if (total <= budget) return

        val targetBytes = (budget * 3L) / 4L
        for (stem in stems) {
            if (total <= targetBytes) break
            val key = stem.name.removeSuffix(VocalStemFileFormat.FILE_EXTENSION)
            if (key == protectedKey) continue
            val len = stem.length()
            if (stem.delete()) {
                total -= len
                songLinkFile(key).delete()
                synchronized(songIndexLock) {
                    songIdToKey.entries.removeAll { it.value == key }
                }
            }
        }
    }

    private fun songLinkFile(cacheKey: String): File = File(cacheDir, "$cacheKey.song")

    private fun writeSongLinkLocked(cacheKey: String, songId: String) {
        runCatching { songLinkFile(cacheKey).writeText(songId, Charsets.UTF_8) }
    }

    private fun rebuildSongIndex() {
        val files = cacheDir.listFiles().orEmpty()
        synchronized(songIndexLock) {
            songIdToKey.clear()
            for (file in files) {
                if (!file.isFile || !file.name.endsWith(".song")) continue
                val key = file.name.removeSuffix(".song")
                if (!stemFileForKey(key).isFile) {
                    runCatching { file.delete() }
                    continue
                }
                val songId = runCatching { file.readText(Charsets.UTF_8).trim() }.getOrNull()
                if (!songId.isNullOrEmpty()) {
                    songIdToKey[songId] = key
                }
            }
        }
    }
}
