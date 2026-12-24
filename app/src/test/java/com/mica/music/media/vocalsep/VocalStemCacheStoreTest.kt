package com.mica.music.media.vocalsep

import com.mica.music.audio.vocalsep.VocalStemFileFormat
import java.io.File
import java.nio.file.Files
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Deterministic interleaving and LRU eviction tests for [VocalStemCacheStore] per AGENTS.md.
 */
class VocalStemCacheStoreTest {

    @Test
    fun staleSeparationCannotCommitAfterInterleavedClear() = runTest {
        val dir = Files.createTempDirectory("mica-vstem-cache-interleave").toFile()
        try {
            val store = VocalStemCacheStore(dir)
            val staleGen = store.currentGeneration()
            val key = store.buildCacheKey("song-old", 1024L, 100L, "uvr_mdxnet_9482", "abc")
            val partFile = store.partFileForKey(key, staleGen)
            writeDummyStem(partFile, frames = 512)
            assertTrue(partFile.isFile)

            // Pause old operation right at the commit boundary; perform clear() concurrently.
            val afterClearGen = store.clear()
            assertTrue(afterClearGen > staleGen)

            // Release old operation's commitStem -> must be fenced out and leave cache empty.
            val committed = store.commitStem(
                expectedGeneration = staleGen,
                songId = "song-old",
                cacheKey = key,
                partFile = partFile,
                maxCacheBytes = 64L * 1024L * 1024L,
            )
            assertFalse("Stale generation commit must be rejected after clear()", committed)
            assertFalse("Rejected part file must be cleaned up", partFile.exists())
            assertNull("Cleared cache must remain empty", store.findStemByKey(key))
            assertTrue(store.cachedSongIdsSnapshot().isEmpty())
            assertEquals(0L, store.totalUsedBytes())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun commitTrimsOldestStemsWhenExceedingBudgetWhileProtectingNewStem() = runTest {
        val dir = Files.createTempDirectory("mica-vstem-cache-lru").toFile()
        try {
            val store = VocalStemCacheStore(dir)
            val gen = store.currentGeneration()

            // Each stem with 4000 stereo int16 frames = 32 + 16,000 = 16,032 bytes.
            val k1 = store.buildCacheKey("song-1", 1L, 1L, "m", "h")
            val p1 = store.partFileForKey(k1, gen)
            writeDummyStem(p1, frames = 4_000)
            assertTrue(store.commitStem(gen, "song-1", k1, p1, maxCacheBytes = 40_000L))
            store.stemFileForKey(k1).setLastModified(1_000L)

            val k2 = store.buildCacheKey("song-2", 2L, 2L, "m", "h")
            val p2 = store.partFileForKey(k2, gen)
            writeDummyStem(p2, frames = 4_000)
            assertTrue(store.commitStem(gen, "song-2", k2, p2, maxCacheBytes = 40_000L))
            store.stemFileForKey(k2).setLastModified(2_000L)

            // Third stem pushes total to ~48 KB > 40 KB budget -> trims oldest (k1) down to <= 30 KB
            val k3 = store.buildCacheKey("song-3", 3L, 3L, "m", "h")
            val p3 = store.partFileForKey(k3, gen)
            writeDummyStem(p3, frames = 4_000)
            assertTrue(store.commitStem(gen, "song-3", k3, p3, maxCacheBytes = 40_000L))

            assertNull("Oldest stem should be evicted by LRU", store.findStemByKey(k1))
            assertNotNull("Newest committed stem must be protected", store.findStemByKey(k3))
            assertTrue("Cache size should be within budget", store.totalUsedBytes() <= 40_000L)
        } finally {
            dir.deleteRecursively()
        }
    }

    private fun writeDummyStem(file: File, frames: Int) {
        VocalStemFileFormat.Writer(file, 44_100, 2).use { writer ->
            writer.writeFloatFrames(FloatArray(frames * 2), frames)
            writer.finish()
        }
    }
}
