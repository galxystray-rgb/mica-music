package com.mica.music.media.vocalsep

import android.content.Context
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import com.mica.music.media.MicaCompositePlayer
import com.mica.music.media.SongMediaItemCodec

/**
 * Mirrors [com.mica.music.media.ReplayGainStateOwner]: tracks active [MediaItem] transitions in
 * [com.mica.music.media.MicaMediaService] and binds any cached vocal stem into
 * [VocalSeparationManager.liveMixer].
 */
@UnstableApi
internal class VocalSeparationStateOwner(
    context: Context,
    private val player: MicaCompositePlayer,
) {
    private val appContext = context.applicationContext
    private var started = false

    private val playerListener = object : Player.Listener {
        override fun onMediaItemTransition(mediaItem: MediaItem?, reason: Int) {
            bind(mediaItem)
        }
    }

    fun start() {
        if (started) return
        started = true
        VocalSeparationManager.ensureInitialized(appContext)
        player.addListener(playerListener)
        bind(player.currentMediaItem)
    }

    fun release() {
        if (started) {
            started = false
            player.removeListener(playerListener)
        }
        VocalSeparationManager.bindPlaybackSong(appContext, null)
    }

    private fun bind(mediaItem: MediaItem?) {
        val song = mediaItem?.let(SongMediaItemCodec::decode)
        VocalSeparationManager.bindPlaybackSong(appContext, song)
    }
}
