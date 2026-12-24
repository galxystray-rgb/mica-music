package com.mica.music.ui.components

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.mica.music.R
import com.mica.music.audio.vocalsep.VocalSeparationSettings
import com.mica.music.audiofx.vocalsep.VocalSeparationPort
import com.mica.music.data.Song
import com.mica.music.data.SongSource
import com.mica.music.ui.theme.HifiPalette
import com.mica.music.ui.theme.HifiSize
import com.mica.music.ui.theme.HifiSpacing
import com.mica.music.ui.theme.MicaTheme
import kotlin.math.roundToInt

/**
 * Now Playing modal sheet / landscape side panel for live Vocal / Accompaniment stem mixing
 * and on-demand separation of the active track.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VocalSeparationSheet(
    song: Song,
    port: VocalSeparationPort,
    onOpenSettings: () -> Unit,
    onDismiss: () -> Unit,
    landscape: Boolean = false,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val uiState by port.state.collectAsState()
    val isDark = MicaTheme.colors.isDark
    val sheetBackground = if (isDark) HifiPalette.MicaFogDarkEnd else HifiPalette.MicaFogStart

    LaunchedEffect(port, song.id) {
        port.refreshState()
    }

    val isLocalSong = song.source == SongSource.LIBRARY || song.source == SongSource.TRANSIENT_EXTERNAL
    val isSeparatingThisSong = uiState.job.running && uiState.job.songId == song.id
    val isSongCached = uiState.activePlaybackSongId == song.id && uiState.activePlaybackStemReady ||
        song.id in uiState.cachedSongIds

    val content: @Composable () -> Unit = {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .then(if (landscape) Modifier.fillMaxHeight() else Modifier)
                .padding(horizontal = HifiSpacing.lg)
                .padding(bottom = if (landscape) HifiSpacing.lg else HifiSpacing.xxl),
            verticalArrangement = Arrangement.spacedBy(HifiSpacing.md),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = stringResource(R.string.vocal_sep_sheet_title),
                    style = MicaTheme.typography.titleMd,
                    color = MicaTheme.colors.textPrimary,
                    modifier = Modifier.weight(1f),
                )
                TextToggle(
                    checked = uiState.settings.enabled,
                    onCheckedChange = { enabled ->
                        if (uiState.deviceSupported) {
                            port.updateSettings(uiState.settings.copy(enabled = enabled))
                        }
                    },
                )
                if (landscape) {
                    IconButton(onClick = onDismiss) {
                        Icon(
                            imageVector = Icons.Outlined.Close,
                            contentDescription = stringResource(R.string.tuning_close_cd),
                            tint = MicaTheme.colors.textSecondary,
                        )
                    }
                }
            }
            HorizontalDivider(color = MicaTheme.colors.divider, thickness = HifiSize.dividerHairline)

            when {
                !uiState.deviceSupported -> {
                    Text(
                        text = stringResource(R.string.vocal_sep_status_unsupported),
                        style = MicaTheme.typography.bodySm,
                        color = MicaTheme.colors.textSecondary,
                    )
                }
                uiState.usbExclusiveBypassed -> {
                    Text(
                        text = stringResource(R.string.vocal_sep_status_usb_bypass),
                        style = MicaTheme.typography.bodySm,
                        color = MicaTheme.colors.textSecondary,
                    )
                }
                !isLocalSong -> {
                    Text(
                        text = stringResource(R.string.vocal_sep_local_only),
                        style = MicaTheme.typography.bodySm,
                        color = MicaTheme.colors.textSecondary,
                    )
                }
                !uiState.selectedModelInstalled -> {
                    Text(
                        text = stringResource(R.string.vocal_sep_need_model),
                        style = MicaTheme.typography.bodySm,
                        color = MicaTheme.colors.textSecondary,
                    )
                }
                isSeparatingThisSong -> {
                    val label = if (uiState.job.totalChunks > 0) {
                        stringResource(
                            R.string.vocal_sep_separating_progress,
                            uiState.job.completedChunks,
                            uiState.job.totalChunks,
                            uiState.job.liveRtf,
                        )
                    } else {
                        stringResource(R.string.vocal_sep_separating_decoding)
                    }
                    Text(
                        text = label,
                        style = MicaTheme.typography.monoSm,
                        color = MicaTheme.colors.textSecondary,
                    )
                    if (uiState.job.totalChunks > 0) {
                        LinearProgressIndicator(
                            progress = { uiState.job.progress },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(2.dp),
                            color = MicaTheme.colors.accent,
                            trackColor = MicaTheme.colors.divider,
                        )
                    } else {
                        LinearProgressIndicator(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(2.dp),
                            color = MicaTheme.colors.accent,
                            trackColor = MicaTheme.colors.divider,
                        )
                    }
                    Text(
                        text = stringResource(R.string.action_cancel),
                        style = MicaTheme.typography.bodyMd,
                        color = MicaTheme.colors.like,
                        modifier = Modifier
                            .clickable { port.cancelSeparation() }
                            .padding(vertical = HifiSpacing.xs),
                    )
                }
                else -> {
                    if (isSongCached) {
                        StemGainSlider(
                            label = stringResource(R.string.vocal_sep_vocal_gain),
                            valuePercent = uiState.settings.vocalGainPercent,
                            enabled = uiState.settings.enabled,
                            onValueChange = { pct ->
                                port.updateSettings(uiState.settings.copy(vocalGainPercent = pct))
                            },
                        )
                        StemGainSlider(
                            label = stringResource(R.string.vocal_sep_accomp_gain),
                            valuePercent = uiState.settings.accompanimentGainPercent,
                            enabled = uiState.settings.enabled,
                            onValueChange = { pct ->
                                port.updateSettings(uiState.settings.copy(accompanimentGainPercent = pct))
                            },
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(HifiSpacing.lg),
                        ) {
                            QuickPresetAction(
                                label = stringResource(R.string.vocal_sep_preset_accomp),
                                active = uiState.settings.enabled &&
                                    uiState.settings.vocalGainPercent == 0 &&
                                    uiState.settings.accompanimentGainPercent == 100,
                                onClick = {
                                    port.updateSettings(
                                        uiState.settings.copy(
                                            enabled = true,
                                            vocalGainPercent = 0,
                                            accompanimentGainPercent = 100,
                                        ),
                                    )
                                },
                            )
                            QuickPresetAction(
                                label = stringResource(R.string.vocal_sep_preset_original),
                                active = uiState.settings.vocalGainPercent == 100 &&
                                    uiState.settings.accompanimentGainPercent == 100,
                                onClick = {
                                    port.updateSettings(
                                        uiState.settings.copy(
                                            vocalGainPercent = 100,
                                            accompanimentGainPercent = 100,
                                        ),
                                    )
                                },
                            )
                            QuickPresetAction(
                                label = stringResource(R.string.vocal_sep_preset_vocals),
                                active = uiState.settings.enabled &&
                                    uiState.settings.vocalGainPercent == 100 &&
                                    uiState.settings.accompanimentGainPercent == 0,
                                onClick = {
                                    port.updateSettings(
                                        uiState.settings.copy(
                                            enabled = true,
                                            vocalGainPercent = 100,
                                            accompanimentGainPercent = 0,
                                        ),
                                    )
                                },
                            )
                        }
                    }

                    Text(
                        text = stringResource(
                            if (isSongCached) R.string.vocal_sep_separate_again else R.string.vocal_sep_separate_now,
                        ),
                        style = MicaTheme.typography.bodyLg,
                        color = MicaTheme.colors.accent,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable(enabled = !uiState.job.running) {
                                if (!uiState.settings.enabled) {
                                    port.updateSettings(uiState.settings.copy(enabled = true))
                                }
                                port.separateSong(song)
                            }
                            .padding(vertical = HifiSpacing.xs),
                    )
                }
            }

            if (!uiState.lastError.isNullOrBlank()) {
                Text(
                    text = uiState.lastError.orEmpty(),
                    style = MicaTheme.typography.caption,
                    color = MicaTheme.colors.like,
                )
            }

            Spacer(Modifier.height(HifiSpacing.xs))
            Text(
                text = stringResource(R.string.vocal_sep_open_settings),
                style = MicaTheme.typography.bodyMd,
                color = MicaTheme.colors.textSecondary,
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable {
                        onDismiss()
                        onOpenSettings()
                    }
                    .padding(vertical = HifiSpacing.xs),
            )
        }
    }

    if (landscape) {
        PlayerSidePanel(
            onDismiss = onDismiss,
            containerColor = sheetBackground,
            scrimColor = Color.Black.copy(alpha = if (isDark) 0.42f else 0.28f),
            paneTitle = stringResource(R.string.vocal_sep_sheet_title),
            content = content,
        )
    } else {
        ModalBottomSheet(
            onDismissRequest = onDismiss,
            sheetState = sheetState,
            containerColor = sheetBackground,
            scrimColor = Color.Black.copy(alpha = if (isDark) 0.72f else 0.45f),
        ) {
            content()
        }
    }
}

@Composable
private fun StemGainSlider(
    label: String,
    valuePercent: Int,
    enabled: Boolean,
    onValueChange: (Int) -> Unit,
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = label,
                style = MicaTheme.typography.bodyMd,
                color = if (enabled) MicaTheme.colors.textPrimary else MicaTheme.colors.textTertiary,
                modifier = Modifier.weight(1f),
            )
            Text(
                text = "$valuePercent%",
                style = MicaTheme.typography.monoMd,
                color = if (enabled) MicaTheme.colors.accent else MicaTheme.colors.textTertiary,
            )
        }
        Slider(
            value = valuePercent.toFloat(),
            onValueChange = { onValueChange(it.roundToInt()) },
            valueRange = VocalSeparationSettings.MIN_GAIN_PERCENT.toFloat()..VocalSeparationSettings.MAX_GAIN_PERCENT.toFloat(),
            enabled = enabled,
            colors = SliderDefaults.colors(
                thumbColor = MicaTheme.colors.accent,
                activeTrackColor = MicaTheme.colors.accent,
                inactiveTrackColor = MicaTheme.colors.divider,
            ),
        )
    }
}

@Composable
private fun QuickPresetAction(
    label: String,
    active: Boolean,
    onClick: () -> Unit,
) {
    Text(
        text = label,
        style = MicaTheme.typography.bodySm,
        color = if (active) MicaTheme.colors.accent else MicaTheme.colors.textSecondary,
        modifier = Modifier
            .clickable(onClick = onClick)
            .padding(vertical = HifiSpacing.xs),
    )
}
