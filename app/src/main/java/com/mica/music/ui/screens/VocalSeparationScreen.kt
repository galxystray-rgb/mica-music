package com.mica.music.ui.screens

import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.mica.music.R
import com.mica.music.audiofx.vocalsep.VocalModelEntry
import com.mica.music.audiofx.vocalsep.VocalSeparationPort
import com.mica.music.data.preferences.VocalSeparationPreferences
import com.mica.music.ui.components.SettingsActionRow
import com.mica.music.ui.components.SettingsSectionTitle
import com.mica.music.ui.components.SettingsSliderRow
import com.mica.music.ui.components.TextToggle
import com.mica.music.ui.theme.HifiSize
import com.mica.music.ui.theme.HifiSpacing
import com.mica.music.ui.theme.MicaTheme
import com.mica.music.ui.theme.micaAppBackground
import java.util.Locale
import kotlinx.coroutines.launch

@Composable
fun VocalSeparationScreen(
    port: VocalSeparationPort,
    onBack: () -> Unit,
    contentPadding: PaddingValues = PaddingValues(),
    bottomContentClearance: Dp = 0.dp,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val uiState by port.state.collectAsState()
    var statusBanner by remember { mutableStateOf<String?>(null) }

    LaunchedEffect(port) {
        port.refreshState()
    }

    val importLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        val displayName = resolveDocumentDisplayName(context, uri)
        scope.launch {
            port.importCustomModel(
                uriString = uri.toString(),
                displayName = displayName,
                outputIsVocals = true,
            ).onSuccess { entry ->
                statusBanner = context.getString(R.string.vocal_sep_import_success, entry.spec.displayName)
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .micaAppBackground()
            .padding(contentPadding),
    ) {
        VocalSeparationTopBar(
            enabled = uiState.settings.enabled,
            toggleEnabled = uiState.deviceSupported,
            onBack = onBack,
            onEnabledChange = { enabled ->
                port.updateSettings(uiState.settings.copy(enabled = enabled))
            },
        )

        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState()),
        ) {
            val statusText = when {
                !uiState.deviceSupported -> stringResource(R.string.vocal_sep_status_unsupported)
                uiState.usbExclusiveBypassed -> stringResource(R.string.vocal_sep_status_usb_bypass)
                uiState.settings.isMixingRequired() && uiState.activePlaybackStemReady ->
                    stringResource(R.string.vocal_sep_status_active)
                uiState.settings.enabled -> stringResource(R.string.vocal_sep_status_ready)
                else -> stringResource(R.string.vocal_sep_status_off)
            }
            Text(
                text = statusText,
                style = MicaTheme.typography.caption,
                color = MicaTheme.colors.textSecondary,
                modifier = Modifier.padding(horizontal = HifiSpacing.lg),
            )
            Spacer(Modifier.height(HifiSpacing.xs))
            Text(
                text = stringResource(R.string.vocal_sep_quality_note),
                style = MicaTheme.typography.caption,
                color = MicaTheme.colors.textTertiary,
                modifier = Modifier.padding(horizontal = HifiSpacing.lg),
            )

            val errorOrInfo = uiState.lastError ?: statusBanner
            if (!errorOrInfo.isNullOrBlank()) {
                Spacer(Modifier.height(HifiSpacing.sm))
                Text(
                    text = errorOrInfo,
                    style = MicaTheme.typography.bodySm,
                    color = if (uiState.lastError != null) MicaTheme.colors.like else MicaTheme.colors.accent,
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable {
                            port.clearError()
                            statusBanner = null
                        }
                        .padding(horizontal = HifiSpacing.lg, vertical = HifiSpacing.xs),
                )
            }

            Spacer(Modifier.height(HifiSpacing.lg))

            SettingsSectionTitle(stringResource(R.string.vocal_sep_section_models))
            uiState.models.forEach { entry ->
                val activeDl = uiState.activeDownload?.takeIf { it.modelId == entry.spec.id }
                VocalModelRow(
                    entry = entry,
                    selected = uiState.settings.selectedModelId == entry.spec.id,
                    downloadProgress = activeDl?.progress,
                    canDownload = uiState.activeDownload == null && uiState.deviceSupported,
                    onSelect = {
                        port.updateSettings(uiState.settings.copy(selectedModelId = entry.spec.id))
                    },
                    onDownload = { port.downloadPresetModel(entry.spec.id) },
                    onCancelDownload = { port.cancelDownload() },
                    onDelete = { port.deleteModel(entry.spec.id) },
                )
            }

            SettingsActionRow(
                title = stringResource(R.string.vocal_sep_action_import),
                subtitle = stringResource(R.string.vocal_sep_action_import_desc),
                enabled = uiState.deviceSupported && uiState.activeDownload == null,
                onClick = { importLauncher.launch(arrayOf("*/*")) },
            )

            Spacer(Modifier.height(HifiSpacing.md))
            SettingsSectionTitle(stringResource(R.string.vocal_sep_section_cache))
            SettingsSliderRow(
                title = stringResource(R.string.vocal_sep_cache_budget),
                subtitle = stringResource(
                    R.string.vocal_sep_cache_usage,
                    uiState.cachedSongIds.size,
                    formatMegabytes(uiState.cacheUsedBytes),
                ),
                value = uiState.cacheMaxMb,
                valueRange = VocalSeparationPreferences.MIN_CACHE_MAX_MB..VocalSeparationPreferences.MAX_CACHE_MAX_MB,
                suffix = " MB",
                onValueChange = { maxMb -> port.setCacheMaxMb(maxMb) },
            )
            SettingsActionRow(
                title = stringResource(R.string.vocal_sep_cache_clear),
                subtitle = formatMegabytes(uiState.cacheUsedBytes),
                enabled = uiState.cacheUsedBytes > 0L,
                onClick = {
                    port.clearCache()
                    statusBanner = context.getString(R.string.vocal_sep_cache_cleared)
                },
            )

            Spacer(Modifier.height(HifiSpacing.md))
            SettingsSectionTitle(stringResource(R.string.vocal_sep_section_benchmark))
            val bench = uiState.lastBenchmark
            Text(
                text = if (bench == null) {
                    stringResource(R.string.vocal_sep_benchmark_empty)
                } else {
                    stringResource(
                        R.string.vocal_sep_benchmark_summary,
                        bench.modelId,
                        bench.provider,
                        bench.rtf,
                        bench.peakRssMb,
                        bench.modelLoadMs,
                        bench.firstChunkMs,
                        bench.totalSeparationMs,
                    )
                },
                style = MicaTheme.typography.monoMd,
                color = MicaTheme.colors.textSecondary,
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MicaTheme.colors.divider.copy(alpha = 0.08f))
                    .padding(horizontal = HifiSpacing.lg, vertical = HifiSpacing.md),
            )

            Spacer(Modifier.height(HifiSpacing.xxl + bottomContentClearance))
        }
    }
}

@Composable
private fun VocalModelRow(
    entry: VocalModelEntry,
    selected: Boolean,
    downloadProgress: Float?,
    canDownload: Boolean,
    onSelect: () -> Unit,
    onDownload: () -> Unit,
    onCancelDownload: () -> Unit,
    onDelete: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(enabled = entry.installed, onClick = onSelect)
            .padding(horizontal = HifiSpacing.lg, vertical = HifiSpacing.md),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(HifiSpacing.md),
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = entry.spec.displayName,
                    style = MicaTheme.typography.bodyLg,
                    color = if (selected && entry.installed) MicaTheme.colors.accent else MicaTheme.colors.textPrimary,
                )
                val sizeLabel = formatMegabytes(
                    if (entry.installed) entry.installedBytes else (entry.spec.expectedSizeBytes ?: 0L),
                )
                val sub = when {
                    downloadProgress != null -> stringResource(
                        R.string.vocal_sep_model_downloading,
                        (downloadProgress * 100f).toInt(),
                    )
                    entry.installed -> stringResource(R.string.vocal_sep_model_installed, sizeLabel)
                    else -> stringResource(R.string.vocal_sep_model_not_installed, sizeLabel)
                }
                Text(
                    text = sub,
                    style = MicaTheme.typography.monoSm,
                    color = MicaTheme.colors.textSecondary,
                )
            }

            when {
                downloadProgress != null -> {
                    Text(
                        text = stringResource(R.string.action_cancel),
                        style = MicaTheme.typography.bodyMd,
                        color = MicaTheme.colors.like,
                        modifier = Modifier
                            .clickable(onClick = onCancelDownload)
                            .padding(HifiSpacing.xs),
                    )
                }
                entry.installed -> {
                    if (selected) {
                        Text(
                            text = stringResource(R.string.vocal_sep_model_selected),
                            style = MicaTheme.typography.caption,
                            color = MicaTheme.colors.accent,
                        )
                    } else {
                        Text(
                            text = stringResource(R.string.vocal_sep_action_select),
                            style = MicaTheme.typography.bodyMd,
                            color = MicaTheme.colors.accent,
                            modifier = Modifier
                                .clickable(onClick = onSelect)
                                .padding(HifiSpacing.xs),
                        )
                    }
                    Text(
                        text = stringResource(R.string.action_delete),
                        style = MicaTheme.typography.bodyMd,
                        color = MicaTheme.colors.textTertiary,
                        modifier = Modifier
                            .clickable(onClick = onDelete)
                            .padding(HifiSpacing.xs),
                    )
                }
                entry.spec.downloadUrl != null -> {
                    Text(
                        text = stringResource(R.string.vocal_sep_action_download),
                        style = MicaTheme.typography.bodyMd,
                        color = if (canDownload) MicaTheme.colors.accent else MicaTheme.colors.textTertiary,
                        modifier = Modifier
                            .clickable(enabled = canDownload, onClick = onDownload)
                            .padding(HifiSpacing.xs),
                    )
                }
            }
        }

        if (downloadProgress != null) {
            Spacer(Modifier.height(HifiSpacing.sm))
            LinearProgressIndicator(
                progress = { downloadProgress },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(2.dp),
                color = MicaTheme.colors.accent,
                trackColor = MicaTheme.colors.divider,
            )
        }
    }
    HorizontalDivider(
        color = MicaTheme.colors.divider,
        thickness = HifiSize.dividerHairline,
        modifier = Modifier.padding(horizontal = HifiSpacing.lg),
    )
}

@Composable
private fun VocalSeparationTopBar(
    enabled: Boolean,
    toggleEnabled: Boolean,
    onBack: () -> Unit,
    onEnabledChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(HifiSize.topBarHeight)
            .padding(horizontal = HifiSpacing.sm),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        IconButton(onClick = onBack, modifier = Modifier.size(HifiSize.touchTarget)) {
            Icon(
                Icons.AutoMirrored.Outlined.ArrowBack,
                contentDescription = stringResource(R.string.action_back),
                tint = MicaTheme.colors.textPrimary,
                modifier = Modifier.size(HifiSize.iconLg),
            )
        }
        Text(
            text = stringResource(R.string.vocal_sep_title),
            style = MicaTheme.typography.titleMd,
            color = MicaTheme.colors.textPrimary,
            modifier = Modifier
                .weight(1f)
                .padding(start = HifiSpacing.xs),
        )
        TextToggle(
            checked = enabled,
            onCheckedChange = { if (toggleEnabled) onEnabledChange(it) },
            modifier = Modifier.padding(end = HifiSpacing.sm),
        )
    }
}

private fun formatMegabytes(bytes: Long): String {
    if (bytes <= 0L) return "0 MB"
    val mb = bytes.toDouble() / (1024.0 * 1024.0)
    return String.format(Locale.US, "%.1f MB", mb)
}

private fun resolveDocumentDisplayName(context: android.content.Context, uri: Uri): String {
    runCatching {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) {
                    val name = cursor.getString(idx)
                    if (!name.isNullOrBlank()) return name
                }
            }
        }
    }
    return uri.lastPathSegment?.substringAfterLast('/')?.ifBlank { null } ?: "custom_model.onnx"
}
