//! UI bridge adapter wiring `DictationOrchestrator` cleanly to BOTH:
//! 1. Native macOS AppKit + CoreAnimation 120fps ProMotion UI (`NativeMacosUiBridge` -> `codictate_macos::ui::UiHandle`)
//! 2. Headless CLI/daemon (`LoggingUiBridge`) and deterministic tests (`MockUiBridge`).

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use chrono::Local;
use codictate_audio::{list_input_devices, AirpodsHfpStatus, AudioLevelFrame};
use codictate_core::{model_catalog, DictionaryEntryKind, DictionaryEntrySource};
use codictate_macos::ui::{
    AccentColor, HudState, UiAppSnapshot, UiDictEntry, UiHandle, UiHistoryItem, UiModelItem,
    UiRecordingItem, UiSnippetItem,
};
use codictate_macos::{active_microphone_mode, PermissionStatus};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

use crate::orchestrator::{whisper_mic_advisory, DictationOrchestrator};
use crate::paths::is_catalog_model_installed;

/// Queries the active macOS default input microphone name and sample rate with a 5-second cache
/// so the 500 ms UI refresh loop never hammers CoreAudio HAL.
pub fn cached_active_input_device_info() -> (String, u32) {
    static CACHE: OnceLock<Mutex<(Instant, String, u32)>> = OnceLock::new();
    let lock = CACHE.get_or_init(|| {
        Mutex::new((
            Instant::now() - Duration::from_secs(60),
            "Mac's Choice".to_string(),
            48_000,
        ))
    });
    let mut guard = lock.lock();
    if guard.0.elapsed() >= Duration::from_secs(5) {
        if let Ok(devs) = list_input_devices()
            && let Some(active) = devs.iter().find(|d| d.is_default).or_else(|| devs.first())
        {
            guard.1 = active.name.clone();
            guard.2 = active.sample_rate;
        }
        guard.0 = Instant::now();
    }
    (guard.1.clone(), guard.2)
}

/// Current phase displayed in the floating Dot-Pill HUD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum HudPhase {
    Hidden,
    Listening {
        hands_free: bool,
        command_mode: bool,
        whisper_boost: bool,
    },
    Transcribing,
    Formatting,
    Done {
        total_ms: u64,
        word_count: usize,
    },
    Error(String),
}

/// Status reflected in the macOS Menu Bar tray icon & menu header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum TrayStatus {
    WarmingUp,
    Ready {
        model_id: String,
        formatter_ready: bool,
    },
    Recording,
    Error(String),
}

/// Thread-safe UI presentation contract implemented by native macOS AppKit UI or headless/test adapters.
pub trait UiBridge: Send + Sync {
    fn set_hud_phase(&self, phase: HudPhase);
    fn push_audio_level(&self, frame: AudioLevelFrame);
    fn set_streaming_preview(&self, text: &str);
    fn set_tray_status(&self, status: TrayStatus);
    fn set_context_badge(&self, _badge: &str, _private_shielded: bool) {}
}

#[derive(Debug, Default)]
struct LiveListeningState {
    active: bool,
    hands_free: bool,
    command_mode: bool,
    whisper_boost: bool,
    context_badge: String,
    private_shielded: bool,
    elapsed_ms: u64,
    bands: [f32; 16],
    preview_text: String,
}

/// Production bridge driving `codictate_macos::ui::UiHandle` (Menu Bar StatusItem +
/// 120fps CoreAnimation Dot-Pill HUD + Native Main Window + Fix Window).
pub struct NativeMacosUiBridge {
    handle: UiHandle,
    live: Mutex<LiveListeningState>,
}

impl NativeMacosUiBridge {
    pub fn new(handle: UiHandle) -> Self {
        Self {
            handle,
            live: Mutex::new(LiveListeningState::default()),
        }
    }

    pub fn handle(&self) -> &UiHandle {
        &self.handle
    }

    /// Updates active context badge & privacy shield displayed on the HUD during recording.
    pub fn set_context_badge(&self, badge: impl Into<String>, private_shielded: bool) {
        let mut live = self.live.lock();
        live.context_badge = badge.into();
        live.private_shielded = private_shielded;
        if live.active {
            self.handle.update_hud(HudState::Listening {
                hands_free: live.hands_free,
                command_mode: live.command_mode,
                whisper_boost: live.whisper_boost,
                context_badge: live.context_badge.clone(),
                private_shielded: live.private_shielded,
                elapsed_ms: live.elapsed_ms,
                bands: live.bands,
                preview_text: live.preview_text.clone(),
            });
        }
    }
}

impl UiBridge for NativeMacosUiBridge {
    fn set_hud_phase(&self, phase: HudPhase) {
        match phase {
            HudPhase::Hidden => {
                let mut live = self.live.lock();
                live.active = false;
                live.preview_text.clear();
                live.bands = [0.0; 16];
                live.elapsed_ms = 0;
                self.handle.update_hud(HudState::Hidden);
            }
            HudPhase::Listening {
                hands_free,
                command_mode,
                whisper_boost,
            } => {
                let mut live = self.live.lock();
                live.active = true;
                live.hands_free = hands_free;
                live.command_mode = command_mode;
                live.whisper_boost = whisper_boost;
                live.preview_text.clear();
                live.elapsed_ms = 0;
                self.handle.update_hud(HudState::Listening {
                    hands_free,
                    command_mode,
                    whisper_boost,
                    context_badge: live.context_badge.clone(),
                    private_shielded: live.private_shielded,
                    elapsed_ms: 0,
                    bands: live.bands,
                    preview_text: String::new(),
                });
            }
            HudPhase::Transcribing | HudPhase::Formatting => {
                let badge = {
                    let mut live = self.live.lock();
                    live.active = false;
                    live.context_badge.clone()
                };
                self.handle
                    .update_hud(HudState::Processing { context_badge: badge });
            }
            HudPhase::Done {
                total_ms,
                word_count,
            } => {
                self.live.lock().active = false;
                self.handle.update_hud(HudState::Done {
                    latency_ms: total_ms,
                    summary: format!("{word_count} words"),
                });
            }
            HudPhase::Error(msg) => {
                self.live.lock().active = false;
                self.handle.update_hud(HudState::Error(msg));
            }
        }
    }

    fn push_audio_level(&self, frame: AudioLevelFrame) {
        let mut live = self.live.lock();
        if !live.active {
            return;
        }
        live.bands = frame.bands;
        live.elapsed_ms = frame.elapsed_ms;
        self.handle.update_hud(HudState::Listening {
            hands_free: live.hands_free,
            command_mode: live.command_mode,
            whisper_boost: live.whisper_boost,
            context_badge: live.context_badge.clone(),
            private_shielded: live.private_shielded,
            elapsed_ms: live.elapsed_ms,
            bands: live.bands,
            preview_text: live.preview_text.clone(),
        });
    }

    fn set_streaming_preview(&self, text: &str) {
        let mut live = self.live.lock();
        if !live.active {
            return;
        }
        live.preview_text = text.to_string();
        self.handle.update_hud(HudState::Listening {
            hands_free: live.hands_free,
            command_mode: live.command_mode,
            whisper_boost: live.whisper_boost,
            context_badge: live.context_badge.clone(),
            private_shielded: live.private_shielded,
            elapsed_ms: live.elapsed_ms,
            bands: live.bands,
            preview_text: live.preview_text.clone(),
        });
    }

    fn set_tray_status(&self, status: TrayStatus) {
        debug!(?status, "Native macOS tray status updated");
    }

    fn set_context_badge(&self, badge: &str, private_shielded: bool) {
        NativeMacosUiBridge::set_context_badge(self, badge, private_shielded);
    }
}

/// Builds a complete immutable [`UiAppSnapshot`] from live orchestrator state for the native macOS UI.
pub fn build_ui_snapshot(
    orch: &DictationOrchestrator,
    accent: AccentColor,
    dark_mode: bool,
    server_enabled: bool,
    server_url: &str,
    mcp_command: &str,
    recordings: &[UiRecordingItem],
) -> UiAppSnapshot {
    let cfg = orch.config_arc().read().clone();
    let (asr_warm, active_model_id, fmt_status) = orch.engine_status();

    let models: Vec<UiModelItem> = model_catalog()
        .into_iter()
        .map(|spec| {
            let active = spec.id == cfg.speech_model_id;
            let installed = is_catalog_model_installed(&cfg, &spec);
            let is_remote = spec.backend == codictate_core::SpeechModelBackend::RemoteHttp;
            let warm = active && asr_warm && active_model_id == spec.id;
            UiModelItem {
                id: spec.id,
                name: spec.display_name,
                subtitle: spec.description,
                size_label: if spec.size_mb > 0 {
                    format!("{} MB", spec.size_mb)
                } else {
                    "Remote".to_string()
                },
                installed,
                active,
                warm,
                is_remote,
            }
        })
        .collect();

    let active_model_name = models
        .iter()
        .find(|m| m.active)
        .map(|m| m.name.clone())
        .unwrap_or_else(|| active_model_id.clone());

    let dict = orch.dictionary_arc().read().clone();
    let dictionary: Vec<UiDictEntry> = dict
        .entries
        .into_iter()
        .map(|e| UiDictEntry {
            kind: match e.kind {
                DictionaryEntryKind::Replacement => "replacement".to_string(),
                DictionaryEntryKind::Fuzzy => "fuzzy".to_string(),
            },
            from: e.from,
            text: e.text,
            source: match e.source {
                DictionaryEntrySource::Manual => "manual".to_string(),
                DictionaryEntrySource::Auto => "auto".to_string(),
            },
        })
        .collect();

    let snippets: Vec<UiSnippetItem> = dict
        .snippets
        .into_iter()
        .map(|s| UiSnippetItem {
            trigger: s.trigger,
            expansion: s.expansion,
            enabled: s.enabled,
        })
        .collect();

    let (history_items, stats) = {
        let hist = orch.history_arc().lock();
        let records = hist.list_recent(100).unwrap_or_default();
        let st = hist.stats().unwrap_or_default();
        let today = Local::now().date_naive();
        let items = records
            .into_iter()
            .map(|r| {
                let local_dt = r.created_at.with_timezone(&Local);
                let day_group = if local_dt.date_naive() == today {
                    "Today".to_string()
                } else {
                    local_dt.format("%b %d").to_string()
                };
                UiHistoryItem {
                    id: r.id,
                    timestamp_label: local_dt.format("%H:%M").to_string(),
                    day_group,
                    app_name: r.app_name,
                    mode: r.mode,
                    lang: r.language,
                    raw_text: r.raw_text,
                    formatted_text: r.formatted_text,
                    asr_ms: r.asr_ms,
                    format_ms: r.format_ms,
                    total_ms: r.total_ms,
                }
            })
            .collect();
        (items, st)
    };

    let hotkey_label = match cfg.hotkey {
        codictate_core::HotkeyMode::FnHold => "HOLD FN".to_string(),
        codictate_core::HotkeyMode::FnDoubleTap => "2× FN".to_string(),
        codictate_core::HotkeyMode::CommandOptionFn => "⌘⌥ FN".to_string(),
    };

    let (mic_name, mic_sample_rate_hz) = cached_active_input_device_info();
    let mic_whisper_tip = whisper_mic_advisory(&mic_name, cfg.whisper_mode);
    let voice_isolation_active = active_microphone_mode().is_voice_isolation();
    let (airpods_hfp_status_label, airpods_hfp_status_kind) =
        format_airpods_hfp_status(&orch.airpods_hfp_status());

    UiAppSnapshot {
        active_model_id,
        active_model_name,
        asr_warm,
        formatter_warm: fmt_status.is_ready(),
        formatting_enabled: cfg.formatting_enabled,
        local_context_enabled: cfg.local_screen_context,
        audio_ducking_level: cfg.audio_ducking_level,
        sound_style: if cfg.sound_effects_enabled {
            cfg.sound_style.clone()
        } else {
            "off".to_string()
        },
        whisper_mode: cfg.whisper_mode.as_str().to_string(),
        mic_whisper_tip,
        mic_sample_rate_hz,
        voice_isolation_active,
        prefer_builtin_mic: cfg.prefer_builtin_mic_over_bluetooth,
        airpods_hfp_mode: cfg.airpods_hfp_mode.as_str().to_string(),
        airpods_hfp_status_label,
        airpods_hfp_status_kind: airpods_hfp_status_kind.to_string(),
        accent,
        dark_mode,
        hotkey_label,
        mic_name,
        total_words: stats.total_words,
        avg_latency_ms: stats.avg_total_ms.round() as u64,
        avg_wpm: stats.avg_wpm.round() as u64,
        server_enabled,
        server_url: server_url.to_string(),
        mcp_command: mcp_command.to_string(),
        permissions: PermissionStatus::check(),
        history: history_items,
        models,
        dictionary,
        snippets,
        auto_learn_candidates: Vec::new(),
        recordings: recordings.to_vec(),
    }
}

/// Formats an [`AirpodsHfpStatus`] into a concise Settings badge label and visual status kind
/// (`"active"` | `"adopted"` | `"blocked"` | `"idle"`).
pub fn format_airpods_hfp_status(status: &AirpodsHfpStatus) -> (String, &'static str) {
    match status {
        AirpodsHfpStatus::Off => ("Off".to_string(), "idle"),
        AirpodsHfpStatus::NoSupportedHeadset => ("No AirPods".to_string(), "idle"),
        AirpodsHfpStatus::AdoptedExternal { .. } => ("Active via Airband".to_string(), "adopted"),
        AirpodsHfpStatus::Switching { .. } => ("Switching 48 kHz…".to_string(), "adopted"),
        AirpodsHfpStatus::ActiveHighStereo48k {
            instant_mic_holding: true,
            ..
        } => ("48 kHz · Instant Mic".to_string(), "active"),
        AirpodsHfpStatus::ActiveHighStereo48k {
            instant_mic_holding: false,
            ..
        } => ("48 kHz High Stereo".to_string(), "active"),
        AirpodsHfpStatus::ActiveLowStereo { sample_rate, .. } => {
            let khz = (sample_rate / 1000.0).round() as u32;
            (format!("{khz} kHz Low Stereo"), "adopted")
        }
        AirpodsHfpStatus::WaitingForAudioPause { .. } => {
            ("Pause audio → 48 kHz".to_string(), "adopted")
        }
        AirpodsHfpStatus::BlockedByBluetoothHid { .. } => ("Blocked by BT HID".to_string(), "blocked"),
        AirpodsHfpStatus::RoutedElsewhere { .. } => ("Routed Elsewhere".to_string(), "idle"),
        AirpodsHfpStatus::Error(_) => ("HFP Error".to_string(), "blocked"),
    }
}

/// Lightweight tracing-backed UI bridge used in headless CLI/daemon/benchmark modes.
#[derive(Debug, Default)]
pub struct LoggingUiBridge;

impl UiBridge for LoggingUiBridge {
    fn set_hud_phase(&self, phase: HudPhase) {
        match &phase {
            HudPhase::Error(msg) => tracing::warn!(hud_error = %msg, "HUD phase -> Error"),
            HudPhase::Done {
                total_ms,
                word_count,
            } => info!(total_ms, word_count, "HUD phase -> Done"),
            _ => debug!(?phase, "HUD phase updated"),
        }
    }

    fn push_audio_level(&self, _frame: AudioLevelFrame) {}

    fn set_streaming_preview(&self, text: &str) {
        debug!(preview = %text, "HUD streaming preview updated");
    }

    fn set_tray_status(&self, status: TrayStatus) {
        info!(?status, "Tray status updated");
    }
}

/// In-memory recording UI bridge for deterministic unit & integration testing.
#[derive(Debug, Default)]
pub struct MockUiBridge {
    pub hud_phases: Mutex<Vec<HudPhase>>,
    pub previews: Mutex<Vec<String>>,
    pub tray_statuses: Mutex<Vec<TrayStatus>>,
    pub context_badges: Mutex<Vec<(String, bool)>>,
    pub level_frames_seen: Mutex<usize>,
}

impl UiBridge for MockUiBridge {
    fn set_hud_phase(&self, phase: HudPhase) {
        self.hud_phases.lock().push(phase);
    }

    fn push_audio_level(&self, _frame: AudioLevelFrame) {
        *self.level_frames_seen.lock() += 1;
    }

    fn set_streaming_preview(&self, text: &str) {
        self.previews.lock().push(text.to_string());
    }

    fn set_tray_status(&self, status: TrayStatus) {
        self.tray_statuses.lock().push(status);
    }

    fn set_context_badge(&self, badge: &str, private_shielded: bool) {
        self.context_badges
            .lock()
            .push((badge.to_string(), private_shielded));
    }
}
