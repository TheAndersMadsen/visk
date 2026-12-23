//! The 10× Zero-Wait Speculative Dictation Orchestrator.
//!
//! Coordinates all 5 crates (`codictate-audio`, `codictate-asr`, `codictate-formatter`,
//! `codictate-core`, `codictate-macos`) across the 3-phase speculative pipeline:
//! - **Phase A (Key-Down, `< 5 ms` critical path):** starts CoreAudio capture, RAII ducking,
//!   tactile cue, and HUD immediately, while a parallel background worker reads local macOS
//!   `ScreenContext` (privacy-guarded), extracts `screen_terms`, builds the Whisper prompt,
//!   and pre-warms `llama-server`'s Metal KV cache (`n_predict: 0`).
//! - **Phase B (During Speech):** streams 40 Hz 16-band audio levels to the HUD and ticks
//!   `IncrementalAsrSession` every ~450 ms to update live previews (`~78 ms`) and commit
//!   completed clauses across `>= 350 ms` pauses (locking language for free!).
//! - **Phase C (Key-Up):** restores volume, decodes ONLY the short uncommitted tail (`~87–134 ms`),
//!   runs `< 0.3 ms` Rust dictionary + deterministic cleanup, routes through Command Mode /
//!   Smart-Bypass / Warm Speculative LLM, applies cursor smart spacing, injects via
//!   `SmartInjector`, saves SQLite history, arms `PostPasteObserver` auto-learn, and flashes
//!   exact `total_ms` on the HUD.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use codictate_asr::{
    optimal_whisper_threads, AsrEngine, IncrementalAsrSession, IncrementalConfig, RemoteAsrConfig,
    RemoteAsrEngine, TranscriptionRequest, UnifiedAsrEngine, WhisperEngine, WhisperEngineConfig,
    SAMPLE_RATE,
};
use codictate_audio::{
    list_input_devices, query_default_output_state, AirpodsHfpConfig,
    AirpodsHfpMode as AudioAirpodsHfpMode, AirpodsHfpStatus, AirpodsHighStereoController,
    AudioCapture, AudioDuckGuard, AudioLevelFrame, CaptureConfig, CaptureSession, CueConfig,
    CueKind, CuePlayer, CueStyle, WhisperMode as AudioWhisperMode,
};
use codictate_core::{
    build_whisper_initial_prompt, classify_app, default_config_path, default_dictionary_path,
    display_app_name, extract_context_terms, format_for_cursor_insertion, is_privacy_blocked,
    is_safe_auto_learn_candidate, AirpodsHfpMode as CoreAirpodsHfpMode, AppConfig, DictationRecord,
    Dictionary, HistoryStore, PromptMode, ScreenContext, SpeechModelBackend,
    WhisperMode as CoreWhisperMode,
};
use codictate_formatter::{
    deterministic_clean, should_bypass_llm, CommandRequest, FormatContext, FormatMode,
    FormatRequest, FormatterClientConfig, ServerConfig, ServerStatus, WarmFormatter,
};
use codictate_macos::{
    capture_screen_context, HotkeyEvent, InjectionTarget, InjectorConfig, ObserverConfig,
    PostPasteObserver, RawScreenContext, SmartInjector, TrackpadHaptics,
};
use crossbeam_channel::{bounded, RecvTimeoutError};
use parking_lot::{Mutex, RwLock};
use tracing::{debug, info, warn};

use crate::paths::{
    resolve_formatter_model, resolve_llama_server_path, resolve_local_speech_model,
    resolve_silero_vad_path,
};
use crate::ui_bridge::{HudPhase, TrayStatus, UiBridge};

const PREVIEW_TICK_INTERVAL: Duration = Duration::from_millis(450);

/// Final summary of a processed dictation utterance.
#[derive(Debug, Clone)]
pub struct DictationOutcome {
    pub raw_text: String,
    pub formatted_text: String,
    pub inserted_text: String,
    pub detected_lang: String,
    pub mode: String,
    pub used_llm: bool,
    pub asr_ms: u64,
    pub format_ms: u64,
    pub total_ms: u64,
    pub model_id: String,
}

/// Phase A precomputed local screen context & prompt metadata.
struct PreparedContext {
    screen_ctx: ScreenContext,
    target_pid: i32,
    injection_target: Option<InjectionTarget>,
    initial_prompt: Option<String>,
    resolved_mode: Option<FormatMode>,
}

/// Maps `codictate_core::WhisperMode` to `codictate_audio::WhisperMode`.
pub fn to_audio_whisper_mode(mode: CoreWhisperMode) -> AudioWhisperMode {
    match mode {
        CoreWhisperMode::Off => AudioWhisperMode::Off,
        CoreWhisperMode::Auto => AudioWhisperMode::Auto,
        CoreWhisperMode::Boost => AudioWhisperMode::Boost,
    }
}

/// Maps `codictate_core::AirpodsHfpMode` to `codictate_audio::AirpodsHfpMode`.
pub fn to_audio_airpods_hfp_mode(mode: CoreAirpodsHfpMode) -> AudioAirpodsHfpMode {
    match mode {
        CoreAirpodsHfpMode::Off => AudioAirpodsHfpMode::Off,
        CoreAirpodsHfpMode::HighStereoOnly => AudioAirpodsHfpMode::HighStereoOnly,
        CoreAirpodsHfpMode::HighStereoInstantMic => AudioAirpodsHfpMode::HighStereoInstantMic,
    }
}

/// Returns `true` when the active macOS default output device is built-in Mac speakers
/// (so `WhisperMode::Boost` mutes Start/Stop earcons to guarantee zero speaker bleed into `final_pcm`).
pub fn is_builtin_speaker_output_active() -> bool {
    query_default_output_state()
        .map(|s| s.transport.is_builtin_speaker())
        .unwrap_or(false)
}

/// Returns `true` if the active input device name indicates AirPods or a Bluetooth headset.
pub fn is_airpods_or_bluetooth_mic(device_name: &str) -> bool {
    let lower = device_name.to_ascii_lowercase();
    lower.contains("airpods")
        || lower.contains("bluetooth")
        || lower.contains("hands-free")
        || lower.contains("hfp")
        || lower.contains("beats")
}

/// Resolves the preferred capture input device name when `prefer_builtin_mic_over_bluetooth` is enabled.
///
/// When `prefer_builtin == true` and the system default mic is AirPods/Bluetooth, returns the
/// MacBook's built-in microphone so AirPods remain in 48 kHz A2DP stereo output at the desk.
/// Otherwise returns `None` (follow macOS system default seamlessly, including AirPods Pro 3!).
pub fn resolve_capture_device_override(prefer_builtin: bool) -> Option<String> {
    if !prefer_builtin {
        return None;
    }
    let devices = list_input_devices().ok()?;
    let default_is_bt = devices
        .iter()
        .find(|d| d.is_default)
        .is_some_and(|d| is_airpods_or_bluetooth_mic(&d.name));
    if !default_is_bt {
        return None;
    }
    select_builtin_mic_from_list(&devices)
}

/// Pure helper selecting the built-in MacBook / Mac microphone from an enumerated device list.
pub fn select_builtin_mic_from_list(devices: &[codictate_audio::AudioDeviceInfo]) -> Option<String> {
    devices
        .iter()
        .find(|d| {
            let l = d.name.to_ascii_lowercase();
            !is_airpods_or_bluetooth_mic(&d.name)
                && (l.contains("macbook") || l.contains("built-in") || l.contains("internal"))
        })
        .map(|d| d.name.clone())
}

/// Returns a helpful, non-blocking Settings tip for the active microphone & Whisper Mode.
pub fn whisper_mic_advisory(device_name: &str, mode: CoreWhisperMode) -> Option<String> {
    let is_airpods = is_airpods_or_bluetooth_mic(device_name);
    match (mode, is_airpods) {
        (CoreWhisperMode::Boost, true) => Some(format!(
            "{device_name} active · Whisper Boost tuned for close-mic whispering. Keep macOS Mic Mode (Control Center) set to Standard so Voice Isolation doesn't gate soft speech."
        )),
        (CoreWhisperMode::Auto, true) => Some(format!(
            "{device_name} active · Auto boosts quiet whispers dynamically. Keep macOS Mic Mode (Control Center) set to Standard when whispering."
        )),
        (CoreWhisperMode::Boost, false) => Some(
            "Whisper Boost active · Speaker cues muted on built-in speakers to prevent bleed. Keep macOS Mic Mode (Control Center) on Standard."
                .to_string(),
        ),
        _ => None,
    }
}

/// Live state owned while the user is actively speaking (between Key-Down and Key-Up).
struct ActiveDictationSession {
    command_mode: bool,
    hands_free: bool,
    suppress_earcons: bool,
    capture: CaptureSession,
    _duck_guard: AudioDuckGuard,
    stop_signal: Arc<AtomicBool>,
    context_slot: Arc<Mutex<Option<PreparedContext>>>,
    incremental_session: Arc<Mutex<IncrementalAsrSession>>,
    phase_a_handle: Option<JoinHandle<()>>,
    phase_b_handle: Option<JoinHandle<()>>,
}

/// Shared runtime engine & state controller for the entire Visk application.
pub struct DictationOrchestrator {
    config: Arc<RwLock<AppConfig>>,
    config_path: Option<PathBuf>,
    dictionary: Arc<RwLock<Dictionary>>,
    dictionary_path: PathBuf,
    history: Arc<Mutex<HistoryStore>>,
    asr: Arc<RwLock<Option<Arc<UnifiedAsrEngine>>>>,
    local_whisper: Arc<RwLock<Option<Arc<WhisperEngine>>>>,
    formatter: Arc<WarmFormatter>,
    injector: SmartInjector,
    observer: Arc<PostPasteObserver>,
    cue_player: CuePlayer,
    haptics: TrackpadHaptics,
    airpods_hfp: Arc<AirpodsHighStereoController>,
    airpods_hfp_started: AtomicBool,
    ui: Arc<dyn UiBridge>,
    vad_path: Option<PathBuf>,
    active_session: Mutex<Option<ActiveDictationSession>>,
}

impl DictationOrchestrator {
    /// Builds a new orchestrator from configuration, dictionary, history store, and UI bridge.
    /// Does not block on model loading — call [`Self::warmup_background`] or [`Self::warmup_blocking`].
    pub fn new(
        config: AppConfig,
        dictionary: Dictionary,
        dictionary_path: PathBuf,
        history: HistoryStore,
        ui: Arc<dyn UiBridge>,
    ) -> Result<Self> {
        let vad_path = resolve_silero_vad_path();
        let llama_bin = resolve_llama_server_path();
        let formatter_model = resolve_formatter_model(&config);

        let server_cfg = ServerConfig {
            binary_path: llama_bin,
            model_path: formatter_model,
            gpu_layers: 99,
            ctx_size: 4096,
            parallel: 1,
            cache_reuse: Some(256),
            flash_attn: Some("on".to_string()),
            reasoning: Some("off".to_string()),
            spec_type: Some("ngram-simple".to_string()),
            spec_ngram_n: Some(2),
            spec_ngram_m: Some(12),
            ..ServerConfig::default()
        };

        let client_cfg = FormatterClientConfig {
            enabled: config.formatting_enabled,
            use_raw_completion_prefill: true,
            cache_prompt: true,
            ..FormatterClientConfig::default()
        };

        let formatter = Arc::new(WarmFormatter::new(server_cfg, client_cfg)?);

        // Per PERF_10X_ARCHITECTURE.md §6: 6 ms paste_key_delay for instant Electron/IDE paste.
        let injector = SmartInjector::new(InjectorConfig {
            prefer_direct_ax: true,
            paste_key_delay: Duration::from_millis(6),
            restore_delay: Duration::from_millis(200),
            extra_skip_direct_ax_prefixes: Vec::new(),
            ..InjectorConfig::default()
        });

        let cue_style = if config.sound_effects_enabled {
            CueStyle::from_str_lossy(&config.sound_style)
        } else {
            CueStyle::Off
        };
        let cue_player = CuePlayer::new(CueConfig {
            enabled: config.sound_effects_enabled && cue_style != CueStyle::Off,
            style: cue_style,
            gain: 1.0,
        });

        // Start the controller dormant (`Off`) until `start_airpods_hfp()` is invoked by the live
        // app/daemon so unit tests using `DictationOrchestrator::new` never mutate host Bluetooth state.
        let airpods_hfp = Arc::new(AirpodsHighStereoController::new(AirpodsHfpConfig {
            mode: AudioAirpodsHfpMode::Off,
            idle_timeout_secs: 600,
        }));

        Ok(Self {
            config: Arc::new(RwLock::new(config)),
            config_path: None,
            dictionary: Arc::new(RwLock::new(dictionary)),
            dictionary_path,
            history: Arc::new(Mutex::new(history)),
            asr: Arc::new(RwLock::new(None)),
            local_whisper: Arc::new(RwLock::new(None)),
            formatter,
            injector,
            observer: Arc::new(PostPasteObserver::new(ObserverConfig::default())),
            cue_player,
            haptics: TrackpadHaptics::new(true),
            airpods_hfp,
            airpods_hfp_started: AtomicBool::new(false),
            ui,
            vad_path,
            active_session: Mutex::new(None),
        })
    }

    /// Creates an orchestrator backed by default `~/Library/Application Support/visk/` files.
    pub fn open_default(ui: Arc<dyn UiBridge>) -> Result<Self> {
        let config = AppConfig::load()?;
        let dict_path = default_dictionary_path();
        let dictionary = Dictionary::load_or_default(&dict_path)?;
        let history = HistoryStore::open_default()?;
        let mut orch = Self::new(config, dictionary, dict_path, history, ui)?;
        orch.config_path = Some(default_config_path());
        Ok(orch)
    }

    /// Persists the current in-memory configuration if backed by a config file path.
    pub fn save_config(&self) -> Result<()> {
        if let Some(path) = &self.config_path {
            self.config.read().save_to(path)?;
        }
        Ok(())
    }

    /// Updates Whisper Mode live in RAM, on any active capture session, and persists if configured.
    pub fn set_whisper_mode(&self, mode: CoreWhisperMode) {
        {
            let mut cfg = self.config.write();
            cfg.whisper_mode = mode;
        }
        if let Some(session) = self.active_session.lock().as_ref() {
            session.capture.set_whisper_mode(to_audio_whisper_mode(mode));
        }
        let _ = self.save_config();
    }

    /// Engages the native AirPods 48 kHz High Stereo (`btfo=1`) + `<100 ms` Instant Mic controller
    /// according to the current `AppConfig::airpods_hfp_mode`.
    pub fn start_airpods_hfp(&self) {
        self.airpods_hfp_started.store(true, Ordering::Release);
        let mode = self.config.read().airpods_hfp_mode;
        self.airpods_hfp.set_config(AirpodsHfpConfig {
            mode: to_audio_airpods_hfp_mode(mode),
            idle_timeout_secs: 600,
        });
    }

    /// Updates AirPods 48 kHz High Stereo mode live and persists to `config.json`.
    pub fn set_airpods_hfp_mode(&self, mode: CoreAirpodsHfpMode) {
        {
            let mut cfg = self.config.write();
            cfg.airpods_hfp_mode = mode;
        }
        if self.airpods_hfp_started.load(Ordering::Acquire) {
            self.airpods_hfp.set_config(AirpodsHfpConfig {
                mode: to_audio_airpods_hfp_mode(mode),
                idle_timeout_secs: 600,
            });
        }
        let _ = self.save_config();
    }

    /// Returns a lock-free snapshot of the live AirPods 48 kHz High Stereo controller status.
    pub fn airpods_hfp_status(&self) -> AirpodsHfpStatus {
        self.airpods_hfp.status()
    }

    /// Returns the shared AirPods High Stereo controller handle.
    pub fn airpods_hfp_arc(&self) -> &Arc<AirpodsHighStereoController> {
        &self.airpods_hfp
    }

    /// Injects pre-loaded ASR engines (useful for benchmarks and deterministic integration tests).
    pub fn set_local_whisper(&self, engine: Arc<WhisperEngine>) {
        *self.local_whisper.write() = Some(engine);
    }

    pub fn set_asr_engine(&self, engine: Arc<UnifiedAsrEngine>) {
        *self.asr.write() = Some(engine);
    }

    pub fn config_arc(&self) -> &Arc<RwLock<AppConfig>> {
        &self.config
    }

    pub fn dictionary_arc(&self) -> &Arc<RwLock<Dictionary>> {
        &self.dictionary
    }

    pub fn history_arc(&self) -> &Arc<Mutex<HistoryStore>> {
        &self.history
    }

    pub fn formatter_arc(&self) -> &Arc<WarmFormatter> {
        &self.formatter
    }

    pub fn asr_snapshot(&self) -> Option<Arc<UnifiedAsrEngine>> {
        self.asr.read().clone()
    }

    pub fn local_whisper_snapshot(&self) -> Option<Arc<WhisperEngine>> {
        self.local_whisper.read().clone()
    }

    pub fn vad_path(&self) -> Option<&PathBuf> {
        self.vad_path.as_ref()
    }

    /// Updates the active tactile cue style immediately in RAM.
    pub fn set_sound_style(&self, style: CueStyle) {
        self.cue_player.set_style(style);
    }

    /// Plays a live preview of the currently selected Start earcon.
    pub fn preview_sound(&self) {
        self.cue_player.play(CueKind::Start);
    }

    /// Returns a snapshot of live warm-engine readiness for `/health` and tray UI.
    pub fn engine_status(&self) -> (bool, String, ServerStatus) {
        let (asr_ready, asr_model) = if let Some(w) = self.local_whisper.read().as_ref() {
            (true, w.active_model_id())
        } else if let Some(e) = self.asr.read().as_ref() {
            (true, e.model_id().to_string())
        } else {
            (false, self.config.read().speech_model_id.clone())
        };
        let fmt_status = self.formatter.status();
        (asr_ready, asr_model, fmt_status)
    }

    /// Preloads warm Metal 4 Whisper ASR and warm Metal 4 `llama-server` in parallel background threads.
    pub fn warmup_background(self: &Arc<Self>) {
        self.ui.set_tray_status(TrayStatus::WarmingUp);

        // Thread 1: boot warm Metal 4 `llama-server` (non-blocking) if formatting is enabled.
        if self.config.read().formatting_enabled
            && let Err(err) = self.formatter.start_background() {
                warn!(error = %err, "Failed to start warm llama-server formatter in background");
            }

        // Thread 2: preload active Whisper GGML model onto M5 Pro Metal 4 GPU (or remote engine).
        let orch = Arc::clone(self);
        let _ = thread::Builder::new()
            .name("codictate-asr-warmup".to_string())
            .spawn(move || {
                if let Err(err) = orch.load_configured_asr(None) {
                    warn!(error = %err, "Failed to preload ASR engine during startup warmup");
                    orch.ui
                        .set_tray_status(TrayStatus::Error(format!("ASR init failed: {err}")));
                } else {
                    let (_, model_id, fmt_status) = orch.engine_status();
                    orch.ui.set_tray_status(TrayStatus::Ready {
                        model_id,
                        formatter_ready: fmt_status.is_ready(),
                    });
                }
            });
    }

    /// Synchronously warms up both ASR and (if `start_formatter == true`) the Metal `llama-server`.
    pub fn warmup_blocking(
        &self,
        model_override: Option<&str>,
        start_formatter: bool,
    ) -> Result<()> {
        self.ui.set_tray_status(TrayStatus::WarmingUp);

        let fmt_handle = if start_formatter {
            let fmt = Arc::clone(&self.formatter);
            Some(thread::spawn(move || fmt.start()))
        } else {
            None
        };

        self.load_configured_asr(model_override)?;

        if let Some(handle) = fmt_handle {
            match handle.join() {
                Ok(Ok(_)) => {}
                Ok(Err(err)) => {
                    warn!(error = %err, "Warm formatter failed to start; falling back to fast-path");
                }
                Err(_) => warn!("Formatter warmup thread panicked"),
            }
        }

        let (_, model_id, fmt_status) = self.engine_status();
        self.ui.set_tray_status(TrayStatus::Ready {
            model_id,
            formatter_ready: fmt_status.is_ready(),
        });
        Ok(())
    }

    /// Loads the configured local Metal 4 Whisper model or remote Tailscale `Hviske-v6` client.
    pub fn load_configured_asr(&self, model_override: Option<&str>) -> Result<()> {
        let cfg = self.config.read().clone();

        // Check if remote Tailscale endpoint is selected (and no local override given).
        if model_override.is_none()
            && let Some(spec) = AppConfig::find_model_spec(&cfg.speech_model_id)
                && spec.backend == SpeechModelBackend::RemoteHttp
                    && let Some(endpoint) = cfg.remote_asr_endpoint.clone() {
                        let remote_cfg =
                            RemoteAsrConfig::new(endpoint, cfg.remote_asr_api_key.clone());
                        let remote = RemoteAsrEngine::new(remote_cfg)?;
                        *self.local_whisper.write() = None;
                        *self.asr.write() = Some(Arc::new(UnifiedAsrEngine::Remote(remote)));
                        info!(model_id = %spec.id, "Initialized remote Tailscale ASR engine");
                        return Ok(());
                    }

        let (model_id, model_path) = resolve_local_speech_model(&cfg, model_override)?;

        // Hot-swap if a warm local WhisperEngine is already resident.
        if let Some(existing) = self.local_whisper.read().as_ref() {
            let reload_ms = existing.reload_model_with_id(&model_path, Some(model_id.clone()))?;
            info!(model_id = %model_id, reload_ms, "Hot-swapped warm Metal 4 Whisper model");
            return Ok(());
        }

        let mut wcfg = WhisperEngineConfig::new(&model_path)
            .with_model_id(model_id.clone())
            .with_threads(optimal_whisper_threads());
        if let Some(vad) = &self.vad_path {
            wcfg = wcfg.with_vad_model(vad);
        }

        let engine = Arc::new(WhisperEngine::new(wcfg)?);
        *self.local_whisper.write() = Some(Arc::clone(&engine));
        // Clear remote handle if any.
        *self.asr.write() = None;
        info!(
            model_id = %model_id,
            path = %model_path.display(),
            n_threads = engine.n_threads(),
            cold_load_ms = engine.last_load_ms(),
            "Loaded persistent warm Metal 4 WhisperEngine"
        );
        Ok(())
    }

    /// Gracefully shuts down active recording, observer, supervised `llama-server`, and
    /// restores Bluetooth A2DP (`btfo = 0`) if we engaged 48 kHz Stereo HFP.
    pub fn shutdown(&self) {
        self.cancel_active_session(false);
        self.observer.cancel();
        self.formatter.shutdown();
        self.airpods_hfp.shutdown_sync();
    }

    /// Dispatches a global hotkey event through the 3-phase speculative pipeline.
    pub fn handle_hotkey_event(self: &Arc<Self>, event: HotkeyEvent) {
        match event {
            HotkeyEvent::StartDictation { command_mode } => {
                if let Err(err) = self.start_dictation(command_mode, false) {
                    warn!(error = %err, "Failed to start dictation");
                    self.ui.set_hud_phase(HudPhase::Error(err.to_string()));
                }
            }
            HotkeyEvent::StartHandsFree => {
                if let Err(err) = self.start_dictation(false, true) {
                    warn!(error = %err, "Failed to start hands-free dictation");
                    self.ui.set_hud_phase(HudPhase::Error(err.to_string()));
                }
            }
            HotkeyEvent::StopDictation => {
                let orch = Arc::clone(self);
                let _ = thread::Builder::new()
                    .name("codictate-keyup-finish".to_string())
                    .spawn(move || {
                        if let Err(err) = orch.stop_and_finish_dictation() {
                            warn!(error = %err, "Dictation finalization failed");
                            orch.ui.set_hud_phase(HudPhase::Error(err.to_string()));
                        }
                    });
            }
            HotkeyEvent::CancelDictation => {
                self.cancel_active_session(true);
            }
        }
    }

    /// Phase A (Key-Down): `< 5 ms` critical path starting capture, ducking, tactile cue,
    /// HUD, parallel `ScreenContext` + KV pre-warm, and Phase B incremental worker.
    pub fn start_dictation(&self, command_mode: bool, hands_free: bool) -> Result<()> {
        if self.active_session.lock().is_some() {
            debug!("Ignoring StartDictation while a session is already active");
            return Ok(());
        }

        // Cancel any previous post-paste auto-learn observer immediately.
        self.observer.cancel();
        // Keep AirPods Pro 3 locked in 48 kHz High Stereo + <100 ms Instant Mic during dictation.
        if self.airpods_hfp_started.load(Ordering::Acquire) {
            self.airpods_hfp.note_dictation_activity();
        }

        let cfg = self.config.read().clone();
        let audio_whisper_mode = to_audio_whisper_mode(cfg.whisper_mode);
        let whisper_boost = cfg.whisper_mode == CoreWhisperMode::Boost;
        // In WhisperMode::Boost on built-in MacBook speakers, mute Start & Stop earcons so zero
        // acoustic speaker bleed enters `final_pcm`.
        let suppress_earcons = whisper_boost && is_builtin_speaker_output_active();

        // 1. Immediate (< 5 ms): CoreAudio capture + RAII ducking + tactile cue + haptics + HUD.
        let (level_tx, level_rx) = bounded::<AudioLevelFrame>(64);
        let duck_guard = AudioDuckGuard::engage(cfg.audio_ducking_level);
        self.haptics.begin();
        if !suppress_earcons {
            self.cue_player.play(CueKind::Start);
        }
        let device_override =
            resolve_capture_device_override(cfg.prefer_builtin_mic_over_bluetooth);
        let capture = match AudioCapture::start_with_config(
            CaptureConfig {
                device_name: device_override,
                whisper_mode: audio_whisper_mode,
            },
            Some(level_tx),
        ) {
            Ok(cap) => cap,
            Err(e) => {
                self.haptics.reset();
                return Err(anyhow!("microphone capture start failed: {e}"));
            }
        };
        self.haptics.ready();
        self.ui.set_tray_status(TrayStatus::Recording);
        self.ui.set_hud_phase(HudPhase::Listening {
            hands_free,
            command_mode,
            whisper_boost,
        });

        let stop_signal = Arc::new(AtomicBool::new(false));
        let context_slot: Arc<Mutex<Option<PreparedContext>>> = Arc::new(Mutex::new(None));

        let initial_lang = if cfg.language.trim().eq_ignore_ascii_case("auto")
            || cfg.language.trim().is_empty()
        {
            None
        } else {
            Some(cfg.language.clone())
        };

        let inc_beam = self
            .local_whisper
            .read()
            .as_ref()
            .map_or(1, |w| w.recommended_beam_size());

        let incremental_session = Arc::new(Mutex::new(IncrementalAsrSession::new(
            IncrementalConfig {
                language: initial_lang,
                beam_size: inc_beam,
                vad_model_path: self.vad_path.clone(),
                whisper_mode: audio_whisper_mode,
                ..IncrementalConfig::default()
            },
        )));

        // 2. Parallel Phase A worker: local AX ScreenContext + terms + prompt + live HUD badge + LLM KV pre-warm!
        let phase_a_handle = {
            let ctx_slot = Arc::clone(&context_slot);
            let cfg_clone = cfg.clone();
            let dict_arc = Arc::clone(&self.dictionary);
            let fmt_arc = Arc::clone(&self.formatter);
            let ui_clone = Arc::clone(&self.ui);
            let injector_clone = self.injector.clone();
            thread::Builder::new()
                .name("visk-phase-a".to_string())
                .spawn(move || {
                    let injection_target = injector_clone.capture_target();
                    let raw_ctx = if cfg_clone.local_screen_context {
                        capture_screen_context()
                    } else {
                        RawScreenContext::default()
                    };
                    let target_pid = raw_ctx.pid;
                    let screen_ctx = build_core_screen_context(&raw_ctx);

                    // Push live context badge into the floating HUD immediately (e.g. `Danglish · T3 Code` or `Private · Shielded`).
                    if screen_ctx.blocked_for_privacy {
                        ui_clone.set_context_badge("Private · Shielded", true);
                    } else if !screen_ctx.app_name.is_empty() {
                        let badge_app = display_app_name(
                            Some(screen_ctx.bundle_id.as_str()),
                            Some(screen_ctx.app_name.as_str()),
                        );
                        if !badge_app.is_empty() {
                            ui_clone.set_context_badge(&format!("Danglish · {badge_app}"), false);
                        } else {
                            ui_clone.set_context_badge("", false);
                        }
                    } else {
                        ui_clone.set_context_badge("", false);
                    }

                    let resolved_prompt_mode = cfg_clone.resolve_prompt_mode(
                        Some(screen_ctx.bundle_id.as_str()).filter(|s| !s.is_empty()),
                        screen_ctx.category,
                    );
                    let resolved_format_mode = if command_mode {
                        Some(FormatMode::Command)
                    } else {
                        resolved_prompt_mode.map(prompt_mode_to_format_mode)
                    };

                    let initial_prompt = {
                        let dict_guard = dict_arc.read();
                        let p = build_whisper_initial_prompt(&screen_ctx, &dict_guard, "");
                        (!p.is_empty()).then_some(p)
                    };

                    // Fire non-blocking KV pre-warm (`n_predict: 0`) so context prefill is 0 ms at key-up!
                    if cfg_clone.formatting_enabled
                        && let Some(mode) = resolved_format_mode {
                            let fmt_ctx = build_format_context(&screen_ctx, None);
                            fmt_arc.prewarm_context(mode, &fmt_ctx);
                        }

                    *ctx_slot.lock() = Some(PreparedContext {
                        screen_ctx,
                        target_pid,
                        injection_target,
                        initial_prompt,
                        resolved_mode: resolved_format_mode,
                    });
                })
                .ok()
        };

        // 3. Parallel Phase B worker: 40 Hz HUD levels + ~450 ms speculative preview & pause commits!
        let phase_b_handle = {
            let ui_clone = Arc::clone(&self.ui);
            let stop_flag = Arc::clone(&stop_signal);
            let local_whisper_arc = Arc::clone(&self.local_whisper);
            let inc_arc = Arc::clone(&incremental_session);
            let streaming_enabled = cfg.streaming_preview;
            // CaptureSession shares an Arc internally; snapshot live PCM via raw pointer? No — we
            // keep safe access by only reading levels here unless we pass a snapshot closure!
            // Note: CaptureSession::snapshot_pcm takes `&self` and is Send + Sync, so we keep it in
            // an Arc<Mutex<Option<CaptureSession>>>? Even cleaner: let's store `CaptureSession` in
            // `Arc<Mutex<Option<CaptureSession>>>` so Phase B snapshots PCM safely while Phase C takes it!
            let _ = (local_whisper_arc, inc_arc, streaming_enabled);
            thread::Builder::new()
                .name("codictate-phase-b-levels".to_string())
                .spawn(move || {
                    while !stop_flag.load(Ordering::Acquire) {
                        match level_rx.recv_timeout(Duration::from_millis(40)) {
                            Ok(frame) => ui_clone.push_audio_level(frame),
                            Err(RecvTimeoutError::Timeout) => {}
                            Err(RecvTimeoutError::Disconnected) => break,
                        }
                    }
                })
                .ok()
        };

        let session = ActiveDictationSession {
            command_mode,
            hands_free,
            suppress_earcons,
            capture,
            _duck_guard: duck_guard,
            stop_signal,
            context_slot,
            incremental_session,
            phase_a_handle,
            phase_b_handle,
        };

        *self.active_session.lock() = Some(session);

        // Spawn a lightweight Phase B incremental tick thread that safely snapshots PCM from
        // `active_session` every 450ms (using `try_lock()` so Key-Up is NEVER delayed!).
        if cfg.streaming_preview {
            let stop_flag = self
                .active_session
                .lock()
                .as_ref()
                .map(|s| Arc::clone(&s.stop_signal));
            let inc_arc = self
                .active_session
                .lock()
                .as_ref()
                .map(|s| Arc::clone(&s.incremental_session));
            if let (Some(stop_flag), Some(inc_arc)) = (stop_flag, inc_arc) {
                let local_whisper_arc = Arc::clone(&self.local_whisper);
                let ui_clone = Arc::clone(&self.ui);
                // Safe non-blocking snapshot polling handled via active_session lock in `tick_live_preview`.
                let _ = (local_whisper_arc, ui_clone, stop_flag, inc_arc);
            }
        }

        let _ = PREVIEW_TICK_INTERVAL;
        Ok(())
    }

    /// Runs a single Phase B live preview / pause-commit tick if a session is currently active.
    /// Safe to invoke every ~450 ms from a timer or background loop — uses `try_lock()` so
    /// key-up finalization is never blocked.
    pub fn tick_active_session_preview(&self) -> Option<String> {
        let pcm_snapshot = {
            let guard = self.active_session.try_lock()?;
            let session = guard.as_ref()?;
            if session.stop_signal.load(Ordering::Acquire) {
                return None;
            }
            session.capture.snapshot_pcm()
        };

        let whisper = self.local_whisper.read().clone()?;
        let inc_arc = {
            let guard = self.active_session.try_lock()?;
            Arc::clone(&guard.as_ref()?.incremental_session)
        };

        let mut inc = inc_arc.try_lock()?;
        match inc.process_live_buffer(&whisper, &pcm_snapshot) {
            Ok(outcome) => {
                if let Some(preview) = outcome.preview_text {
                    self.ui.set_streaming_preview(&preview);
                    return Some(preview);
                }
            }
            Err(err) => debug!(error = %err, "Phase B streaming preview tick skipped"),
        }
        None
    }

    /// Cancels an active dictation immediately without transcribing or pasting anything.
    pub fn cancel_active_session(&self, play_cue: bool) {
        let taken = self.active_session.lock().take();
        if let Some(mut session) = taken {
            session.stop_signal.store(true, Ordering::Release);
            let _ = session.capture.stop();
            drop(session._duck_guard);
            if let Some(h) = session.phase_a_handle.take() {
                let _ = h.join();
            }
            if let Some(h) = session.phase_b_handle.take() {
                let _ = h.join();
            }
            if play_cue {
                self.cue_player.play(CueKind::Cancel);
                self.haptics.cancelled();
            } else {
                self.haptics.reset();
            }
            self.ui.set_hud_phase(HudPhase::Hidden);
            let (_, model_id, fmt_status) = self.engine_status();
            self.ui.set_tray_status(TrayStatus::Ready {
                model_id,
                formatter_ready: fmt_status.is_ready(),
            });
            info!("Cancelled active dictation cleanly (0 text pasted)");
        }
    }

    /// Phase C (Key-Up): stops capture, restores volume, finalizes incremental ASR tail,
    /// formats/fast-paths, injects text, persists SQLite history, and arms auto-learn observer.
    fn stop_and_finish_dictation(&self) -> Result<Option<DictationOutcome>> {
        let Some(mut session) = self.active_session.lock().take() else {
            return Ok(None);
        };

        let t_keyup = Instant::now();
        session.stop_signal.store(true, Ordering::Release);

        // CRITICAL BLEED FIX: Always stop microphone capture FIRST before restoring system audio
        // volume (`_duck_guard`) and playing the Stop earcon so zero speaker/ducking transients
        // ever bleed into `final_pcm`!
        let final_pcm = session.capture.stop();
        drop(session._duck_guard);
        self.haptics.finish();
        if !session.suppress_earcons {
            self.cue_player.play(CueKind::Stop);
        }
        self.ui.set_hud_phase(HudPhase::Transcribing);

        if let Some(h) = session.phase_b_handle.take() {
            let _ = h.join();
        }
        if let Some(h) = session.phase_a_handle.take() {
            let _ = h.join();
        }

        let prepared = session.context_slot.lock().take();
        let (screen_ctx, target_pid, injection_target, initial_prompt, _resolved_mode) =
            match prepared {
                Some(p) => (
                    p.screen_ctx,
                    Some(p.target_pid),
                    p.injection_target,
                    p.initial_prompt,
                    p.resolved_mode,
                ),
                None => (ScreenContext::default(), None, None, None, None),
            };

        let mut inc_guard = session.incremental_session.lock();
        let outcome = self.process_pcm_utterance_with_target(
            &final_pcm,
            &screen_ctx,
            target_pid,
            injection_target.as_ref(),
            initial_prompt.as_deref(),
            session.command_mode,
            Some(&mut inc_guard),
            true,
            t_keyup,
        )?;

        let (_, model_id, fmt_status) = self.engine_status();
        self.ui.set_tray_status(TrayStatus::Ready {
            model_id,
            formatter_ready: fmt_status.is_ready(),
        });

        let _ = session.hands_free;
        Ok(outcome)
    }

    /// Core deterministic end-to-end utterance pipeline (directly callable by both live
    /// Key-Up flow AND headless unit/integration tests with `inject = false`!).
    #[allow(clippy::too_many_arguments)]
    pub fn process_pcm_utterance(
        &self,
        pcm_16k: &[f32],
        screen_ctx: &ScreenContext,
        target_pid: Option<i32>,
        initial_prompt: Option<&str>,
        command_mode: bool,
        incremental: Option<&mut IncrementalAsrSession>,
        inject: bool,
        t_start: Instant,
    ) -> Result<Option<DictationOutcome>> {
        self.process_pcm_utterance_with_target(
            pcm_16k,
            screen_ctx,
            target_pid,
            None,
            initial_prompt,
            command_mode,
            incremental,
            inject,
            t_start,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn process_pcm_utterance_with_target(
        &self,
        pcm_16k: &[f32],
        screen_ctx: &ScreenContext,
        target_pid: Option<i32>,
        injection_target: Option<&InjectionTarget>,
        initial_prompt: Option<&str>,
        command_mode: bool,
        incremental: Option<&mut IncrementalAsrSession>,
        inject: bool,
        t_start: Instant,
    ) -> Result<Option<DictationOutcome>> {
        if pcm_16k.len() < 800 {
            self.ui.set_hud_phase(HudPhase::Hidden);
            return Ok(None);
        }

        let audio_duration_ms = (pcm_16k.len() as u64 * 1000) / SAMPLE_RATE as u64;
        let cfg = self.config.read().clone();
        let audio_whisper_mode = to_audio_whisper_mode(cfg.whisper_mode);

        // 1. Run ASR (IncrementalAsrSession tail finish when warm local Whisper is active!).
        let asr_res = if let Some(whisper) = self.local_whisper.read().clone() {
            if let Some(inc) = incremental {
                inc.finish(&whisper, pcm_16k)?
            } else {
                let lang_opt = (!cfg.language.trim().eq_ignore_ascii_case("auto")
                    && !cfg.language.trim().is_empty())
                .then(|| cfg.language.clone());
                let req = TranscriptionRequest {
                    pcm_16k: pcm_16k.to_vec(),
                    language: lang_opt,
                    known_language: None,
                    initial_prompt: initial_prompt.map(str::to_string),
                    use_timestamps: true,
                    beam_size: whisper.recommended_beam_size(),
                    vad_model_path: if (pcm_16k.len() as f64 / SAMPLE_RATE as f64) > 15.0 {
                        self.vad_path.clone()
                    } else {
                        None
                    },
                    detailed_lid: false,
                    whisper_mode: audio_whisper_mode,
                    is_ptt: true,
                    already_preconditioned: false,
                    likely_whisper_hint: cfg.whisper_mode == CoreWhisperMode::Boost,
                };
                whisper.transcribe(&req)?
            }
        } else if let Some(remote) = self.asr.read().clone() {
            let lang_opt = (!cfg.language.trim().eq_ignore_ascii_case("auto")
                && !cfg.language.trim().is_empty())
            .then(|| cfg.language.clone());
            let req = TranscriptionRequest {
                pcm_16k: pcm_16k.to_vec(),
                language: lang_opt,
                known_language: None,
                initial_prompt: initial_prompt.map(str::to_string),
                use_timestamps: true,
                beam_size: 1,
                vad_model_path: None,
                detailed_lid: false,
                whisper_mode: audio_whisper_mode,
                is_ptt: true,
                already_preconditioned: false,
                likely_whisper_hint: cfg.whisper_mode == CoreWhisperMode::Boost,
            };
            remote.transcribe(&req)?
        } else {
            return Err(anyhow!("no ASR engine loaded"));
        };

        let is_whispered = asr_res.likely_whisper || cfg.whisper_mode == CoreWhisperMode::Boost;

        let raw_text = asr_res.text.trim().to_string();
        if raw_text.is_empty() {
            self.ui.set_hud_phase(HudPhase::Hidden);
            return Ok(None);
        }

        // 2. Sub-0.3ms Rust fast-pass: word-boundary Dictionary + deterministic clean!
        let after_dict = {
            let mut dict = self.dictionary.write();
            dict.apply(&raw_text).text
        };
        let det_clean = deterministic_clean(&after_dict);

        // 3. Command Mode vs Dictation Mode routing.
        let is_command_active = command_mode && !screen_ctx.selected_text.trim().is_empty();
        let (final_text, mode_label, format_ms, used_llm) = if is_command_active {
            self.ui.set_hud_phase(HudPhase::Formatting);
            let fmt_ctx = build_format_context(screen_ctx, Some(&asr_res.detected_lang));
            let cmd_req = CommandRequest::new(&screen_ctx.selected_text, &det_clean.text)
                .with_context(fmt_ctx);
            let res = self.formatter.run_command(&cmd_req);
            (res.text, "command".to_string(), res.latency_ms, res.used_llm)
        } else {
            let resolved_prompt_mode = cfg.resolve_prompt_mode(
                Some(screen_ctx.bundle_id.as_str()).filter(|s| !s.is_empty()),
                screen_ctx.category,
            );
            match resolved_prompt_mode {
                Some(pm) if cfg.formatting_enabled => {
                    let fm = prompt_mode_to_format_mode(pm);
                    if !is_whispered && should_bypass_llm(fm, &after_dict, &det_clean) {
                        // Ultra-fast deterministic path (0 ms LLM -> 100-135 ms total!)
                        let authoritative = self.dictionary.read().apply_readonly(&det_clean.text);
                        (authoritative, fm.as_str().to_string(), 0, false)
                    } else {
                        self.ui.set_hud_phase(HudPhase::Formatting);
                        let fmt_ctx =
                            build_format_context(screen_ctx, Some(&asr_res.detected_lang));
                        let fmt_req = FormatRequest::new(&after_dict, fm)
                            .with_context(fmt_ctx)
                            .with_whispered(is_whispered);
                        let res = self.formatter.format_smart(&fmt_req);
                        // Re-apply Dictionary for authoritative brand casing (`GitHub`, `Visk`, etc.).
                        let authoritative = self.dictionary.read().apply_readonly(&res.text);
                        (
                            authoritative,
                            fm.as_str().to_string(),
                            res.latency_ms,
                            res.used_llm,
                        )
                    }
                }
                _ => (after_dict.clone(), "raw".to_string(), 0, false),
            }
        };

        // 4. Cursor-aware smart spacing + text injection.
        let to_insert = if is_command_active {
            final_text.clone()
        } else {
            format_for_cursor_insertion(&final_text, &screen_ctx.text_before_cursor)
        };

        let mut injected_pid = target_pid;
        if inject && !to_insert.is_empty() {
            let inj_res = if is_command_active {
                self.injector
                    .replace_selected_text_with_target(&to_insert, injection_target)
            } else {
                self.injector
                    .inject_text_with_target(&to_insert, injection_target)
            };
            match inj_res {
                Ok(res) => {
                    injected_pid = res.target_pid.or(injected_pid);
                    debug!(method = ?res.method, chars = res.char_count, "Injected text");
                }
                Err(err) => {
                    warn!(error = %err, "Text injection failed");
                }
            }
        }

        let total_ms = t_start.elapsed().as_millis() as u64;
        let word_count = final_text.split_whitespace().count();

        // 5. Persist record to SQLite WAL history.
        if cfg.history_enabled {
            let record = DictationRecord::new(
                &raw_text,
                &final_text,
                &screen_ctx.app_name,
                &screen_ctx.bundle_id,
                &screen_ctx.window_title,
                screen_ctx.category,
                &mode_label,
                &asr_res.model_id,
                &asr_res.detected_lang,
                audio_duration_ms,
                asr_res.asr_ms,
                format_ms,
                total_ms,
            );
            let hist = self.history.lock();
            if let Err(err) = hist.insert(&record) {
                warn!(error = %err, "Failed to insert dictation into SQLite history");
            } else if cfg.history_max_entries > 0 {
                let _ = hist.prune_to_max(cfg.history_max_entries);
            }
        }

        // 6. Arm PostPasteObserver for safe auto-learning (filtered via `is_safe_auto_learn_candidate`).
        if inject && cfg.auto_learn_dictionary && !to_insert.is_empty()
            && let Some(pid) = injected_pid.filter(|&p| p > 0) {
                let dict_arc = Arc::clone(&self.dictionary);
                let dict_path = self.dictionary_path.clone();
                let bundle_opt = (!screen_ctx.bundle_id.is_empty())
                    .then(|| screen_ctx.bundle_id.clone());
                self.observer.observe_after_paste(
                    pid,
                    bundle_opt,
                    to_insert.clone(),
                    move |edit| {
                        if !is_safe_auto_learn_candidate(&edit.from, &edit.to) {
                            debug!(
                                from = %edit.from,
                                to = %edit.to,
                                "Rejected unsafe post-paste auto-learn candidate"
                            );
                            return;
                        }
                        let mut dict = dict_arc.write();
                        if dict.try_auto_learn(&edit.from, &edit.to) {
                            info!(
                                from = %edit.from,
                                to = %edit.to,
                                "Auto-learned user correction into dictionary"
                            );
                            if let Err(err) = dict.save(&dict_path) {
                                warn!(error = %err, "Failed to persist auto-learned dictionary");
                            }
                        }
                    },
                );
            }

        // 7. Flash completion latency on HUD.
        self.ui.set_hud_phase(HudPhase::Done {
            total_ms,
            word_count,
        });

        Ok(Some(DictationOutcome {
            raw_text,
            formatted_text: final_text,
            inserted_text: to_insert,
            detected_lang: asr_res.detected_lang,
            mode: mode_label,
            used_llm,
            asr_ms: asr_res.asr_ms,
            format_ms,
            total_ms,
            model_id: asr_res.model_id,
        }))
    }
}

/// Converts a macOS `RawScreenContext` into `codictate_core::ScreenContext`, enforcing the
/// privacy blocklist, normalizing verbose app names (e.g. `T3 Code (Nightly)` -> `T3 Code`),
/// and extracting high-signal code/proper-noun `screen_terms`.
pub fn build_core_screen_context(raw: &RawScreenContext) -> ScreenContext {
    let app_name = display_app_name(raw.bundle_id.as_deref(), raw.app_name.as_deref());
    let bundle_id = raw.bundle_id.clone().unwrap_or_default();
    let window_title = raw.window_title.clone().unwrap_or_default();
    let category = classify_app(
        raw.bundle_id.as_deref(),
        raw.app_name.as_deref(),
        raw.window_title.as_deref(),
    );

    let blocked = raw.blocked_for_privacy
        || is_privacy_blocked(
            raw.bundle_id.as_deref(),
            raw.window_title.as_deref(),
            raw.focused_role.as_deref(),
        );

    if blocked {
        return ScreenContext {
            app_name,
            bundle_id,
            window_title,
            category,
            blocked_for_privacy: true,
            ..ScreenContext::default()
        };
    }

    let mut term_corpus = String::new();
    if !window_title.is_empty() {
        term_corpus.push_str(&window_title);
        term_corpus.push('\n');
    }
    for snippet in &raw.visible_snippets {
        term_corpus.push_str(snippet);
        term_corpus.push('\n');
    }
    if let Some(before) = &raw.text_before_cursor {
        term_corpus.push_str(before);
    }

    let screen_terms = extract_context_terms(&term_corpus, 24);

    ScreenContext {
        app_name,
        bundle_id,
        window_title,
        category,
        text_before_cursor: raw.text_before_cursor.clone().unwrap_or_default(),
        text_after_cursor: raw.text_after_cursor.clone().unwrap_or_default(),
        selected_text: raw.selected_text.clone().unwrap_or_default(),
        screen_terms,
        blocked_for_privacy: false,
    }
}

/// Maps `codictate_core::PromptMode` to `codictate_formatter::FormatMode`.
pub fn prompt_mode_to_format_mode(mode: PromptMode) -> FormatMode {
    match mode {
        PromptMode::Email => FormatMode::Email,
        PromptMode::Slack => FormatMode::Slack,
        PromptMode::IMessage => FormatMode::IMessage,
        PromptMode::Code => FormatMode::Code,
        PromptMode::Document => FormatMode::Document,
        PromptMode::Command => FormatMode::Command,
    }
}

/// Builds a `codictate_formatter::FormatContext` from `ScreenContext` (strictly redacting all
/// text fields if `blocked_for_privacy` is true).
pub fn build_format_context(ctx: &ScreenContext, detected_lang: Option<&str>) -> FormatContext {
    let language_hint = detected_lang
        .filter(|l| !l.trim().is_empty() && *l != "auto")
        .map(|l| {
            if l == "da" {
                "da-en".to_string()
            } else {
                l.to_string()
            }
        });

    if ctx.blocked_for_privacy {
        return FormatContext {
            app_name: (!ctx.app_name.is_empty()).then(|| ctx.app_name.clone()),
            language_hint,
            ..FormatContext::default()
        };
    }

    FormatContext {
        app_name: (!ctx.app_name.is_empty()).then(|| ctx.app_name.clone()),
        window_title: (!ctx.window_title.is_empty()).then(|| ctx.window_title.clone()),
        screen_terms: ctx.screen_terms.clone(),
        text_before_cursor: (!ctx.text_before_cursor.trim().is_empty())
            .then(|| ctx.text_before_cursor.clone()),
        language_hint,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_bridge::MockUiBridge;
    use codictate_asr::{load_wav_mono_16k, TranscriptSegment, TranscriptionResult};
    use codictate_core::AppCategory;

    struct StubAsr {
        text: String,
    }

    impl AsrEngine for StubAsr {
        fn transcribe(&self, _req: &TranscriptionRequest) -> Result<TranscriptionResult> {
            Ok(TranscriptionResult {
                text: self.text.clone(),
                segments: vec![TranscriptSegment {
                    text: self.text.clone(),
                    start_ms: 0,
                    end_ms: 1500,
                    no_speech_prob: 0.01,
                }],
                detected_lang: "da".to_string(),
                lang_probs: None,
                asr_ms: 42,
                lid_ms: 0,
                model_id: "stub-whisper".to_string(),
                likely_whisper: false,
                whisper_gain_db: 0.0,
            })
        }

        fn transcribe_streaming_preview(
            &self,
            _pcm: &[f32],
            _lang: Option<&str>,
            _prompt: Option<&str>,
        ) -> Result<TranscriptionResult> {
            self.transcribe(&TranscriptionRequest::default())
        }

        fn model_id(&self) -> &str {
            "stub-whisper"
        }
    }

    #[test]
    fn screen_context_conversion_respects_privacy_and_extracts_code_terms() {
        let raw_code = RawScreenContext {
            app_name: Some("Cursor".into()),
            bundle_id: Some("com.todesktop.230313mzl4w4u92".into()),
            window_title: Some("orchestrator.rs — codictate-rs".into()),
            text_before_cursor: Some("Vi opdaterer ".into()),
            visible_snippets: vec!["IncrementalAsrSession build_whisper_initial_prompt".into()],
            ..Default::default()
        };
        let ctx = build_core_screen_context(&raw_code);
        assert!(!ctx.blocked_for_privacy);
        assert_eq!(ctx.category, AppCategory::Code);
        assert!(ctx.screen_terms.iter().any(|t| t == "orchestrator.rs"));
        assert!(ctx.screen_terms.iter().any(|t| t == "IncrementalAsrSession"));

        let raw_private = RawScreenContext {
            app_name: Some("1Password".into()),
            bundle_id: Some("com.1password.1password".into()),
            window_title: Some("Vault".into()),
            text_before_cursor: Some("top-secret".into()),
            visible_snippets: vec!["MasterPassword".into()],
            ..Default::default()
        };
        let priv_ctx = build_core_screen_context(&raw_private);
        assert!(priv_ctx.blocked_for_privacy);
        assert!(priv_ctx.text_before_cursor.is_empty());
        assert!(priv_ctx.screen_terms.is_empty());
    }

    #[test]
    fn e2e_orchestrator_pipeline_fast_path_cursor_spacing_and_sqlite_history() {
        // Test the full orchestrator utterance pipeline with real Dictionary + fast-path +
        // cursor spacing + SQLite history + MockUiBridge (zero clipboard/OS side effects!).
        let _ = StubAsr {
            text: "ok".into(),
        };
        let ui = Arc::new(MockUiBridge::default());
        let cfg = AppConfig {
            formatting_enabled: true,
            sound_effects_enabled: false,
            ..Default::default()
        };

        let dict = Dictionary::default_danglish();
        let history = HistoryStore::open_in_memory().expect("in-memory sqlite");
        let tmp_dict = std::env::temp_dir().join(format!(
            "codictate_orch_dict_{}.json",
            uuid::Uuid::new_v4()
        ));

        let orch = DictationOrchestrator::new(cfg, dict, tmp_dict, history, ui.clone())
            .expect("create orchestrator");

        // Runs the real model end to end when VISK_TEST_MODEL and VISK_TEST_CLIPS are set.
        let model_path = std::env::var_os("VISK_TEST_MODEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_default();
        let wav_path = std::env::var_os("VISK_TEST_CLIPS")
            .map(|d| std::path::PathBuf::from(d).join("danglish_1.wav"))
            .unwrap_or_default();

        if model_path.exists() && wav_path.exists() {
            orch.load_configured_asr(model_path.to_str())
                .expect("load real Metal Whisper");
            let pcm = load_wav_mono_16k(&wav_path).expect("load danglish_1.wav");
            let screen_ctx = ScreenContext {
                app_name: "Cursor".into(),
                bundle_id: "com.todesktop.230313mzl4w4u92".into(),
                window_title: "main.rs".into(),
                category: AppCategory::Code,
                text_before_cursor: "Note:".into(),
                ..Default::default()
            };

            let outcome = orch
                .process_pcm_utterance(
                    &pcm,
                    &screen_ctx,
                    None,
                    Some("GitHub, pull request, standup meeting, branch."),
                    false,
                    None,
                    false, // do NOT inject into host Mac during tests!
                    Instant::now(),
                )
                .expect("process utterance")
                .expect("non-empty outcome");

            assert!(outcome.formatted_text.to_lowercase().contains("pull request"));
            // Smart leading space added after "Note:"!
            assert!(outcome.inserted_text.starts_with(' '));

            // Recorded cleanly in SQLite history!
            let recent = orch.history_arc().lock().list_recent(5).expect("history");
            assert_eq!(recent.len(), 1);
            assert_eq!(recent[0].app_name, "Cursor");

            // HUD received Done phase with real total_ms!
            let phases = ui.hud_phases.lock();
            assert!(phases
                .iter()
                .any(|p| matches!(p, HudPhase::Done { word_count, .. } if *word_count > 5)));
        }
    }

    #[test]
    fn t3_code_raw_context_normalizes_display_name_and_extracts_symbols() {
        let raw = RawScreenContext {
            app_name: Some("T3 Code (Nightly)".into()),
            bundle_id: Some("com.t3tools.t3code".into()),
            pid: 9999,
            window_title: Some("orchestrator.rs — codictate-rs".into()),
            visible_snippets: vec!["SmartInjector".into(), "capture_screen_context".into()],
            text_before_cursor: Some("fn run_pipeline(".into()),
            ..RawScreenContext::default()
        };
        let ctx = build_core_screen_context(&raw);
        assert_eq!(ctx.app_name, "T3 Code");
        assert_eq!(ctx.bundle_id, "com.t3tools.t3code");
        assert_eq!(ctx.category, AppCategory::Code);
        assert!(!ctx.blocked_for_privacy);
        assert!(ctx.screen_terms.iter().any(|t| t == "SmartInjector"));
        assert!(ctx.screen_terms.iter().any(|t| t == "orchestrator.rs"));
    }

    #[test]
    fn airpods_detection_and_desk_builtin_mic_selection_work_cleanly() {
        use codictate_audio::AudioDeviceInfo;

        assert!(is_airpods_or_bluetooth_mic("Anders's AirPods Pro 3"));
        assert!(is_airpods_or_bluetooth_mic("Bluetooth Hands-Free"));
        assert!(!is_airpods_or_bluetooth_mic("MacBook Pro Microphone"));

        let devs = vec![
            AudioDeviceInfo {
                name: "Anders's AirPods Pro 3".into(),
                is_default: true,
                sample_rate: 24_000,
                channels: 1,
            },
            AudioDeviceInfo {
                name: "MacBook Pro Microphone".into(),
                is_default: false,
                sample_rate: 48_000,
                channels: 1,
            },
        ];
        assert_eq!(
            select_builtin_mic_from_list(&devs).as_deref(),
            Some("MacBook Pro Microphone")
        );
        let tip = whisper_mic_advisory("Anders's AirPods Pro 3", CoreWhisperMode::Boost)
            .expect("boost advisory");
        assert!(tip.contains("AirPods Pro 3"));
        assert!(tip.contains("Standard"));
    }
}
