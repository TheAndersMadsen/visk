//! Unified `visk` CLI & native daemon runner (`--app`, `status`, `doctor`, `transcribe`,
//! `bench`, `models`, `dict`, `--capture-qa`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use clap::{Args, Parser, Subcommand};
use codictate_asr::{
    load_wav_mono_16k, optimal_whisper_threads, AsrEngine, TranscriptionRequest, WhisperEngine,
    WhisperEngineConfig, SAMPLE_RATE,
};
use codictate_audio::CueStyle;
use codictate_core::{
    default_config_path, default_dictionary_path, default_history_db_path,
    is_safe_auto_learn_candidate, model_catalog, visk_models_dir,
    AirpodsHfpMode as CoreAirpodsHfpMode, AppConfig, Dictionary, DictionaryEntryKind,
    DictionaryEntrySource, HistoryStore, SpeechModelBackend, WhisperMode as CoreWhisperMode,
};
use codictate_formatter::{
    deterministic_clean, FormatContext, FormatMode, FormatRequest, FormatterClientConfig,
    ServerConfig, WarmFormatter,
};
use codictate_macos::ui::{
    register_termination_hook, run_app_event_loop, run_termination_hook_once, AccentColor,
    HudState, UiAppSnapshot, UiCommand, UiDictEntry, UiHistoryItem, UiModelItem, UiRecordingItem,
    UiSnippetItem,
};
use codictate_macos::{
    active_microphone_mode, check_accessibility, check_microphone, open_system_settings,
    request_input_monitoring, request_microphone, show_microphone_mode_picker, HotkeyConfig,
    HotkeyListener, HotkeyTrigger, MicAuthStatus, PermissionPane, PermissionStatus,
};
use crossbeam_channel::RecvTimeoutError;
use tracing::{info, warn};

use crate::orchestrator::{to_audio_whisper_mode, DictationOrchestrator};
use crate::paths::{
    is_catalog_model_installed, resolve_formatter_model, resolve_llama_server_path,
    resolve_local_speech_model, resolve_silero_vad_path,
};
use crate::recordings::{transcribe_audio_file, ExportFormat, FileTranscribeOptions};
use crate::server::{default_server_token_path, load_or_create_server_token, LocalApiServer};
use crate::ui_bridge::{build_ui_snapshot, LoggingUiBridge, NativeMacosUiBridge};

/// Visk: Native Apple Silicon Metal 4 bilingual Danglish dictation app & CLI.
#[derive(Debug, Parser)]
#[command(name = "visk", version, about)]
pub struct Cli {
    /// Launch full native macOS Menu Bar + Dot-Pill HUD app (default when no subcommand is given).
    #[arg(long)]
    pub app: bool,

    /// Run background daemon without AppKit UI (headless server + hotkeys).
    #[arg(long)]
    pub headless: bool,

    /// Start in the macOS menu bar without immediately opening the Main Window.
    #[arg(long)]
    pub background: bool,

    /// Launch native macOS UI with populated showcase state, save 8 Retina QA screenshots into `<DIR>`, and exit cleanly.
    #[arg(long, value_name = "DIR")]
    pub capture_qa: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Print configuration, warm model paths, macOS permissions, history stats, and MCP setup.
    Status,
    /// Run live end-to-end diagnostics (Permissions, M5 Pro Metal 4, Whisper, llama-server, Dictionary).
    Doctor {
        /// Optional speech model ID or GGML path for the live Whisper diagnostic.
        #[arg(long)]
        model: Option<String>,
    },
    /// Transcribe a local audio or video file on Apple Silicon Metal 4.
    Transcribe(TranscribeArgs),
    /// Benchmark warm native Metal 4 ASR (+ optional warm Metal 4 LLM formatter) on a WAV directory or JSONL suite.
    Bench(BenchArgs),
    /// List or select speech models.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Inspect, add, or test word-boundary bilingual dictionary rules.
    Dict {
        #[command(subcommand)]
        action: DictAction,
    },
}

#[derive(Debug, Args)]
pub struct TranscribeArgs {
    /// Input audio/video file (.wav, .mp3, .m4a, .mp4, .mov, .ogg, .flac, .webm).
    pub file: PathBuf,
    /// Speech model catalog ID or direct GGML path.
    #[arg(long)]
    pub model: Option<String>,
    /// Polish transcript with warm local Metal 4 LLM formatter.
    #[arg(long)]
    pub format: bool,
    /// Formatting mode (auto, email, slack, imessage, code, document, raw).
    #[arg(long, default_value = "auto")]
    pub mode: String,
    /// Optional language override (auto, da, en).
    #[arg(long)]
    pub language: Option<String>,
    /// Output format (text, json, verbose_json, srt, vtt).
    #[arg(long, default_value = "text")]
    pub out: String,
    /// Whisper Mode acoustic preconditioning & decoder sensitivity (off, auto, boost).
    #[arg(long)]
    pub whisper_mode: Option<String>,
}

#[derive(Debug, Args)]
pub struct BenchArgs {
    /// Directory containing `.wav` files or path to a `.jsonl` manifest.
    pub target: PathBuf,
    /// Speech model catalog ID or direct GGML path.
    #[arg(long)]
    pub model: Option<String>,
    /// Also boot warm Metal 4 `Qwen3-4B` formatter and benchmark end-to-end ASR + LLM latency.
    #[arg(long)]
    pub format: bool,
    /// Formatting mode when `--format` is enabled (slack, email, imessage, code, document, raw).
    #[arg(long, default_value = "slack")]
    pub mode: String,
    /// Optional beam width override (defaults to `1` for Turbo, `5` for Large-v3).
    #[arg(long)]
    pub beam: Option<i32>,
    /// Optional language override (`auto`, `da`, `en`).
    #[arg(long, default_value = "auto")]
    pub lang: String,
    /// Simulate Phase B pre-detected language (`known_language`) for zero-LID key-up timings.
    #[arg(long)]
    pub predetected_lang: bool,
    /// Whisper Mode acoustic preconditioning & decoder sensitivity (off, auto, boost).
    #[arg(long, default_value = "auto")]
    pub whisper_mode: String,
}

#[derive(Debug, Subcommand)]
pub enum ModelsAction {
    /// List catalog speech models and installation status.
    List,
    /// Select active speech model by catalog ID and persist to config.json.
    Use { id: String },
}

#[derive(Debug, Subcommand)]
pub enum DictAction {
    /// List all dictionary entries and voice snippets.
    List,
    /// Add a manual exact word-boundary replacement rule.
    Add { from: String, to: String },
    /// Apply dictionary rules to a sample sentence and display before/after.
    Test { text: Vec<String> },
}

/// Top-level CLI dispatcher.
pub fn run_cli(cli: Cli) -> Result<()> {
    if let Some(out_dir) = cli.capture_qa {
        return run_capture_qa(out_dir);
    }
    match cli.command {
        None if cli.headless => run_headless_daemon(),
        None => run_native_macos_app(cli.background),
        Some(Commands::Status) => cmd_status(),
        Some(Commands::Doctor { model }) => cmd_doctor(model.as_deref()),
        Some(Commands::Transcribe(args)) => cmd_transcribe(args),
        Some(Commands::Bench(args)) => cmd_bench(args),
        Some(Commands::Models { action }) => cmd_models(action),
        Some(Commands::Dict { action }) => cmd_dict(action),
    }
}

/// Launches the real native macOS AppKit UI populated with realistic showcase data,
/// captures all 8 visual QA PNGs into `out_dir`, and exits cleanly.
fn run_capture_qa(out_dir: PathBuf) -> Result<()> {
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("failed to create QA screenshot dir {}", out_dir.display()))?;

    let cfg = AppConfig::load().unwrap_or_default();
    let dict = Dictionary::default_danglish();

    let mut dictionary: Vec<UiDictEntry> = vec![
        UiDictEntry {
            kind: "replacement".into(),
            from: Some("t3 code".into()),
            text: "T3 Code".into(),
            source: "manual".into(),
        },
        UiDictEntry {
            kind: "replacement".into(),
            from: Some("git hub".into()),
            text: "GitHub".into(),
            source: "manual".into(),
        },
        UiDictEntry {
            kind: "replacement".into(),
            from: Some("chat gpt".into()),
            text: "ChatGPT".into(),
            source: "manual".into(),
        },
        UiDictEntry {
            kind: "replacement".into(),
            from: Some("cooper netties".into()),
            text: "Kubernetes".into(),
            source: "manual".into(),
        },
        UiDictEntry {
            kind: "replacement".into(),
            from: Some("klod kode".into()),
            text: "Claude Code".into(),
            source: "manual".into(),
        },
        UiDictEntry {
            kind: "replacement".into(),
            from: Some("tail scale".into()),
            text: "Tailscale".into(),
            source: "manual".into(),
        },
    ];
    for e in dict.entries {
        if let Some(ref f) = e.from
            && dictionary
                .iter()
                .any(|x| x.from.as_deref() == Some(f.as_str()))
        {
            continue;
        }
        dictionary.push(UiDictEntry {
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
        });
    }

    let snippets = vec![
        UiSnippetItem {
            trigger: "standup".into(),
            expansion: "Status siden i går:\n• Merged Metal 4 Whisper pipeline (134 ms)\n• Klar til PR review på GitHub".into(),
            enabled: true,
        },
        UiSnippetItem {
            trigger: "signoff".into(),
            expansion: "Bedste hilsner,\nAnders".into(),
            enabled: true,
        },
        UiSnippetItem {
            trigger: "pr review".into(),
            expansion: "LGTM, tests og Metal 4 benchmarks ser super skarpe ud!".into(),
            enabled: true,
        },
    ];

    let models: Vec<UiModelItem> = model_catalog()
        .into_iter()
        .map(|spec| {
            let active = spec.id == "danglish-turbo-q8";
            let installed = is_catalog_model_installed(&cfg, &spec) || active;
            let is_remote = spec.backend == SpeechModelBackend::RemoteHttp;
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
                warm: active,
                is_remote,
            }
        })
        .collect();

    let history = vec![
        UiHistoryItem {
            id: "qa-1".into(),
            timestamp_label: "14:28".into(),
            day_group: "Today".into(),
            app_name: "T3 Code".into(),
            mode: "code".into(),
            lang: "da-en".into(),
            raw_text: "vi skal lige merge den nye feature branch til github i t3 code før standup og køre cargo test på apple silicon metal fire".into(),
            formatted_text: "Vi skal lige merge den nye feature branch til GitHub i T3 Code før standup og køre `cargo test` på Apple Silicon Metal 4.".into(),
            asr_ms: 134,
            format_ms: 0,
            total_ms: 134,
        },
        UiHistoryItem {
            id: "qa-2".into(),
            timestamp_label: "14:12".into(),
            day_group: "Today".into(),
            app_name: "Slack".into(),
            mode: "slack".into(),
            lang: "da-en".into(),
            raw_text: "øh hey team kan vi lige kigge på vores kubernetes deployment inden deploy i eftermiddag".into(),
            formatted_text: "Hey team, kan vi lige kigge på vores Kubernetes deployment inden deploy i eftermiddag?".into(),
            asr_ms: 89,
            format_ms: 112,
            total_ms: 201,
        },
        UiHistoryItem {
            id: "qa-3".into(),
            timestamp_label: "13:45".into(),
            day_group: "Today".into(),
            app_name: "Mail".into(),
            mode: "email".into(),
            lang: "da-en".into(),
            raw_text: "hej mette tak for feedbacken på vores architecture doc jeg har opdateret benchmarks og lagt en ny pull request op til review".into(),
            formatted_text: "Hej Mette, tak for feedbacken på vores architecture doc. Jeg har opdateret benchmarks og lagt en ny pull request op til review.".into(),
            asr_ms: 148,
            format_ms: 164,
            total_ms: 312,
        },
        UiHistoryItem {
            id: "qa-4".into(),
            timestamp_label: "11:05".into(),
            day_group: "Today".into(),
            app_name: "Ghostty".into(),
            mode: "code".into(),
            lang: "en".into(),
            raw_text: "cargo clippy workspace all targets warnings as errors".into(),
            formatted_text: "cargo clippy --workspace --all-targets -- -D warnings".into(),
            asr_ms: 87,
            format_ms: 0,
            total_ms: 87,
        },
    ];

    let recordings = vec![
        UiRecordingItem {
            id: "rec-1".into(),
            filename: "product-sync-danglish.m4a".into(),
            duration_label: "14m 22s".into(),
            status: "done".into(),
            progress: 1.0,
            transcript: "Velkommen til ugens product sync. Vi gennemgår vores Metal 4 benchmarks på M5 Pro, hvor Visk Danglish Turbo rammer 134 ms på warm clips og 42× real-time på lange optagelser. Derefter planlægger vi Phase 2 træningen på DGX Spark.".into(),
            srt: "1\n00:00:00,000 --> 00:00:04,800\nVelkommen til ugens product sync.\n\n2\n00:00:04,800 --> 00:00:11,400\nVi gennemgår vores Metal 4 benchmarks på M5 Pro, hvor Visk Danglish Turbo rammer 134 ms.".into(),
        },
        UiRecordingItem {
            id: "rec-2".into(),
            filename: "dgx-spark-architecture-note.wav".into(),
            duration_label: "3m 18s".into(),
            status: "done".into(),
            progress: 1.0,
            transcript: "Noter til Hviske-v6 Tailscale endpointet: husk at sætte Bearer token med 0600 rettigheder og hold lokal Qwen3-4B varm på port 5124.".into(),
            srt: "1\n00:00:00,000 --> 00:00:05,200\nNoter til Hviske-v6 Tailscale endpointet: husk Bearer token med 0600 rettigheder.".into(),
        },
    ];

    let snapshot = UiAppSnapshot {
        active_model_id: "danglish-turbo-q8".into(),
        active_model_name: "Visk Danglish Turbo (Q8_0)".into(),
        asr_warm: true,
        formatter_warm: true,
        formatting_enabled: true,
        local_context_enabled: true,
        audio_ducking_level: 15,
        sound_style: "subtle_glass".into(),
        whisper_mode: "auto".into(),
        mic_whisper_tip: None,
        mic_sample_rate_hz: 48_000,
        voice_isolation_active: false,
        prefer_builtin_mic: false,
        airpods_hfp_mode: "high_stereo_instant_mic".into(),
        airpods_hfp_status_label: "48 kHz · Instant Mic".into(),
        airpods_hfp_status_kind: "active".into(),
        accent: AccentColor::Amber,
        dark_mode: true,
        hotkey_label: "HOLD FN".into(),
        mic_name: "MacBook Pro Microphone".into(),
        total_words: 18_420,
        avg_latency_ms: 142,
        avg_wpm: 168,
        server_enabled: true,
        server_url: format!("http://127.0.0.1:{}", cfg.http_api_port),
        mcp_command: format!(
            "claude mcp add --transport http visk http://127.0.0.1:{}/mcp --header \"Authorization: Bearer vsk_demo••••••\"",
            cfg.http_api_port
        ),
        permissions: PermissionStatus::check(),
        history,
        models,
        dictionary,
        snippets,
        auto_learn_candidates: vec![
            ("kubernetis".into(), "Kubernetes".into()),
            ("klod kode".into(), "Claude Code".into()),
        ],
        recordings,
    };

    run_app_event_loop(snapshot, move |ui| {
        let wait_capture = |target: &str, filename: &str| {
            let path = out_dir.join(filename);
            let _ = fs::remove_file(&path);
            ui.capture_window_png(target, path.clone());
            let start = Instant::now();
            while start.elapsed() < Duration::from_secs(4) {
                if let Ok(meta) = fs::metadata(&path)
                    && meta.len() > 0
                {
                    break;
                }
                thread::sleep(Duration::from_millis(40));
            }
            thread::sleep(Duration::from_millis(80));
        };

        // 1–5: Main Window across all 5 tabs
        ui.show_main_window();
        thread::sleep(Duration::from_millis(450));

        let tabs = [
            (0usize, "01_home.png"),
            (1usize, "02_recordings.png"),
            (2usize, "03_dictionary.png"),
            (3usize, "04_models.png"),
            (4usize, "05_settings.png"),
        ];
        for (idx, fname) in tabs {
            ui.select_tab(idx);
            thread::sleep(Duration::from_millis(350));
            wait_capture("main", fname);
        }

        // 6a: Dotspeak-exact 70×34 Compact Pill HUD during normal Fn push-to-talk
        ui.update_hud(HudState::Listening {
            hands_free: false,
            command_mode: false,
            whisper_boost: false,
            context_badge: "Danglish · T3 Code".into(),
            private_shielded: false,
            elapsed_ms: 1200,
            bands: [
                0.22, 0.42, 0.65, 0.88, 0.96, 0.82, 0.68, 0.92, 0.74, 0.56, 0.84, 0.94, 0.64,
                0.42, 0.28, 0.18,
            ],
            preview_text: String::new(),
        });
        thread::sleep(Duration::from_millis(350));
        wait_capture("hud", "06_hud_compact_pill.png");

        // 6b: Expanded streaming HUD with Danglish preview + glowing 21×7 LED bars
        ui.update_hud(HudState::Listening {
            hands_free: false,
            command_mode: false,
            whisper_boost: false,
            context_badge: "Danglish · T3 Code".into(),
            private_shielded: false,
            elapsed_ms: 4200,
            bands: [
                0.22, 0.38, 0.61, 0.85, 0.94, 0.78, 0.65, 0.90, 0.72, 0.55, 0.82, 0.96, 0.68,
                0.45, 0.30, 0.18,
            ],
            preview_text: "Vi skal lige merge den nye feature branch til GitHub i T3 Code før standup...".into(),
        });
        thread::sleep(Duration::from_millis(350));
        wait_capture("hud", "06_hud_streaming.png");

        // 7: HUD Done completion flash with Accent LED 142 MS (captured well before 900ms auto-dismiss!)
        ui.update_hud(HudState::Done {
            latency_ms: 142,
            summary: "14 words".into(),
        });
        thread::sleep(Duration::from_millis(220));
        wait_capture("hud", "07_hud_done.png");

        // 8: Spotlight floating Command Mode panel
        ui.update_hud(HudState::Hidden);
        ui.show_command_window(
            "Vi skal lige kigge på den her pull request i morgen tidlig og sikre os at alle Metal 4 benchmarks stadig rammer under 150 ms.".into(),
        );
        thread::sleep(Duration::from_millis(450));
        wait_capture("fix", "08_fix_command.png");

        ui.quit();
    })
}

/// Launches the full native macOS AppKit Menu Bar + 120fps ProMotion Dot-Pill HUD +
/// Main Window + Warm Metal 4 Whisper & Qwen3-4B + CGEventTap Hotkeys + Local OpenAI/MCP Server.
fn run_native_macos_app(start_in_background: bool) -> Result<()> {
    let initial_cfg = AppConfig::load()?;
    let token = load_or_create_server_token(&default_server_token_path())?;
    let server_url = format!("http://127.0.0.1:{}", initial_cfg.http_api_port);
    let mcp_command = format!(
        "claude mcp add --transport http visk {server_url}/mcp --header \"Authorization: Bearer {token}\""
    );

    let initial_snapshot = UiAppSnapshot {
        active_model_id: initial_cfg.speech_model_id.clone(),
        formatting_enabled: initial_cfg.formatting_enabled,
        local_context_enabled: initial_cfg.local_screen_context,
        audio_ducking_level: initial_cfg.audio_ducking_level,
        sound_style: if initial_cfg.sound_effects_enabled {
            initial_cfg.sound_style.clone()
        } else {
            "off".to_string()
        },
        whisper_mode: initial_cfg.whisper_mode.as_str().to_string(),
        voice_isolation_active: active_microphone_mode().is_voice_isolation(),
        prefer_builtin_mic: initial_cfg.prefer_builtin_mic_over_bluetooth,
        airpods_hfp_mode: initial_cfg.airpods_hfp_mode.as_str().to_string(),
        airpods_hfp_status_label: "No AirPods".to_string(),
        airpods_hfp_status_kind: "idle".to_string(),
        server_enabled: initial_cfg.http_api_enabled,
        server_url: server_url.clone(),
        mcp_command: mcp_command.clone(),
        permissions: PermissionStatus::check(),
        ..UiAppSnapshot::default()
    };

    run_app_event_loop(initial_snapshot, move |ui_handle| {
        let bridge = Arc::new(NativeMacosUiBridge::new(ui_handle.clone()));
        let orch = match DictationOrchestrator::open_default(bridge) {
            Ok(o) => Arc::new(o),
            Err(err) => {
                warn!(error = %err, "Failed to initialize DictationOrchestrator");
                ui_handle.quit();
                return;
            }
        };

        let cfg = orch.config_arc().read().clone();
        orch.start_airpods_hfp();
        register_termination_hook({
            let orch_term = Arc::clone(&orch);
            move || orch_term.shutdown()
        });
        orch.warmup_background();

        let mut api_server = if cfg.http_api_enabled {
            match LocalApiServer::start(cfg.http_api_port, token.clone(), Arc::clone(&orch)) {
                Ok(srv) => Some(srv),
                Err(err) => {
                    warn!(
                        port = cfg.http_api_port,
                        error = %err,
                        "Local API port already in use or unavailable; continuing with native UI + hotkeys"
                    );
                    None
                }
            }
        } else {
            None
        };

        let hotkey_cfg = build_hotkey_config(cfg.hotkey);
        let mut hotkey_listener = HotkeyListener::start(hotkey_cfg).ok();

        let mut accent = AccentColor::Amber;
        let mut dark_mode = true;
        let mut recordings: Vec<UiRecordingItem> = Vec::new();
        let running = Arc::new(AtomicBool::new(true));
        let mut last_pushed: Option<UiAppSnapshot> = None;

        let mut push_snap = |orch: &DictationOrchestrator,
                             accent: AccentColor,
                             dark_mode: bool,
                             srv_on: bool,
                             recs: &[UiRecordingItem],
                             force: bool| {
            let snap = build_ui_snapshot(
                orch,
                accent,
                dark_mode,
                srv_on,
                &server_url,
                &mcp_command,
                recs,
            );
            if force || last_pushed.as_ref() != Some(&snap) {
                last_pushed = Some(snap.clone());
                ui_handle.update_snapshot(snap);
            }
        };

        push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
        if !start_in_background {
            ui_handle.show_main_window();
        }

        // Background ticker for Phase B live previews.
        let ticker = {
            let orch_tick = Arc::clone(&orch);
            let run_flag = Arc::clone(&running);
            thread::Builder::new()
                .name("visk-preview-ticker".to_string())
                .spawn(move || {
                    while run_flag.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(450));
                        let _ = orch_tick.tick_active_session_preview();
                    }
                })
                .ok()
        };

        let mut last_snap_refresh = Instant::now();

        loop {
            if let Some(ref listener) = hotkey_listener {
                while let Ok(ev) = listener.events().try_recv() {
                    orch.handle_hotkey_event(ev);
                }
            }

            match ui_handle.commands().recv_timeout(Duration::from_millis(40)) {
                Ok(UiCommand::Quit) => {
                    ui_handle.quit();
                    break;
                }
                Ok(UiCommand::OpenMainWindow) => ui_handle.show_main_window(),
                Ok(UiCommand::SelectModel(model_id)) => {
                    {
                        let mut c = orch.config_arc().write();
                        c.speech_model_id = model_id.clone();
                        let _ = c.save();
                    }
                    // Instant UI feedback (Active badge flips immediately); load Metal 4 weights off-thread so UI never hangs!
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                    let orch_swap = Arc::clone(&orch);
                    let id_log = model_id.clone();
                    let _ = thread::Builder::new()
                        .name("visk-model-switch".to_string())
                        .spawn(move || {
                            if let Err(err) = orch_swap.load_configured_asr(None) {
                                warn!(model_id = %id_log, error = %err, "Failed to switch ASR model");
                            }
                        });
                }
                Ok(UiCommand::ToggleFormatting(enabled)) => {
                    {
                        let mut c = orch.config_arc().write();
                        c.formatting_enabled = enabled;
                        let _ = c.save();
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::ToggleLocalContext(enabled)) => {
                    {
                        let mut c = orch.config_arc().write();
                        c.local_screen_context = enabled;
                        let _ = c.save();
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::SetDuckingLevel(level)) => {
                    {
                        let mut c = orch.config_arc().write();
                        c.audio_ducking_level = level.min(100);
                        let _ = c.save();
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::SetSoundStyle(style_raw)) => {
                    let parsed = CueStyle::from_str_lossy(&style_raw);
                    {
                        let mut c = orch.config_arc().write();
                        c.sound_style = parsed.as_str().to_string();
                        c.sound_effects_enabled = parsed != CueStyle::Off;
                        let _ = c.save();
                    }
                    orch.set_sound_style(parsed);
                    if parsed != CueStyle::Off {
                        orch.preview_sound();
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::SetWhisperMode(mode_raw)) => {
                    let parsed = CoreWhisperMode::from_str_lossy(&mode_raw);
                    orch.set_whisper_mode(parsed);
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::SetAirpodsHfpMode(mode_raw)) => {
                    let parsed = CoreAirpodsHfpMode::from_str_lossy(&mode_raw);
                    orch.set_airpods_hfp_mode(parsed);
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::TogglePreferBuiltinMic(prefer_builtin)) => {
                    {
                        let mut c = orch.config_arc().write();
                        c.prefer_builtin_mic_over_bluetooth = prefer_builtin;
                        let _ = c.save();
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::OpenMicModePicker) => {
                    let _ = show_microphone_mode_picker();
                }
                Ok(UiCommand::SetAccent(new_accent)) => {
                    accent = new_accent;
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::ToggleDarkMode(is_dark)) => {
                    dark_mode = is_dark;
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::ToggleServer(enable)) => {
                    if enable && api_server.is_none() {
                        let port = orch.config_arc().read().http_api_port;
                        api_server =
                            LocalApiServer::start(port, token.clone(), Arc::clone(&orch)).ok();
                    } else if !enable
                        && let Some(mut srv) = api_server.take() {
                            srv.stop();
                        }
                    {
                        let mut c = orch.config_arc().write();
                        c.http_api_enabled = api_server.is_some();
                        let _ = c.save();
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::AddDictEntry { kind, from, text }) => {
                    {
                        let mut d = orch.dictionary_arc().write();
                        if kind == "fuzzy" {
                            d.add_fuzzy(text);
                        } else if let Some(f) = from {
                            d.add_replacement(f, text);
                        }
                        let _ = d.save(&default_dictionary_path());
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::RemoveDictEntry { text }) => {
                    {
                        let mut d = orch.dictionary_arc().write();
                        d.entries.retain(|e| e.text != text);
                        let _ = d.save(&default_dictionary_path());
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::AddSnippet { trigger, expansion }) => {
                    {
                        let mut d = orch.dictionary_arc().write();
                        d.add_snippet(trigger, expansion);
                        let _ = d.save(&default_dictionary_path());
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::RemoveSnippet(trigger)) => {
                    {
                        let mut d = orch.dictionary_arc().write();
                        d.snippets.retain(|s| s.trigger != trigger);
                        let _ = d.save(&default_dictionary_path());
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::DeleteHistory(id)) => {
                    let _ = orch.history_arc().lock().delete(&id);
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::OpenPermissionSettings(pane)) => {
                    match pane {
                        PermissionPane::Microphone => {
                            if check_microphone() == MicAuthStatus::NotDetermined {
                                let _ = request_microphone(|_| {});
                            } else {
                                let _ = open_system_settings(pane);
                            }
                        }
                        PermissionPane::Accessibility => {
                            let _ = check_accessibility(true);
                            let _ = open_system_settings(pane);
                        }
                        PermissionPane::InputMonitoring => {
                            let _ = request_input_monitoring();
                            let _ = open_system_settings(pane);
                        }
                        PermissionPane::Automation => {
                            let _ = open_system_settings(pane);
                        }
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, false);
                }
                Ok(UiCommand::DropAudioFiles(paths)) => {
                    let dict_snap = orch.dictionary_arc().read().clone();
                    let fmt_arc = orch.formatter_arc();
                    for path in paths {
                        let fname = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("recording")
                            .to_string();
                        let opts = FileTranscribeOptions {
                            vad_model_path: orch.vad_path().cloned(),
                            whisper_mode: to_audio_whisper_mode(orch.config_arc().read().whisper_mode),
                            ..FileTranscribeOptions::default()
                        };
                        let outcome = if let Some(w) = orch.local_whisper_snapshot() {
                            transcribe_audio_file(
                                w.as_ref() as &dyn AsrEngine,
                                Some(fmt_arc.as_ref()),
                                &dict_snap,
                                &path,
                                &opts,
                            )
                        } else if let Some(r) = orch.asr_snapshot() {
                            transcribe_audio_file(
                                r.as_ref() as &dyn AsrEngine,
                                Some(fmt_arc.as_ref()),
                                &dict_snap,
                                &path,
                                &opts,
                            )
                        } else {
                            Err(anyhow!("ASR engine warming up"))
                        };

                        match outcome {
                            Ok(out) => recordings.insert(
                                0,
                                UiRecordingItem {
                                    id: uuid::Uuid::new_v4().to_string(),
                                    filename: fname,
                                    duration_label: format!("{:.1}s", out.duration_secs),
                                    status: "done".to_string(),
                                    progress: 1.0,
                                    transcript: out.text.clone(),
                                    srt: out.render(ExportFormat::Srt),
                                },
                            ),
                            Err(err) => recordings.insert(
                                0,
                                UiRecordingItem {
                                    id: uuid::Uuid::new_v4().to_string(),
                                    filename: fname,
                                    duration_label: "—".to_string(),
                                    status: format!("error: {err}"),
                                    progress: 0.0,
                                    transcript: String::new(),
                                    srt: String::new(),
                                },
                            ),
                        }
                    }
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::ApproveAutoLearn { from, to }) => {
                    let mut d = orch.dictionary_arc().write();
                    let _ = d.try_auto_learn(&from, &to);
                    let _ = d.save(&default_dictionary_path());
                    drop(d);
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::SubmitFixEdit {
                    new_text,
                    accepted_terms,
                }) => {
                    if !accepted_terms.is_empty() {
                        let mut d = orch.dictionary_arc().write();
                        for (from, to) in accepted_terms {
                            d.add_replacement(from, to);
                        }
                        let _ = d.save(&default_dictionary_path());
                    }
                    let _ = codictate_macos::SmartInjector::default().inject_text(&new_text);
                    push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, true);
                }
                Ok(UiCommand::SubmitCommandInstruction {
                    selected_text,
                    instruction,
                }) => {
                    let req =
                        codictate_formatter::CommandRequest::new(&selected_text, &instruction);
                    let res = orch.formatter_arc().run_command(&req);
                    let _ =
                        codictate_macos::SmartInjector::default().replace_selected_text(&res.text);
                }
                Ok(UiCommand::CopyText(text)) => {
                    let _ = std::process::Command::new("/usr/bin/pbcopy")
                        .stdin(std::process::Stdio::piped())
                        .spawn()
                        .and_then(|mut child| {
                            use std::io::Write;
                            if let Some(mut stdin) = child.stdin.take() {
                                stdin.write_all(text.as_bytes())?;
                            }
                            let _ = child.wait();
                            Ok(())
                        });
                }
                Ok(_) => {}
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }

            // Poll engine readiness, permission grants (auto-starting CGEventTap once granted!),
            // and history changes every 500 ms; only pushes to AppKit when state changed!
            if last_snap_refresh.elapsed() >= Duration::from_millis(500) {
                if hotkey_listener.is_none() {
                    let perms = PermissionStatus::check();
                    if perms.accessibility || perms.input_monitoring {
                        match HotkeyListener::start(hotkey_cfg) {
                            Ok(listener) => {
                                info!("Global CGEventTap hotkey listener activated after permission grant");
                                hotkey_listener = Some(listener);
                            }
                            Err(err) => {
                                tracing::debug!(error = %err, "HotkeyListener retry pending macOS trust refresh");
                            }
                        }
                    }
                }
                push_snap(&orch, accent, dark_mode, api_server.is_some(), &recordings, false);
                last_snap_refresh = Instant::now();
            }
        }

        running.store(false, Ordering::Release);
        if let Some(h) = ticker {
            let _ = h.join();
        }
        if let Some(mut l) = hotkey_listener.take() {
            l.stop();
        }
        if let Some(mut srv) = api_server.take() {
            srv.stop();
        }
        run_termination_hook_once();
    })
}

/// Runs the headless daemon without AppKit UI (for CLI `--headless` or automated testing).
fn run_headless_daemon() -> Result<()> {
    let ui = Arc::new(LoggingUiBridge);
    let orch = Arc::new(DictationOrchestrator::open_default(ui)?);
    let cfg = orch.config_arc().read().clone();

    // Start AirPods 48 kHz High Stereo controller + parallel Metal 4 warmups immediately.
    orch.start_airpods_hfp();
    orch.warmup_background();

    // Start secure loopback OpenAI + MCP server if enabled.
    let mut api_server = if cfg.http_api_enabled {
        let token = load_or_create_server_token(&default_server_token_path())?;
        match LocalApiServer::start(cfg.http_api_port, token, Arc::clone(&orch)) {
            Ok(srv) => {
                info!(url = %srv.base_url(), "Local OpenAI + MCP API listening");
                Some(srv)
            }
            Err(err) => {
                warn!(error = %err, "Failed to bind local OpenAI + MCP API server");
                None
            }
        }
    } else {
        None
    };

    // Start global CGEventTap hotkey listener.
    let hotkey_cfg = build_hotkey_config(cfg.hotkey);
    let mut hotkey_listener = match HotkeyListener::start(hotkey_cfg) {
        Ok(listener) => {
            info!(mode = ?cfg.hotkey, "Global CGEventTap hotkey engine active");
            Some(listener)
        }
        Err(err) => {
            warn!(
                error = %err,
                "Global hotkey tap unavailable (grant Input Monitoring / Accessibility in System Settings); HTTP/MCP API remains active"
            );
            None
        }
    };

    let running = Arc::new(AtomicBool::new(true));

    // Phase B periodic streaming preview ticker (~450 ms) while a dictation is active.
    let preview_handle = {
        let orch_tick = Arc::clone(&orch);
        let run_flag = Arc::clone(&running);
        thread::Builder::new()
            .name("visk-preview-ticker".to_string())
            .spawn(move || {
                while run_flag.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(450));
                    let _ = orch_tick.tick_active_session_preview();
                }
            })
            .ok()
    };

    info!("Visk native daemon running (Ctrl-C to exit)");

    loop {
        if let Some(ref listener) = hotkey_listener {
            match listener.events().recv_timeout(Duration::from_millis(200)) {
                Ok(ev) => orch.handle_hotkey_event(ev),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            thread::sleep(Duration::from_millis(250));
        }
        if !running.load(Ordering::Acquire) {
            break;
        }
    }

    running.store(false, Ordering::Release);
    if let Some(h) = preview_handle {
        let _ = h.join();
    }
    if let Some(mut listener) = hotkey_listener.take() {
        listener.stop();
    }
    if let Some(mut srv) = api_server.take() {
        srv.stop();
    }
    orch.shutdown();
    Ok(())
}

fn build_hotkey_config(mode: codictate_core::HotkeyMode) -> HotkeyConfig {
    let mut cfg = HotkeyConfig::default();
    match mode {
        codictate_core::HotkeyMode::FnHold => {
            cfg.trigger = HotkeyTrigger::FnGlobe;
            cfg.enable_double_tap_hands_free = true;
        }
        codictate_core::HotkeyMode::FnDoubleTap => {
            cfg.trigger = HotkeyTrigger::FnGlobe;
            cfg.enable_double_tap_hands_free = true;
        }
        codictate_core::HotkeyMode::CommandOptionFn => {
            cfg.trigger = HotkeyTrigger::FnGlobe;
            cfg.command_mode_modifiers =
                codictate_macos::hotkey::FLAG_COMMAND | codictate_macos::hotkey::FLAG_OPTION;
        }
    }
    cfg
}

fn cmd_status() -> Result<()> {
    let cfg = AppConfig::load()?;
    let models_dir = cfg.models_dir();
    let perms = PermissionStatus::check();
    let token = load_or_create_server_token(&default_server_token_path())?;
    let hist_stats = HistoryStore::open_default()
        .and_then(|h| h.stats())
        .unwrap_or_default();

    println!("Visk v{}", env!("CARGO_PKG_VERSION"));
    println!("────────────────────────────────────────────────────────────");
    println!("Config path:      {}", default_config_path().display());
    println!("Dictionary path:  {}", default_dictionary_path().display());
    println!("History DB path:  {}", default_history_db_path().display());
    println!("Visk models dir:  {}", visk_models_dir().display());
    println!("Shared models:    {}", models_dir.display());
    println!(
        "Active model:     {} ({})",
        cfg.speech_model_id,
        resolve_local_speech_model(&cfg, None)
            .map(|(_, p)| p.display().to_string())
            .unwrap_or_else(|_| "not installed".to_string())
    );
    println!(
        "Formatter model:  {} ({})",
        cfg.formatter_model_filename,
        if resolve_formatter_model(&cfg).is_some() {
            "installed"
        } else {
            "missing"
        }
    );
    println!(
        "Silero VAD:       {}",
        resolve_silero_vad_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "not found".to_string())
    );
    println!(
        "llama-server bin: {}",
        resolve_llama_server_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "not found".to_string())
    );
    println!("Whisper threads:  {} (M5/Apple Silicon Super-core pin)", optimal_whisper_threads());
    println!("Whisper mode:     {}", cfg.whisper_mode);
    println!("AirPods 48 kHz:   {}", cfg.airpods_hfp_mode);
    println!("Prefer Mac mic:   {}", cfg.prefer_builtin_mic_over_bluetooth);
    println!();
    println!("Permissions:");
    println!("  Accessibility:    {}", if perms.accessibility { "GRANTED" } else { "MISSING" });
    println!("  Input Monitoring: {}", if perms.input_monitoring { "GRANTED" } else { "MISSING" });
    println!("  Microphone:       {:?}", perms.microphone);
    println!();
    println!("History Stats:");
    println!(
        "  Dictations: {} | Words: {} | Avg ASR: {:.0} ms | Avg Format: {:.0} ms | Avg Total: {:.0} ms | WPM: {:.1}",
        hist_stats.total_dictations,
        hist_stats.total_words,
        hist_stats.avg_asr_ms,
        hist_stats.avg_format_ms,
        hist_stats.avg_total_ms,
        hist_stats.avg_wpm
    );
    println!();
    println!("Local OpenAI + MCP Server:");
    println!("  URL:   http://127.0.0.1:{}", cfg.http_api_port);
    println!("  Token: {} (0600)", default_server_token_path().display());
    println!("  Claude Code MCP setup:");
    println!(
        "    claude mcp add --transport http visk http://127.0.0.1:{}/mcp --header \"Authorization: Bearer {}\"",
        cfg.http_api_port, token
    );
    Ok(())
}

fn cmd_doctor(model_override: Option<&str>) -> Result<()> {
    println!("Visk Live Doctor");
    println!("════════════════════════════════════════════════════════════");

    // 1. Permissions
    let perms = PermissionStatus::check();
    println!(
        "[1/5] macOS Permissions: Accessibility={} | InputMonitoring={} | Mic={:?}",
        perms.accessibility, perms.input_monitoring, perms.microphone
    );
    for pane in perms.missing_panes() {
        println!("      -> Open: {}", pane.settings_url());
    }

    // 2. Metal 4 Hardware & Threading
    let sys_info = WhisperEngine::system_info();
    let threads = optimal_whisper_threads();
    println!("[2/5] Hardware & Metal 4: optimal_whisper_threads={threads}");
    println!("      {sys_info}");

    // 3. Dictionary false-positive & stopword self-check
    let mut dict = Dictionary::default_danglish();
    dict.add_fuzzy("GitHub");
    dict.add_fuzzy("ChatGPT");
    dict.add_fuzzy("Kubernetes");
    let check_a = dict.apply("Vi pusher til at github, på chat gpt og our kubernetes.").text;
    let stopword_rejected = !is_safe_auto_learn_candidate("start en", "Start en");
    let dict_ok = check_a == "Vi pusher til at GitHub, på ChatGPT og our Kubernetes." && stopword_rejected;
    println!(
        "[3/5] Dictionary Self-Check: {} ({})",
        if dict_ok { "PASS" } else { "FAIL" },
        check_a
    );

    // 4. Live Warm Metal 4 Whisper test
    let cfg = AppConfig::load()?;
    match resolve_local_speech_model(&cfg, model_override) {
        Ok((model_id, model_path)) => {
            let mut wcfg = WhisperEngineConfig::new(&model_path)
                .with_model_id(model_id.clone())
                .with_threads(threads);
            if let Some(vad) = resolve_silero_vad_path() {
                wcfg = wcfg.with_vad_model(vad);
            }
            let engine = WhisperEngine::new(wcfg)?;
            let sample_wav = std::env::var_os("VISK_SAMPLE_WAV").map(PathBuf::from);
            let pcm = match sample_wav.filter(|p| p.exists()) {
                Some(p) => load_wav_mono_16k(&p)?,
                None => vec![0.01_f32; SAMPLE_RATE * 2],
            };
            // Warmup + timed warm run
            let _ = engine.transcribe(&TranscriptionRequest {
                pcm_16k: pcm[..pcm.len().min(2 * SAMPLE_RATE)].to_vec(),
                known_language: Some("da".into()),
                beam_size: engine.recommended_beam_size(),
                ..TranscriptionRequest::default()
            })?;
            let warm = engine.transcribe(&TranscriptionRequest {
                pcm_16k: pcm,
                known_language: Some("da".into()),
                initial_prompt: Some("GitHub, pull request, standup meeting, branch.".into()),
                beam_size: engine.recommended_beam_size(),
                ..TranscriptionRequest::default()
            })?;
            println!(
                "[4/5] Warm Metal 4 Whisper ({model_id}): PASS | cold_load={}ms | warm_asr={}ms | text={:?}",
                engine.last_load_ms(),
                warm.asr_ms,
                warm.text
            );
        }
        Err(err) => {
            println!("[4/5] Warm Metal 4 Whisper: SKIP ({err})");
        }
    }

    // 5. Live Warm Metal 4 llama-server Formatter test
    let llama_bin = resolve_llama_server_path();
    let fmt_model = resolve_formatter_model(&cfg);
    if let (Some(bin), Some(model)) = (llama_bin, fmt_model) {
        let server_cfg = ServerConfig {
            binary_path: Some(bin),
            model_path: Some(model),
            ..ServerConfig::default()
        };
        let formatter = WarmFormatter::new(server_cfg, FormatterClientConfig::default())?;
        let t_boot = Instant::now();
        match formatter.start() {
            Ok(_) => {
                let boot_ms = t_boot.elapsed().as_millis() as u64;
                let sample = "øh jeg skal lige pushe mit branch til github og lave en pull request før vores standup meeting";
                let req = FormatRequest::new(sample, FormatMode::Slack)
                    .with_app("Slack")
                    .with_context(FormatContext {
                        app_name: Some("Slack".into()),
                        language_hint: Some("da-en".into()),
                        ..FormatContext::default()
                    });
                // Warmup + timed warm call
                let _ = formatter.format_smart(&req);
                let warm_fmt = formatter.format_smart(&req);
                formatter.shutdown();
                println!(
                    "[5/5] Warm Metal 4 llama-server: PASS | boot={}ms | warm_fmt={}ms | used_llm={} | text={:?}",
                    boot_ms, warm_fmt.latency_ms, warm_fmt.used_llm, warm_fmt.text
                );
            }
            Err(err) => {
                println!("[5/5] Warm Metal 4 llama-server: FAIL ({err})");
            }
        }
    } else {
        println!("[5/5] Warm Metal 4 llama-server: SKIP (binary or Qwen3 GGUF model missing)");
    }

    Ok(())
}

fn cmd_transcribe(args: TranscribeArgs) -> Result<()> {
    let cfg = AppConfig::load()?;
    let dict = Dictionary::load_or_default(&default_dictionary_path())?;
    let export_format: ExportFormat = args.out.parse()?;
    let (model_id, model_path) = resolve_local_speech_model(&cfg, args.model.as_deref())?;

    let mut wcfg = WhisperEngineConfig::new(&model_path)
        .with_model_id(model_id)
        .with_threads(optimal_whisper_threads());
    let vad_path = resolve_silero_vad_path();
    if let Some(vad) = &vad_path {
        wcfg = wcfg.with_vad_model(vad);
    }
    let engine = WhisperEngine::new(wcfg)?;

    let format_mode = match args.mode.trim().to_ascii_lowercase().as_str() {
        "auto" => FormatMode::Document,
        "raw" => FormatMode::Document,
        other => other
            .parse::<FormatMode>()
            .map_err(|e| anyhow!("invalid --mode: {e}"))?,
    };
    let polish = args.format && !args.mode.eq_ignore_ascii_case("raw");

    let formatter = if polish {
        let server_cfg = ServerConfig {
            binary_path: resolve_llama_server_path(),
            model_path: resolve_formatter_model(&cfg),
            ..ServerConfig::default()
        };
        let fmt = WarmFormatter::new(server_cfg, FormatterClientConfig::default())?;
        fmt.start()?;
        Some(fmt)
    } else {
        None
    };

    let whisper_mode = args
        .whisper_mode
        .as_deref()
        .map(CoreWhisperMode::from_str_lossy)
        .unwrap_or(cfg.whisper_mode);
    let opts = FileTranscribeOptions {
        language: args.language,
        initial_prompt: None,
        beam_size: engine.recommended_beam_size(),
        vad_model_path: vad_path,
        polish,
        format_mode,
        whisper_mode: to_audio_whisper_mode(whisper_mode),
    };

    let out = transcribe_audio_file(&engine, formatter.as_ref(), &dict, &args.file, &opts)?;
    if let Some(fmt) = formatter {
        fmt.shutdown();
    }

    println!("{}", out.render(export_format));
    Ok(())
}

fn cmd_bench(args: BenchArgs) -> Result<()> {
    let cfg = AppConfig::load()?;
    let dict = Dictionary::load_or_default(&default_dictionary_path())?;
    let (model_id, model_path) = resolve_local_speech_model(&cfg, args.model.as_deref())?;

    let wav_files = collect_benchmark_wavs(&args.target)?;
    if wav_files.is_empty() {
        return Err(anyhow!(
            "no .wav files found in {}",
            args.target.display()
        ));
    }

    let vad_path = resolve_silero_vad_path();
    let mut wcfg = WhisperEngineConfig::new(&model_path)
        .with_model_id(model_id.clone())
        .with_threads(optimal_whisper_threads());
    if let Some(vad) = &vad_path {
        wcfg = wcfg.with_vad_model(vad);
    }

    let engine = WhisperEngine::new(wcfg)?;
    let beam = args.beam.unwrap_or_else(|| engine.recommended_beam_size());

    let mode_raw = args.mode.trim().eq_ignore_ascii_case("raw");
    let format_mode = if mode_raw {
        FormatMode::Slack
    } else {
        args.mode
            .parse::<FormatMode>()
            .map_err(|e| anyhow!("invalid --mode: {e}"))?
    };

    let formatter = if args.format && !mode_raw {
        let server_cfg = ServerConfig {
            binary_path: resolve_llama_server_path(),
            model_path: resolve_formatter_model(&cfg),
            ..ServerConfig::default()
        };
        let fmt = WarmFormatter::new(server_cfg, FormatterClientConfig::default())?;
        let t_fmt = Instant::now();
        fmt.start()?;
        println!(
            "Warm Formatter Ready: {} (boot={} ms, mode={}, --reasoning off, ngram-simple)",
            resolve_formatter_model(&cfg)
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            t_fmt.elapsed().as_millis(),
            format_mode
        );
        Some(fmt)
    } else {
        None
    };

    println!(
        "Warm Whisper Ready:   {} (cold_load={} ms, n_threads={}, beam={}, metal4=ON)",
        model_id,
        engine.last_load_ms(),
        engine.n_threads(),
        beam
    );

    // Steady-state warmup pass (not included in benchmark timings, mirroring resident daemon!).
    if let Some(first) = wav_files.first() {
        let warm_pcm = load_wav_mono_16k(first)?;
        let _ = engine.transcribe(&TranscriptionRequest {
            pcm_16k: warm_pcm[..warm_pcm.len().min(2 * SAMPLE_RATE)].to_vec(),
            known_language: Some("da".into()),
            beam_size: beam,
            ..TranscriptionRequest::default()
        })?;
        if let Some(fmt) = &formatter {
            let warm_ctx = FormatContext {
                app_name: Some("Slack".into()),
                language_hint: Some("da-en".into()),
                ..FormatContext::default()
            };
            let _ = fmt.prewarm_context_blocking(format_mode, &warm_ctx);
        }
    }

    println!();
    println!(
        "{:<22} {:>6} {:>7} {:>7} {:>7} {:>5} {:>4}  Output",
        "Clip", "Audio", "ASR", "Fmt", "Total", "LLM?", "Lang"
    );
    println!("{}", "─".repeat(100));

    let mut sum_audio = 0.0f64;
    let mut sum_asr = 0u64;
    let mut sum_fmt = 0u64;
    let mut sum_total = 0u64;

    for wav_path in &wav_files {
        let clip_name = wav_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("clip");
        let pcm = load_wav_mono_16k(wav_path)?;
        let audio_s = pcm.len() as f64 / SAMPLE_RATE as f64;

        let explicit_lang = (!args.lang.eq_ignore_ascii_case("auto")).then(|| args.lang.clone());
        let known_lang = if args.predetected_lang && explicit_lang.is_none() {
            // Simulate Phase B preview having already locked language (`en` for en_* clips, else `da`).
            if clip_name.starts_with("en_") {
                Some("en".to_string())
            } else {
                Some("da".to_string())
            }
        } else {
            None
        };

        let bench_wm = to_audio_whisper_mode(CoreWhisperMode::from_str_lossy(&args.whisper_mode));
        let t0 = Instant::now();
        let req = TranscriptionRequest {
            pcm_16k: pcm,
            language: explicit_lang,
            known_language: known_lang,
            initial_prompt: None,
            use_timestamps: true,
            beam_size: beam,
            vad_model_path: if audio_s > 15.0 {
                vad_path.clone()
            } else {
                None
            },
            detailed_lid: false,
            whisper_mode: bench_wm,
            is_ptt: true,
            already_preconditioned: false,
            likely_whisper_hint: bench_wm == codictate_audio::WhisperMode::Boost,
        };
        let asr_res = engine.transcribe(&req)?;
        let after_dict = dict.apply_readonly(&asr_res.text);
        let is_whispered = asr_res.likely_whisper || bench_wm == codictate_audio::WhisperMode::Boost;

        let (final_text, fmt_ms, used_llm) = if let Some(fmt) = &formatter {
            let fmt_ctx = FormatContext {
                app_name: Some("Slack".into()),
                language_hint: Some(if asr_res.detected_lang == "da" {
                    "da-en".into()
                } else {
                    asr_res.detected_lang.clone()
                }),
                ..FormatContext::default()
            };
            let fmt_req = FormatRequest::new(&after_dict, format_mode)
                .with_context(fmt_ctx)
                .with_whispered(is_whispered);
            let res = fmt.format_smart(&fmt_req);
            (dict.apply_readonly(&res.text), res.latency_ms, res.used_llm)
        } else {
            let det = deterministic_clean(&after_dict);
            (dict.apply_readonly(&det.text), 0, false)
        };

        let total_ms = t0.elapsed().as_millis() as u64;

        sum_audio += audio_s;
        sum_asr += asr_res.asr_ms;
        sum_fmt += fmt_ms;
        sum_total += total_ms;

        println!(
            "{:<22} {:>5.2}s {:>5}ms {:>5}ms {:>5}ms {:>5} {:>4}  {}",
            clip_name,
            audio_s,
            asr_res.asr_ms,
            fmt_ms,
            total_ms,
            if used_llm { "yes" } else { "fast" },
            asr_res.detected_lang,
            final_text.replace('\n', " ↵ ")
        );
    }

    if let Some(fmt) = formatter {
        fmt.shutdown();
    }

    let n = wav_files.len() as f64;
    let rtf = if sum_audio > 0.0 {
        (sum_total as f64 / 1000.0) / sum_audio
    } else {
        0.0
    };
    println!("{}", "─".repeat(100));
    println!(
        "SUMMARY ({} clips, {:.2}s audio): avg_asr={:.1}ms | avg_fmt={:.1}ms | avg_total={:.1}ms | E2E RTF={:.4}x ({:.1}x realtime)",
        wav_files.len(),
        sum_audio,
        sum_asr as f64 / n,
        sum_fmt as f64 / n,
        sum_total as f64 / n,
        rtf,
        if rtf > 0.0 { 1.0 / rtf } else { 0.0 }
    );

    Ok(())
}

/// Collects sorted `.wav` paths from a directory, a single `.wav` file, or a `.jsonl` manifest.
pub fn collect_benchmark_wavs(target: &Path) -> Result<Vec<PathBuf>> {
    if !target.exists() {
        return Err(anyhow!("benchmark path does not exist: {}", target.display()));
    }

    if target.is_file() {
        let ext = target
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if ext == "jsonl" {
            let content = fs::read_to_string(target)
                .with_context(|| format!("failed to read JSONL {}", target.display()))?;
            let base_dir = target.parent().unwrap_or_else(|| Path::new("."));
            let mut out = Vec::new();
            for line in content.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let v: serde_json::Value = serde_json::from_str(trimmed)
                    .with_context(|| format!("invalid JSONL line in {}", target.display()))?;
                if let Some(p) = v
                    .get("audio_path")
                    .or_else(|| v.get("path"))
                    .and_then(serde_json::Value::as_str)
                {
                    let pb = PathBuf::from(p);
                    let resolved = if pb.is_absolute() {
                        pb
                    } else {
                        base_dir.join(pb)
                    };
                    if resolved.exists() {
                        out.push(resolved);
                    }
                }
            }
            return Ok(out);
        }
        return Ok(vec![target.to_path_buf()]);
    }

    let mut wavs = Vec::new();
    for entry in fs::read_dir(target)
        .with_context(|| format!("failed to list directory {}", target.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("wav"))
                .unwrap_or(false)
        {
            wavs.push(path);
        }
    }
    wavs.sort();
    Ok(wavs)
}

fn cmd_models(action: ModelsAction) -> Result<()> {
    let mut cfg = AppConfig::load()?;
    match action {
        ModelsAction::List => {
            println!("Visk models dir:   {}", visk_models_dir().display());
            println!("Shared models dir: {}", cfg.models_dir().display());
            println!("{:<22} {:<10} {:>7}  Description", "ID", "Status", "Size");
            println!("{}", "─".repeat(86));
            for spec in model_catalog() {
                let active = if spec.id == cfg.speech_model_id {
                    "*"
                } else {
                    " "
                };
                let status = if is_catalog_model_installed(&cfg, &spec) {
                    "installed"
                } else {
                    "missing"
                };
                println!(
                    "{}{:<21} {:<10} {:>5}MB  {}",
                    active, spec.id, status, spec.size_mb, spec.description
                );
            }
        }
        ModelsAction::Use { id } => {
            if AppConfig::find_model_spec(&id).is_none() {
                return Err(anyhow!(
                    "unknown model ID `{id}` (run `visk models list`)"
                ));
            }
            cfg.speech_model_id = id.clone();
            cfg.save()?;
            println!("Active speech model updated to `{id}`.");
        }
    }
    Ok(())
}

fn cmd_dict(action: DictAction) -> Result<()> {
    let path = default_dictionary_path();
    let mut dict = Dictionary::load_or_default(&path)?;
    match action {
        DictAction::List => {
            println!("Dictionary ({} entries, {} snippets):", dict.entries.len(), dict.snippets.len());
            for e in &dict.entries {
                match &e.from {
                    Some(from) => println!("  [replace] {:?} -> {:?} (hits={})", from, e.text, e.hits),
                    None => println!("  [fuzzy]   {:?} (hits={})", e.text, e.hits),
                }
            }
            for s in &dict.snippets {
                println!(
                    "  [snippet] {:?} -> {:?} (enabled={})",
                    s.trigger, s.expansion, s.enabled
                );
            }
        }
        DictAction::Add { from, to } => {
            dict.add_replacement(&from, &to);
            dict.save(&path)?;
            println!("Added replacement {:?} -> {:?} ({})", from, to, path.display());
        }
        DictAction::Test { text } => {
            let input = text.join(" ");
            let res = dict.apply(&input);
            println!("Input:  {input}");
            println!("Output: {}", res.text);
            println!(
                "Stats:  exact={} fuzzy={} snippets={}",
                res.exact_replacements, res.fuzzy_replacements, res.snippet_expansions
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_all_subcommands_cleanly() {
        let c1 = Cli::try_parse_from(["visk"]).expect("default");
        assert!(c1.command.is_none());

        let c2 = Cli::try_parse_from(["visk", "status"]).expect("status");
        assert!(matches!(c2.command, Some(Commands::Status)));

        let c3 = Cli::try_parse_from(["visk", "doctor"]).expect("doctor");
        assert!(matches!(c3.command, Some(Commands::Doctor { .. })));

        let c4 = Cli::try_parse_from([
            "visk",
            "transcribe",
            "/tmp/a.wav",
            "--format",
            "--mode",
            "slack",
            "--out",
            "srt",
        ])
        .expect("transcribe");
        assert!(matches!(c4.command, Some(Commands::Transcribe(_))));

        let c5 = Cli::try_parse_from([
            "visk",
            "bench",
            "/tmp/dir",
            "--format",
            "--mode",
            "email",
            "--predetected-lang",
        ])
        .expect("bench");
        assert!(matches!(c5.command, Some(Commands::Bench(_))));

        let c6 = Cli::try_parse_from(["visk", "models", "list"]).expect("models list");
        assert!(matches!(
            c6.command,
            Some(Commands::Models {
                action: ModelsAction::List
            })
        ));

        let c7 = Cli::try_parse_from(["visk", "dict", "test", "at", "github"])
            .expect("dict test");
        assert!(matches!(
            c7.command,
            Some(Commands::Dict {
                action: DictAction::Test { .. }
            })
        ));

        let c8 = Cli::try_parse_from(["visk", "--capture-qa", "/tmp/qa"]).expect("capture qa");
        assert_eq!(c8.capture_qa, Some(PathBuf::from("/tmp/qa")));

        let c9 = Cli::try_parse_from(["visk", "--background"]).expect("background");
        assert!(c9.background);
        assert!(!c1.background);
    }
}
