//! Persistent application configuration and speech/formatter model catalog.
//!
//! Configuration lives in `~/Library/Application Support/visk/config.json`,
//! while `candidate_models_dirs()` checks `~/Library/Application Support/visk/models`
//! first and falls back to `~/Library/Application Support/codictate/models`
//! so existing multi-GB GGUF/GGML weights are reused with zero disk duplication.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::context::AppCategory;
use crate::prompts::PromptMode;

const APP_SUPPORT_SUBDIR: &str = "visk";
const LEGACY_CODICTATE_SUBDIR: &str = "codictate";

/// Returns `~/Library/Application Support` on macOS (or equivalent platform data dir).
pub fn system_app_support_root() -> PathBuf {
    dirs::data_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join("Library/Application Support")))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Returns `~/Library/Application Support/visk`.
pub fn app_support_dir() -> PathBuf {
    system_app_support_root().join(APP_SUPPORT_SUBDIR)
}

/// Returns `~/Library/Application Support/visk/models` (checked first for freshly trained Visk weights).
pub fn visk_models_dir() -> PathBuf {
    app_support_dir().join("models")
}

/// Returns `~/Library/Application Support/codictate/models` (shared existing multi-GB weights, 0 duplication).
pub fn default_models_dir() -> PathBuf {
    system_app_support_root()
        .join(LEGACY_CODICTATE_SUBDIR)
        .join("models")
}

/// Returns `~/Library/Application Support/visk/config.json`.
pub fn default_config_path() -> PathBuf {
    app_support_dir().join("config.json")
}

/// Returns `~/Library/Application Support/visk/dictionary.json`.
pub fn default_dictionary_path() -> PathBuf {
    app_support_dir().join("dictionary.json")
}

/// Returns `~/Library/Application Support/visk/history.db`.
pub fn default_history_db_path() -> PathBuf {
    app_support_dir().join("history.db")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotkeyMode {
    #[default]
    FnHold,
    FnDoubleTap,
    CommandOptionFn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FormattingMode {
    #[default]
    Auto,
    Raw,
}

/// Sensitivity & acoustic preconditioning mode for quiet / whispered speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WhisperMode {
    /// Disabled — raw microphone PCM passed directly to Whisper.
    Off,
    /// Automatic (default) — detects quiet whispered speech and applies acoustic
    /// preconditioning + relaxed ASR/LLM recovery without altering normal speech.
    #[default]
    Auto,
    /// Always-on Whisper Boost — aggressive low-level speech lift, transient suppression,
    /// relaxed Whisper thresholds, PTT Silero bypass, and contextual minimal-pair repair.
    Boost,
}

impl WhisperMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Boost => "boost",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "disabled" | "none" | "false" => Self::Off,
            "boost" | "on" | "always" | "whisper" => Self::Boost,
            _ => Self::Auto,
        }
    }
}

impl std::fmt::Display for WhisperMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Built-in AirPods 48 kHz High Stereo (`btfo=1`) + `<100 ms` Instant Mic mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AirpodsHfpMode {
    /// Disabled — leaves default macOS Bluetooth HFP profile untouched.
    Off,
    /// Keeps AirPods in 48 kHz High Stereo (`btfo=1`) without the instant-mic keeper.
    HighStereoOnly,
    /// Default — 48 kHz High Stereo (`btfo=1`) + `<100 ms` zero-stream Instant Mic (`InputKeeper`).
    #[default]
    HighStereoInstantMic,
}

impl AirpodsHfpMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::HighStereoOnly => "high_stereo_only",
            Self::HighStereoInstantMic => "high_stereo_instant_mic",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "disabled" | "none" | "false" => Self::Off,
            "high_stereo_only" | "stereo_only" | "48khz_only" => Self::HighStereoOnly,
            _ => Self::HighStereoInstantMic,
        }
    }
}

impl std::fmt::Display for AirpodsHfpMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Optional per-application override keyed by macOS bundle ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AppFormattingOverride {
    Auto,
    Raw,
    Email,
    Slack,
    IMessage,
    Code,
    Document,
    Command,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechModelBackend {
    LocalWhisperMetal,
    RemoteHttp,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechModelSpec {
    pub id: String,
    pub display_name: String,
    pub backend: SpeechModelBackend,
    /// Relative filename inside `models_dir()` for local models; `None` for remote endpoints.
    pub filename: Option<String>,
    /// Alternative filenames checked on disk if the primary filename isn't found.
    #[serde(default)]
    pub alternate_filenames: Vec<String>,
    pub size_mb: u32,
    pub languages: String,
    pub recommended_for_danglish: bool,
    pub description: String,
}

impl SpeechModelSpec {
    /// Resolves the local weight file path inside `models_dir`, checking primary and alternates.
    pub fn resolve_local_path(&self, models_dir: &Path) -> Option<PathBuf> {
        let primary = self.filename.as_deref()?;
        let primary_path = models_dir.join(primary);
        if primary_path.exists() {
            return Some(primary_path);
        }
        for alt in &self.alternate_filenames {
            let alt_path = models_dir.join(alt);
            if alt_path.exists() {
                return Some(alt_path);
            }
        }
        Some(primary_path)
    }

    /// Returns `true` if this model is ready on disk (or configured for remote HTTP).
    pub fn is_installed(&self, models_dir: &Path) -> bool {
        match self.backend {
            SpeechModelBackend::LocalWhisperMetal => self
                .resolve_local_path(models_dir)
                .map(|p| p.exists())
                .unwrap_or(false),
            SpeechModelBackend::RemoteHttp => true,
        }
    }
}

/// Built-in speech model catalog covering bilingual Danglish models, Whisper v3 models,
/// Edda Danish, and remote Tailscale `hviske-v6`.
pub fn model_catalog() -> Vec<SpeechModelSpec> {
    vec![
        SpeechModelSpec {
            id: "danglish-turbo-q8".into(),
            display_name: "Visk Danglish Turbo (Q8_0)".into(),
            backend: SpeechModelBackend::LocalWhisperMetal,
            filename: Some("ggml-visk-danglish-turbo-q8_0.bin".into()),
            alternate_filenames: vec![
                "ggml-danglish-turbo-q8_0.bin".into(),
                "ggml-turbo_wise_asym_65_35_lang0-q8_0.bin".into(),
                "danglish-turbo-q8_0.bin".into(),
            ],
            size_mb: 874,
            languages: "da/en (Danglish)".into(),
            recommended_for_danglish: true,
            description: "Default. Danish and English in the same sentence, also when whispered.".into(),
        },
        SpeechModelSpec {
            id: "danglish-large-v3".into(),
            display_name: "Visk Danglish Large (Q8_0)".into(),
            backend: SpeechModelBackend::LocalWhisperMetal,
            filename: Some("ggml-visk-danglish-large-q8_0.bin".into()),
            alternate_filenames: vec![
                "ggml-visk-danglish-large-q5_0.bin".into(),
                "ggml-lv3_danglish_v1_whisper-q8_0.bin".into(),
                "ggml-danglish-large-v3-q5_0.bin".into(),
                "ggml-danglish-large-v3.bin".into(),
                "ggml-danglish-large-v3-q8_0.bin".into(),
            ],
            size_mb: 1660,
            languages: "da/en (Danglish)".into(),
            recommended_for_danglish: true,
            description: "Whisper large-v3 Danglish fine-tune. Slower than Turbo.".into(),
        },
        SpeechModelSpec {
            id: "large-v3-turbo-q8_0".into(),
            display_name: "Whisper Large v3 Turbo (Q8_0)".into(),
            backend: SpeechModelBackend::LocalWhisperMetal,
            filename: Some("ggml-large-v3-turbo-q8_0.bin".into()),
            alternate_filenames: vec![],
            size_mb: 874,
            languages: "Multilingual (99 langs)".into(),
            recommended_for_danglish: true,
            description: "Low-latency multilingual Whisper Turbo quantized to Q8_0.".into(),
        },
        SpeechModelSpec {
            id: "large-v3-q5_0".into(),
            display_name: "Whisper Large v3 (Q5_0)".into(),
            backend: SpeechModelBackend::LocalWhisperMetal,
            filename: Some("ggml-large-v3-q5_0.bin".into()),
            alternate_filenames: vec![],
            size_mb: 1031,
            languages: "Multilingual (99 langs)".into(),
            recommended_for_danglish: true,
            description: "Balanced multilingual Whisper Large v3 Q5_0 (shared local weights).".into(),
        },
        SpeechModelSpec {
            id: "edda-v0.2-q8_0".into(),
            display_name: "Edda v0.2 Danish (Q8_0)".into(),
            backend: SpeechModelBackend::LocalWhisperMetal,
            filename: Some("ggml-edda-v0.2-q8_0.bin".into()),
            alternate_filenames: vec![],
            size_mb: 834,
            languages: "da (Danish)".into(),
            recommended_for_danglish: false,
            description: "Danish-specialized Whisper Turbo fine-tune (Q8_0).".into(),
        },
        SpeechModelSpec {
            id: "hviske-v6".into(),
            display_name: "Hviske v6 (Remote Tailscale GPU)".into(),
            backend: SpeechModelBackend::RemoteHttp,
            filename: None,
            alternate_filenames: vec![],
            size_mb: 0,
            languages: "da/en (Danglish)".into(),
            recommended_for_danglish: true,
            description: "Optional remote OpenAI-compatible Tailscale ASR endpoint (DGX Spark / GPU).".into(),
        },
    ]
}

fn default_true() -> bool {
    true
}

fn default_model_id() -> String {
    "danglish-turbo-q8".to_string()
}

fn default_formatter_model() -> String {
    "Qwen3-4B-Q4_K_M.gguf".to_string()
}

fn default_language() -> String {
    "auto".to_string()
}

fn default_ducking_level() -> u8 {
    15
}

fn default_sound_style() -> String {
    "subtle_glass".to_string()
}

fn default_http_api_port() -> u16 {
    5123
}

fn default_llama_server_port() -> u16 {
    5124
}

fn default_history_max_entries() -> usize {
    500
}

fn default_max_recording_seconds() -> u32 {
    300
}

/// Complete Visk configuration persisted at
/// `~/Library/Application Support/visk/config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    #[serde(default = "default_model_id")]
    pub speech_model_id: String,

    /// Optional custom models directory. When `None`, defaults to
    /// `~/Library/Application Support/codictate/models` to avoid duplicating weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_dir_override: Option<PathBuf>,

    /// Local formatter GGUF filename inside `models_dir()`.
    #[serde(default = "default_formatter_model")]
    pub formatter_model_filename: String,

    /// Whisper language code (`"auto"`, `"da"`, `"en"`).
    #[serde(default = "default_language")]
    pub language: String,

    #[serde(default)]
    pub hotkey: HotkeyMode,

    #[serde(default = "default_true")]
    pub streaming_preview: bool,

    #[serde(default = "default_true")]
    pub local_screen_context: bool,

    #[serde(default = "default_true")]
    pub formatting_enabled: bool,

    #[serde(default)]
    pub formatting_mode: FormattingMode,

    /// Per-app bundle ID overrides (e.g. `"com.apple.Terminal": "raw"`).
    #[serde(default)]
    pub per_app_mode_overrides: BTreeMap<String, AppFormattingOverride>,

    /// System audio volume percentage during recording (`0..=100`, default `15`).
    #[serde(default = "default_ducking_level")]
    pub audio_ducking_level: u8,

    #[serde(default = "default_true")]
    pub sound_effects_enabled: bool,

    /// Tactile sound preset (`"subtle_glass"`, `"warm_droplet"`, `"soft_tap"`, `"macos_tink"`, `"off"`).
    #[serde(default = "default_sound_style")]
    pub sound_style: String,

    /// Whisper acoustic preconditioning & decoder sensitivity (`"off" | "auto" | "boost"`).
    #[serde(default)]
    pub whisper_mode: WhisperMode,

    /// Built-in AirPods 48 kHz High Stereo + `<100 ms` Instant Mic mode (`"off" | "high_stereo_only" | "high_stereo_instant_mic"`).
    #[serde(default)]
    pub airpods_hfp_mode: AirpodsHfpMode,

    /// Optional desk setting: when `true`, captures from the built-in MacBook microphone even
    /// when AirPods/Bluetooth headphones are the system default (preserving 48 kHz A2DP stereo).
    /// Defaults to `false` so AirPods Pro 3 work seamlessly wherever worn.
    #[serde(default)]
    pub prefer_builtin_mic_over_bluetooth: bool,

    #[serde(default = "default_true")]
    pub history_enabled: bool,

    #[serde(default)]
    pub history_save_audio: bool,

    #[serde(default = "default_history_max_entries")]
    pub history_max_entries: usize,

    #[serde(default = "default_true")]
    pub auto_learn_dictionary: bool,

    #[serde(default = "default_true")]
    pub http_api_enabled: bool,

    #[serde(default = "default_http_api_port")]
    pub http_api_port: u16,

    #[serde(default = "default_llama_server_port")]
    pub llama_server_port: u16,

    /// Optional remote Tailscale `hviske-v6` (OpenAI Whisper-compatible) endpoint URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_asr_endpoint: Option<String>,

    /// Optional Bearer API key for `remote_asr_endpoint`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_asr_api_key: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_display_name: Option<String>,

    #[serde(default = "default_max_recording_seconds")]
    pub max_recording_seconds: u32,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            speech_model_id: default_model_id(),
            models_dir_override: None,
            formatter_model_filename: default_formatter_model(),
            language: default_language(),
            hotkey: HotkeyMode::FnHold,
            streaming_preview: true,
            local_screen_context: true,
            formatting_enabled: true,
            formatting_mode: FormattingMode::Auto,
            per_app_mode_overrides: BTreeMap::new(),
            audio_ducking_level: default_ducking_level(),
            sound_effects_enabled: true,
            sound_style: default_sound_style(),
            whisper_mode: WhisperMode::Auto,
            airpods_hfp_mode: AirpodsHfpMode::HighStereoInstantMic,
            prefer_builtin_mic_over_bluetooth: false,
            history_enabled: true,
            history_save_audio: false,
            history_max_entries: default_history_max_entries(),
            auto_learn_dictionary: true,
            http_api_enabled: true,
            http_api_port: default_http_api_port(),
            llama_server_port: default_llama_server_port(),
            remote_asr_endpoint: None,
            remote_asr_api_key: None,
            user_display_name: None,
            max_recording_seconds: default_max_recording_seconds(),
        }
    }
}

impl AppConfig {
    /// Loads configuration from `~/Library/Application Support/visk/config.json`,
    /// returning defaults if the file does not exist yet.
    pub fn load() -> Result<Self> {
        Self::load_from(&default_config_path())
    }

    /// Loads configuration from an explicit path, returning defaults if absent.
    pub fn load_from(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config at {}", path.display()))?;
        let mut cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse config JSON at {}", path.display()))?;
        cfg.sanitize();
        Ok(cfg)
    }

    /// Atomically persists configuration to `~/Library/Application Support/visk/config.json`.
    pub fn save(&self) -> Result<()> {
        self.save_to(&default_config_path())
    }

    /// Atomically persists configuration to an explicit path.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create config dir {}", parent.display()))?;
        }
        let mut copy = self.clone();
        copy.sanitize();
        let json = serde_json::to_string_pretty(&copy).context("failed to serialize config")?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json)
            .with_context(|| format!("failed to write temp config at {}", tmp.display()))?;
        fs::rename(&tmp, path)
            .with_context(|| format!("failed to rename temp config into {}", path.display()))?;
        Ok(())
    }

    /// Clamps numeric settings into safe ranges.
    pub fn sanitize(&mut self) {
        self.audio_ducking_level = self.audio_ducking_level.min(100);
        if self.http_api_port == 0 {
            self.http_api_port = default_http_api_port();
        }
        if self.llama_server_port == 0 {
            self.llama_server_port = default_llama_server_port();
        }
        if self.max_recording_seconds == 0 {
            self.max_recording_seconds = default_max_recording_seconds();
        }
    }

    /// Returns ordered candidate model directories: custom override (if set),
    /// `~/Library/Application Support/visk/models` (new Visk weights), and shared
    /// `~/Library/Application Support/codictate/models` (reused weights with 0 disk duplication).
    pub fn candidate_models_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = Vec::with_capacity(3);
        if let Some(custom) = &self.models_dir_override {
            dirs.push(custom.clone());
        }
        let visk_dir = visk_models_dir();
        if !dirs.contains(&visk_dir) {
            dirs.push(visk_dir);
        }
        let shared = default_models_dir();
        if !dirs.contains(&shared) {
            dirs.push(shared);
        }
        dirs
    }

    /// Returns the effective models directory (defaults to shared
    /// `~/Library/Application Support/codictate/models`).
    pub fn models_dir(&self) -> PathBuf {
        self.models_dir_override
            .clone()
            .unwrap_or_else(default_models_dir)
    }

    /// Looks up a speech model spec from the built-in catalog by ID.
    pub fn find_model_spec(model_id: &str) -> Option<SpeechModelSpec> {
        model_catalog().into_iter().find(|m| m.id == model_id)
    }

    /// Resolves the active local speech model weight path across candidate model directories.
    pub fn resolve_active_speech_model_path(&self) -> Option<PathBuf> {
        let spec = Self::find_model_spec(&self.speech_model_id)?;
        for dir in self.candidate_models_dirs() {
            if let Some(path) = spec.resolve_local_path(&dir)
                && path.exists()
            {
                return Some(path);
            }
        }
        spec.resolve_local_path(&self.models_dir())
    }

    /// Picks the highest-priority installed local model across `visk/models` and shared
    /// `codictate/models`, checking `speech_model_id` first then catalog priority order.
    pub fn best_installed_local_model(&self) -> Option<(SpeechModelSpec, PathBuf)> {
        let dirs = self.candidate_models_dirs();
        let catalog = model_catalog();

        // Check selected model first across all candidate dirs.
        if let Some(spec) = catalog.iter().find(|m| m.id == self.speech_model_id)
            && spec.backend == SpeechModelBackend::LocalWhisperMetal
        {
            for dir in &dirs {
                if let Some(path) = spec.resolve_local_path(dir)
                    && path.exists()
                {
                    return Some((spec.clone(), path));
                }
            }
        }

        // Fallback in catalog preference order (preferring Danglish Turbo in visk/models first).
        for spec in catalog {
            if spec.backend == SpeechModelBackend::LocalWhisperMetal {
                for dir in &dirs {
                    if let Some(path) = spec.resolve_local_path(dir)
                        && path.exists()
                    {
                        return Some((spec, path));
                    }
                }
            }
        }

        None
    }

    /// Resolves the local formatter GGUF path, checking the fine-tuned Danglish formatter first
    /// (Hugging Face name, then the training-run name), then the configured `formatter_model_filename`,
    /// across `visk/models/` and shared `codictate/models/`.
    pub fn resolve_formatter_model_path(&self) -> PathBuf {
        let preferred_names = [
            "visk-danglish-formatter-Q4_K_M.gguf",
            "Qwen3-4B-Danglish-Formatter-Q4_K_M.gguf",
            self.formatter_model_filename.as_str(),
        ];
        for dir in self.candidate_models_dirs() {
            for name in preferred_names {
                let candidate = dir.join(name);
                if candidate.exists() {
                    return candidate;
                }
            }
        }
        self.models_dir().join(&self.formatter_model_filename)
    }

    /// Determines the effective formatting decision (`None` = Raw / bypass LLM,
    /// `Some(PromptMode)` = run LLM formatter in that mode) taking global toggles and
    /// `per_app_mode_overrides` into account.
    pub fn resolve_prompt_mode(
        &self,
        bundle_id: Option<&str>,
        category: AppCategory,
    ) -> Option<PromptMode> {
        if !self.formatting_enabled {
            return None;
        }

        if let Some(bid) = bundle_id
            && let Some(&override_mode) = self.per_app_mode_overrides.get(bid) {
                return match override_mode {
                    AppFormattingOverride::Raw => None,
                    AppFormattingOverride::Auto => Some(PromptMode::from_category(category)),
                    AppFormattingOverride::Email => Some(PromptMode::Email),
                    AppFormattingOverride::Slack => Some(PromptMode::Slack),
                    AppFormattingOverride::IMessage => Some(PromptMode::IMessage),
                    AppFormattingOverride::Code => Some(PromptMode::Code),
                    AppFormattingOverride::Document => Some(PromptMode::Document),
                    AppFormattingOverride::Command => Some(PromptMode::Command),
                };
            }

        match self.formatting_mode {
            FormattingMode::Raw => None,
            FormattingMode::Auto => Some(PromptMode::from_category(category)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_codictate_rs_spec_and_reuse_legacy_models_dir() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.hotkey, HotkeyMode::FnHold);
        assert!(cfg.streaming_preview);
        assert!(cfg.local_screen_context);
        assert!(cfg.formatting_enabled);
        assert_eq!(cfg.formatting_mode, FormattingMode::Auto);
        assert_eq!(cfg.audio_ducking_level, 15);
        assert_eq!(cfg.whisper_mode, WhisperMode::Auto);
        assert_eq!(cfg.airpods_hfp_mode, AirpodsHfpMode::HighStereoInstantMic);
        assert!(!cfg.prefer_builtin_mic_over_bluetooth);
        assert!(!cfg.history_save_audio);
        assert!(cfg.auto_learn_dictionary);
        assert_eq!(cfg.http_api_port, 5123);

        let models_dir = cfg.models_dir();
        assert!(
            models_dir.ends_with("codictate/models"),
            "unexpected models_dir: {}",
            models_dir.display()
        );
        assert!(default_config_path().ends_with("visk/config.json"));
        assert!(visk_models_dir().ends_with("visk/models"));
    }

    #[test]
    fn model_catalog_contains_all_required_specs() {
        let catalog = model_catalog();
        let ids: Vec<&str> = catalog.iter().map(|m| m.id.as_str()).collect();
        for required in [
            "danglish-turbo-q8",
            "danglish-large-v3",
            "large-v3-turbo-q8_0",
            "large-v3-q5_0",
            "edda-v0.2-q8_0",
            "hviske-v6",
        ] {
            assert!(ids.contains(&required), "missing model {required}");
        }
    }

    #[test]
    fn per_app_overrides_take_precedence_over_global_mode() {
        let mut cfg = AppConfig::default();
        cfg.per_app_mode_overrides
            .insert("com.apple.Terminal".into(), AppFormattingOverride::Raw);
        cfg.per_app_mode_overrides
            .insert("com.apple.Safari".into(), AppFormattingOverride::Email);

        assert_eq!(
            cfg.resolve_prompt_mode(Some("com.apple.Terminal"), AppCategory::Code),
            None
        );
        assert_eq!(
            cfg.resolve_prompt_mode(Some("com.apple.Safari"), AppCategory::Browser),
            Some(PromptMode::Email)
        );
        assert_eq!(
            cfg.resolve_prompt_mode(Some("com.tinyspeck.slackmacgap"), AppCategory::Slack),
            Some(PromptMode::Slack)
        );

        cfg.formatting_mode = FormattingMode::Raw;
        assert_eq!(
            cfg.resolve_prompt_mode(Some("com.tinyspeck.slackmacgap"), AppCategory::Slack),
            None
        );
    }

    #[test]
    fn config_save_load_roundtrip_and_sanitization() {
        let path = std::env::temp_dir().join(format!(
            "codictate_cfg_test_{}.json",
            uuid::Uuid::new_v4()
        ));
        let cfg = AppConfig {
            hotkey: HotkeyMode::FnDoubleTap,
            audio_ducking_level: 150, // should clamp to 100
            remote_asr_endpoint: Some(
                "https://spark.tailnet.ts.net/v1/audio/transcriptions".into(),
            ),
            remote_asr_api_key: Some("secret-token".into()),
            ..Default::default()
        };

        cfg.save_to(&path).expect("save config");
        let loaded = AppConfig::load_from(&path).expect("load config");
        assert_eq!(loaded.hotkey, HotkeyMode::FnDoubleTap);
        assert_eq!(loaded.audio_ducking_level, 100);
        assert_eq!(
            loaded.remote_asr_endpoint.as_deref(),
            Some("https://spark.tailnet.ts.net/v1/audio/transcriptions")
        );

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn whisper_mode_serde_defaults_and_legacy_config_compat() {
        // Legacy config JSON without `whisper_mode` loads cleanly as WhisperMode::Auto
        let legacy = r#"{"speech_model_id": "danglish-turbo-q8", "audio_ducking_level": 20}"#;
        let parsed: AppConfig = serde_json::from_str(legacy).expect("parse legacy config");
        assert_eq!(parsed.whisper_mode, WhisperMode::Auto);

        for (mode, expected) in [
            (WhisperMode::Off, "\"off\""),
            (WhisperMode::Auto, "\"auto\""),
            (WhisperMode::Boost, "\"boost\""),
        ] {
            let s = serde_json::to_string(&mode).expect("serialize whisper_mode");
            assert_eq!(s, expected);
            let back: WhisperMode = serde_json::from_str(&s).expect("deserialize whisper_mode");
            assert_eq!(back, mode);
            assert_eq!(WhisperMode::from_str_lossy(mode.as_str()), mode);
        }
        assert_eq!(WhisperMode::from_str_lossy("unknown"), WhisperMode::Auto);
        assert_eq!(parsed.airpods_hfp_mode, AirpodsHfpMode::HighStereoInstantMic);
        for (mode, expected) in [
            (AirpodsHfpMode::Off, "\"off\""),
            (AirpodsHfpMode::HighStereoOnly, "\"high_stereo_only\""),
            (AirpodsHfpMode::HighStereoInstantMic, "\"high_stereo_instant_mic\""),
        ] {
            let s = serde_json::to_string(&mode).expect("serialize airpods_hfp_mode");
            assert_eq!(s, expected);
            let back: AirpodsHfpMode = serde_json::from_str(&s).expect("deserialize airpods_hfp_mode");
            assert_eq!(back, mode);
            assert_eq!(AirpodsHfpMode::from_str_lossy(mode.as_str()), mode);
        }
    }
}
