//! Runtime asset & binary path discovery for both `cargo run` dev builds and packaged `.app` bundles.

use std::env;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use codictate_core::{model_catalog, AppConfig, SpeechModelBackend, SpeechModelSpec};

/// Discovers `ggml-silero-v6.2.0.bin` across packaged `.app/Contents/Resources/`,
/// workspace `assets/`, Application Support, and legacy Codictate locations.
pub fn resolve_silero_vad_path() -> Option<PathBuf> {
    let mut candidates = Vec::new();

    if let Ok(exe) = env::current_exe()
        && let Some(macos_dir) = exe.parent() {
            // Packaged .app bundle: Contents/MacOS/Visk -> Contents/Resources/ggml-silero-v6.2.0.bin
            candidates.push(macos_dir.join("../Resources/ggml-silero-v6.2.0.bin"));
        }

    if let Some(ws) = workspace_root_from_manifest() {
        candidates.push(ws.join("assets/ggml-silero-v6.2.0.bin"));
    }

    candidates.push(codictate_core::app_support_dir().join("ggml-silero-v6.2.0.bin"));
    candidates.push(PathBuf::from(
        "/Applications/Codictate.app/Contents/Resources/app/native-helpers/crispasr/ggml-silero-v6.2.0.bin",
    ));

    candidates.into_iter().find(|p| p.exists())
}

/// Discovers the static Metal 4 `llama-server` executable across bundled `.app/Contents/MacOS/`,
/// workspace `native-libs/bin/`, and `codictate-formatter`'s standard resolver.
pub fn resolve_llama_server_path() -> Option<PathBuf> {
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent() {
            let sibling = dir.join("llama-server");
            if sibling.exists() {
                return Some(sibling);
            }
        }

    if let Some(ws) = workspace_root_from_manifest() {
        let bundled = ws.join("native-libs/bin/llama-server");
        if bundled.exists() {
            return Some(bundled);
        }
    }

    codictate_formatter::resolve_binary_path(None).ok()
}

/// Optional developer checkpoint for Danglish Turbo: `VISK_DANGLISH_TURBO_MODEL`, or a
/// `phase1_mac_test/models/` folder next to the workspace.
pub fn phase1_danglish_turbo_path() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(p) = std::env::var_os("VISK_DANGLISH_TURBO_MODEL") {
        candidates.push(PathBuf::from(p));
    }
    if let Some(ws) = workspace_root_from_manifest()
        && let Some(scratch) = ws.parent()
    {
        candidates.push(
            scratch.join("phase1_mac_test/models/ggml-turbo_wise_asym_65_35_lang0-q8_0.bin"),
        );
    }
    candidates.into_iter().find(|p| p.exists())
}

/// Resolves a catalog spec across `visk/models/`, shared `codictate/models/`, and the
/// local Phase-1 Danglish Turbo checkpoint (zero disk duplication).
pub fn resolve_catalog_model_path(config: &AppConfig, spec: &SpeechModelSpec) -> Option<PathBuf> {
    if spec.backend == SpeechModelBackend::RemoteHttp {
        return None;
    }
    for dir in config.candidate_models_dirs() {
        if let Some(path) = spec.resolve_local_path(&dir)
            && path.exists()
        {
            return Some(path);
        }
    }
    if spec.id == "danglish-turbo-q8" {
        return phase1_danglish_turbo_path();
    }
    None
}

/// Returns `true` if a catalog model is installed in `visk/models/`, shared `codictate/models/`,
/// or the local Phase-1 Danglish checkpoint (or is a configured remote backend).
pub fn is_catalog_model_installed(config: &AppConfig, spec: &SpeechModelSpec) -> bool {
    match spec.backend {
        SpeechModelBackend::RemoteHttp => true,
        SpeechModelBackend::LocalWhisperMetal => resolve_catalog_model_path(config, spec).is_some(),
    }
}

/// Resolves a local GGML Whisper model path from an optional CLI override (direct path OR
/// catalog model ID), checking `visk/models/` first, then shared `codictate/models/`,
/// then the Phase-1 Danglish Turbo checkpoint before falling back to slower catalog weights.
pub fn resolve_local_speech_model(
    config: &AppConfig,
    override_spec: Option<&str>,
) -> Result<(String, PathBuf)> {
    let candidate_dirs = config.candidate_models_dirs();

    if let Some(raw) = override_spec.map(str::trim).filter(|s| !s.is_empty()) {
        let as_path = PathBuf::from(raw);
        if as_path.exists() {
            let id = as_path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.strip_prefix("ggml-").unwrap_or(s).to_string())
                .unwrap_or_else(|| "custom-whisper".to_string());
            return Ok((id, as_path));
        }

        // Check model catalog by ID across visk/models, codictate/models, and Phase-1 checkpoint.
        if let Some(spec) = AppConfig::find_model_spec(raw) {
            if spec.backend == SpeechModelBackend::RemoteHttp {
                return Err(anyhow!(
                    "model `{raw}` is a remote HTTP backend, not a local GGML file"
                ));
            }
            if let Some(path) = resolve_catalog_model_path(config, &spec) {
                return Ok((spec.id, path));
            }
            return Err(anyhow!(
                "catalog model `{raw}` is not installed under {}",
                config.models_dir().display()
            ));
        }

        // Check direct filename inside candidate model directories.
        for dir in &candidate_dirs {
            let in_dir = dir.join(raw);
            if in_dir.exists() {
                return Ok((raw.to_string(), in_dir));
            }
        }

        return Err(anyhow!(
            "speech model `{raw}` not found as a path or installed catalog model in {}",
            config.models_dir().display()
        ));
    }

    // 1. Check explicitly configured active model first (prefers visk/models -> codictate/models -> phase1 Danglish Turbo!).
    if let Some(active_spec) = AppConfig::find_model_spec(&config.speech_model_id)
        && let Some(path) = resolve_catalog_model_path(config, &active_spec)
    {
        return Ok((active_spec.id, path));
    }

    // 2. Fallback in catalog preference order (Visk Danglish Turbo first, then Large v3, etc.).
    for spec in model_catalog() {
        if let Some(path) = resolve_catalog_model_path(config, &spec) {
            return Ok((spec.id, path));
        }
    }

    let known: Vec<String> = model_catalog().into_iter().map(|m| m.id).collect();
    Err(anyhow!(
        "no local Whisper GGML model found in {} (known catalog IDs: {})",
        config.models_dir().display(),
        known.join(", ")
    ))
}

/// Resolves the local GGUF formatter model path (`Qwen3-4B-Q4_K_M.gguf` by default).
pub fn resolve_formatter_model(config: &AppConfig) -> Option<PathBuf> {
    let primary = config.resolve_formatter_model_path();
    if primary.exists() {
        return Some(primary);
    }
    codictate_formatter::default_model_path().filter(|p| p.exists())
}

fn workspace_root_from_manifest() -> Option<PathBuf> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
}
