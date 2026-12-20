//! Dotspeak-grade secure loopback OpenAI-compatible & MCP HTTP server (`127.0.0.1:5123`).
//!
//! Security model:
//! - Strictly binds `127.0.0.1:<port>` (never `0.0.0.0`).
//! - Rejects ANY request with an `Origin` header (`403 Forbidden`) and rejects `OPTIONS` (`403`).
//! - Validates `Host` header strictly against `127.0.0.1[:port]` / `localhost[:port]` (`403`).
//! - Constant-time `Authorization: Bearer vsk_<token>` check on all endpoints except `GET /health`.
//! - Token persisted with `0600` Unix permissions at `~/Library/Application Support/visk/server_token`.
//! - Every response includes `Cache-Control: no-store`.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `GET  /v1/models/:id`
//! - `POST /v1/audio/transcriptions` (multipart `file` OR JSON `{"path": "..."}`)
//! - `POST /mcp` (JSON-RPC 2.0 `initialize`, `notifications/initialized`, `tools/list`, `tools/call`)

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, Context, Result};
use codictate_asr::AsrEngine;
use codictate_audio::CueStyle;
use codictate_core::{
    app_support_dir, model_catalog, AirpodsHfpMode as CoreAirpodsHfpMode,
    WhisperMode as CoreWhisperMode,
};
use codictate_formatter::FormatMode;
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use tracing::{info, warn};
use uuid::Uuid;

use crate::orchestrator::{to_audio_whisper_mode, DictationOrchestrator};
use crate::paths::is_catalog_model_installed;
use crate::recordings::{transcribe_audio_file, ExportFormat, FileTranscribeOptions};

/// Maximum accepted HTTP request body size (128 MiB for multi-minute audio uploads).
const MAX_REQUEST_BODY_BYTES: usize = 128 * 1024 * 1024;

/// Default persisted token file path (`~/Library/Application Support/visk/server_token`).
pub fn default_server_token_path() -> PathBuf {
    app_support_dir().join("server_token")
}

/// Loads the persisted `vsk_<token>` or generates a fresh 256-bit token with `0600` permissions.
pub fn load_or_create_server_token(path: &Path) -> Result<String> {
    if path.exists() {
        let existing = fs::read_to_string(path)
            .with_context(|| format!("failed to read server token at {}", path.display()))?;
        let trimmed = existing.trim();
        if trimmed.starts_with("vsk_") && trimmed.len() >= 20 {
            ensure_mode_0600(path);
            return Ok(trimmed.to_string());
        }
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create token dir {}", parent.display()))?;
    }

    // 256 bits of OS CSPRNG entropy (2 × UUID v4 hex).
    let token = format!(
        "vsk_{}{}",
        Uuid::new_v4().simple(),
        Uuid::new_v4().simple()
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
            .with_context(|| format!("failed to create server token at {}", path.display()))?;
        f.write_all(token.as_bytes())
            .context("failed to write server token")?;
    }

    #[cfg(not(unix))]
    {
        fs::write(path, &token)
            .with_context(|| format!("failed to write server token at {}", path.display()))?;
    }

    ensure_mode_0600(path);
    Ok(token)
}

fn ensure_mode_0600(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

/// Constant-time byte-slice comparison preventing timing side-channels on Bearer tokens.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Validates that the HTTP `Host` header strictly targets loopback (`127.0.0.1` or `localhost`).
pub fn is_valid_loopback_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if h.is_empty() {
        return false;
    }
    let hostname = if let Some((name, port_str)) = h.rsplit_once(':') {
        if port_str.parse::<u16>().is_err() {
            return false;
        }
        name
    } else {
        h.as_str()
    };
    matches!(hostname, "127.0.0.1" | "localhost")
}

/// Running handle for the local OpenAI + MCP HTTP server.
pub struct LocalApiServer {
    port: u16,
    token: String,
    server: Arc<Server>,
    worker: Option<JoinHandle<()>>,
}

impl LocalApiServer {
    /// Binds strictly on `127.0.0.1:<port>` (pass `0` for an ephemeral test port).
    pub fn start(
        port: u16,
        token: String,
        orchestrator: Arc<DictationOrchestrator>,
    ) -> Result<Self> {
        let bind_addr = format!("127.0.0.1:{port}");
        let server = Server::http(&bind_addr)
            .map_err(|e| anyhow!("failed to bind local API server on {bind_addr}: {e}"))?;
        let actual_port = server
            .server_addr()
            .to_ip()
            .map(|a| a.port())
            .unwrap_or(port);

        let server_arc = Arc::new(server);
        let server_worker = Arc::clone(&server_arc);
        let token_worker = token.clone();

        let worker = thread::Builder::new()
            .name("visk-http-api".to_string())
            .spawn(move || {
                for request in server_worker.incoming_requests() {
                    let orch = Arc::clone(&orchestrator);
                    let tok = token_worker.clone();
                    // Handle each HTTP request on a short-lived thread so /health never blocks
                    // behind a long audio transcription!
                    let _ = thread::Builder::new()
                        .name("visk-http-req".to_string())
                        .spawn(move || {
                            handle_request(request, &tok, &orch);
                        });
                }
            })
            .context("failed to spawn HTTP server loop")?;

        info!(
            port = actual_port,
            "Started secure loopback OpenAI + MCP server on 127.0.0.1:{actual_port}"
        );

        Ok(Self {
            port: actual_port,
            token,
            server: server_arc,
            worker: Some(worker),
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn stop(&mut self) {
        self.server.unblock();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LocalApiServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle_request(mut req: Request, expected_token: &str, orch: &DictationOrchestrator) {
    // 1. Reject OPTIONS preflight and ANY request carrying an Origin header (blocks CSRF/DNS rebinding).
    if *req.method() == Method::Options {
        respond_json(
            req,
            403,
            &json!({ "error": "CORS preflight rejected on local API" }),
        );
        return;
    }

    let mut host_header: Option<String> = None;
    let mut auth_header: Option<String> = None;
    let mut content_type_header: Option<String> = None;

    for h in req.headers() {
        if h.field.equiv("Origin") {
            respond_json(
                req,
                403,
                &json!({ "error": "requests with Origin header are forbidden" }),
            );
            return;
        }
        if h.field.equiv("Host") {
            host_header = Some(h.value.as_str().to_string());
        } else if h.field.equiv("Authorization") {
            auth_header = Some(h.value.as_str().to_string());
        } else if h.field.equiv("Content-Type") {
            content_type_header = Some(h.value.as_str().to_string());
        }
    }

    // 2. Validate Host header strictly against loopback.
    match host_header.as_deref() {
        Some(h) if is_valid_loopback_host(h) => {}
        _ => {
            respond_json(
                req,
                403,
                &json!({ "error": "invalid Host header (loopback only)" }),
            );
            return;
        }
    }

    let full_url = req.url().to_string();
    let path = full_url.split('?').next().unwrap_or(&full_url);

    // 3. Unauthenticated loopback liveness check.
    if *req.method() == Method::Get && path == "/health" {
        let (asr_ready, asr_model, fmt_status) = orch.engine_status();
        let airpods_hfp_status = orch.airpods_hfp_status();
        respond_json(
            req,
            200,
            &json!({
                "status": "ok",
                "version": env!("CARGO_PKG_VERSION"),
                "asr_ready": asr_ready,
                "asr_model": asr_model,
                "formatter_ready": fmt_status.is_ready(),
                "airpods_hfp_status": airpods_hfp_status,
            }),
        );
        return;
    }

    // 4. Constant-time Bearer token authentication for all other endpoints.
    let provided_token = auth_header
        .as_deref()
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .map(str::trim)
        .unwrap_or("");

    if !constant_time_eq(provided_token.as_bytes(), expected_token.as_bytes()) {
        respond_json(
            req,
            401,
            &json!({ "error": "unauthorized: invalid or missing Bearer token" }),
        );
        return;
    }

    // 5. Route authenticated endpoints.
    match (req.method(), path) {
        (Method::Get, "/config" | "/v1/config") => handle_get_config(req, orch),
        (Method::Post | Method::Patch, "/config" | "/v1/config") => {
            let body = match read_body_limited(&mut req, 64 * 1024) {
                Ok(b) => b,
                Err(err) => {
                    respond_json(req, 400, &json!({ "error": err.to_string() }));
                    return;
                }
            };
            handle_update_config(req, &body, orch);
        }
        (Method::Get, "/v1/models") => handle_list_models(req, orch),
        (Method::Get, p) if p.starts_with("/v1/models/") => {
            let model_id = p.trim_start_matches("/v1/models/");
            handle_get_model(req, orch, model_id);
        }
        (Method::Post, "/v1/audio/transcriptions") => {
            handle_audio_transcriptions(req, content_type_header.as_deref(), orch);
        }
        (Method::Post, "/mcp") => {
            let body = match read_body_limited(&mut req, MAX_REQUEST_BODY_BYTES) {
                Ok(b) => b,
                Err(err) => {
                    respond_json(req, 400, &json!({ "error": err.to_string() }));
                    return;
                }
            };
            handle_mcp(req, &body, orch);
        }
        _ => {
            respond_json(req, 404, &json!({ "error": "endpoint not found" }));
        }
    }
}

fn config_json_payload(orch: &DictationOrchestrator) -> Value {
    let cfg = orch.config_arc().read().clone();
    let airpods_hfp_status = orch.airpods_hfp_status();
    json!({
        "speech_model_id": cfg.speech_model_id,
        "language": cfg.language,
        "formatting_enabled": cfg.formatting_enabled,
        "local_screen_context": cfg.local_screen_context,
        "audio_ducking_level": cfg.audio_ducking_level,
        "sound_style": cfg.sound_style,
        "sound_effects_enabled": cfg.sound_effects_enabled,
        "whisper_mode": cfg.whisper_mode,
        "airpods_hfp_mode": cfg.airpods_hfp_mode,
        "airpods_hfp_status": airpods_hfp_status,
        "prefer_builtin_mic_over_bluetooth": cfg.prefer_builtin_mic_over_bluetooth,
        "http_api_port": cfg.http_api_port,
    })
}

fn handle_get_config(req: Request, orch: &DictationOrchestrator) {
    respond_json(req, 200, &config_json_payload(orch));
}

fn handle_update_config(req: Request, body: &[u8], orch: &DictationOrchestrator) {
    let patch: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(err) => {
            respond_json(
                req,
                400,
                &json!({ "error": format!("invalid JSON payload: {err}") }),
            );
            return;
        }
    };

    if let Some(wm_str) = patch.get("whisper_mode").and_then(Value::as_str) {
        let mode = match wm_str.trim().to_ascii_lowercase().as_str() {
            "off" => CoreWhisperMode::Off,
            "auto" => CoreWhisperMode::Auto,
            "boost" => CoreWhisperMode::Boost,
            other => {
                respond_json(
                    req,
                    400,
                    &json!({ "error": format!("invalid whisper_mode `{other}` (expected: off, auto, boost)") }),
                );
                return;
            }
        };
        orch.set_whisper_mode(mode);
    }

    if let Some(hfp_str) = patch.get("airpods_hfp_mode").and_then(Value::as_str) {
        let mode = match hfp_str.trim().to_ascii_lowercase().as_str() {
            "off" => CoreAirpodsHfpMode::Off,
            "high_stereo_only" => CoreAirpodsHfpMode::HighStereoOnly,
            "high_stereo_instant_mic" => CoreAirpodsHfpMode::HighStereoInstantMic,
            other => {
                respond_json(
                    req,
                    400,
                    &json!({ "error": format!("invalid airpods_hfp_mode `{other}` (expected: off, high_stereo_only, high_stereo_instant_mic)") }),
                );
                return;
            }
        };
        orch.set_airpods_hfp_mode(mode);
    }

    {
        let mut cfg = orch.config_arc().write();
        if let Some(enabled) = patch.get("formatting_enabled").and_then(Value::as_bool) {
            cfg.formatting_enabled = enabled;
        }
        if let Some(local_ctx) = patch.get("local_screen_context").and_then(Value::as_bool) {
            cfg.local_screen_context = local_ctx;
        }
        if let Some(duck) = patch.get("audio_ducking_level").and_then(Value::as_u64) {
            cfg.audio_ducking_level = (duck.min(100)) as u8;
        }
        if let Some(style) = patch.get("sound_style").and_then(Value::as_str) {
            let parsed = CueStyle::from_str_lossy(style);
            cfg.sound_style = parsed.as_str().to_string();
            cfg.sound_effects_enabled = parsed != CueStyle::Off;
            orch.set_sound_style(parsed);
        }
        if let Some(prefer_builtin) = patch
            .get("prefer_builtin_mic_over_bluetooth")
            .and_then(Value::as_bool)
        {
            cfg.prefer_builtin_mic_over_bluetooth = prefer_builtin;
        }
    }
    let _ = orch.save_config();
    respond_json(req, 200, &config_json_payload(orch));
}

fn handle_list_models(req: Request, orch: &DictationOrchestrator) {
    let cfg = orch.config_arc().read().clone();
    let data: Vec<Value> = model_catalog()
        .into_iter()
        .map(|spec| {
            let installed = is_catalog_model_installed(&cfg, &spec);
            json!({
                "id": spec.id,
                "object": "model",
                "owned_by": "visk",
                "display_name": spec.display_name,
                "languages": spec.languages,
                "size_mb": spec.size_mb,
                "installed": installed,
                "recommended_for_danglish": spec.recommended_for_danglish,
            })
        })
        .collect();
    respond_json(req, 200, &json!({ "object": "list", "data": data }));
}

fn handle_get_model(req: Request, orch: &DictationOrchestrator, model_id: &str) {
    let cfg = orch.config_arc().read().clone();
    if let Some(spec) = model_catalog().into_iter().find(|m| m.id == model_id) {
        let installed = is_catalog_model_installed(&cfg, &spec);
        respond_json(
            req,
            200,
            &json!({
                "id": spec.id,
                "object": "model",
                "owned_by": "visk",
                "display_name": spec.display_name,
                "languages": spec.languages,
                "size_mb": spec.size_mb,
                "installed": installed,
            }),
        );
    } else {
        respond_json(
            req,
            404,
            &json!({ "error": format!("model `{model_id}` not found") }),
        );
    }
}

fn handle_audio_transcriptions(
    mut req: Request,
    content_type: Option<&str>,
    orch: &DictationOrchestrator,
) {
    let body = match read_body_limited(&mut req, MAX_REQUEST_BODY_BYTES) {
        Ok(b) => b,
        Err(err) => {
            respond_json(req, 400, &json!({ "error": err.to_string() }));
            return;
        }
    };

    let ct = content_type.unwrap_or("").to_ascii_lowercase();
    let (file_path, temp_file, opts, format) = if ct.starts_with("multipart/form-data") {
        let Some(boundary) = extract_multipart_boundary(content_type.unwrap_or("")) else {
            respond_json(
                req,
                400,
                &json!({ "error": "multipart/form-data missing boundary" }),
            );
            return;
        };
        let parsed = match parse_multipart(&body, &boundary) {
            Ok(p) => p,
            Err(err) => {
                respond_json(req, 400, &json!({ "error": err.to_string() }));
                return;
            }
        };
        let Some((filename, file_bytes)) = parsed.file else {
            respond_json(
                req,
                400,
                &json!({ "error": "multipart payload missing `file` field" }),
            );
            return;
        };
        let ext = Path::new(&filename)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("wav");
        let tmp = std::env::temp_dir().join(format!("visk_upload_{}.{ext}", Uuid::new_v4()));
        if let Err(err) = fs::write(&tmp, &file_bytes) {
            respond_json(
                req,
                500,
                &json!({ "error": format!("failed to buffer uploaded audio: {err}") }),
            );
            return;
        }
        let format = parsed
            .fields
            .get("response_format")
            .and_then(|s| s.parse::<ExportFormat>().ok())
            .unwrap_or(ExportFormat::Json);
        let polish = parsed
            .fields
            .get("polish")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let default_wm = orch.config_arc().read().whisper_mode;
        let whisper_mode = parsed
            .fields
            .get("whisper_mode")
            .map(|s| CoreWhisperMode::from_str_lossy(s))
            .unwrap_or(default_wm);
        let opts = FileTranscribeOptions {
            language: parsed.fields.get("language").cloned(),
            initial_prompt: parsed.fields.get("prompt").cloned(),
            beam_size: 1,
            vad_model_path: orch.vad_path().cloned(),
            polish,
            format_mode: FormatMode::Document,
            whisper_mode: to_audio_whisper_mode(whisper_mode),
        };
        (tmp.clone(), Some(tmp), opts, format)
    } else {
        // JSON payload: `{"path": "/path/to/file.wav", "language": "...", "response_format": "...", "polish": false, "whisper_mode": "auto"}`
        let v: Value = match serde_json::from_slice(&body) {
            Ok(val) => val,
            Err(err) => {
                respond_json(
                    req,
                    400,
                    &json!({ "error": format!("invalid JSON payload: {err}") }),
                );
                return;
            }
        };
        let Some(path_str) = v.get("path").and_then(Value::as_str) else {
            respond_json(req, 400, &json!({ "error": "JSON payload missing `path`" }));
            return;
        };
        let format = v
            .get("response_format")
            .and_then(Value::as_str)
            .and_then(|s| s.parse::<ExportFormat>().ok())
            .unwrap_or(ExportFormat::Json);
        let polish = v.get("polish").and_then(Value::as_bool).unwrap_or(false);
        let default_wm = orch.config_arc().read().whisper_mode;
        let whisper_mode = v
            .get("whisper_mode")
            .and_then(Value::as_str)
            .map(CoreWhisperMode::from_str_lossy)
            .unwrap_or(default_wm);
        let opts = FileTranscribeOptions {
            language: v.get("language").and_then(Value::as_str).map(str::to_string),
            initial_prompt: v.get("prompt").and_then(Value::as_str).map(str::to_string),
            beam_size: 1,
            vad_model_path: orch.vad_path().cloned(),
            polish,
            format_mode: FormatMode::Document,
            whisper_mode: to_audio_whisper_mode(whisper_mode),
        };
        (PathBuf::from(path_str), None, opts, format)
    };

    let result = run_transcribe_on_orchestrator(orch, &file_path, &opts);
    if let Some(tmp) = temp_file {
        let _ = fs::remove_file(tmp);
    }

    match result {
        Ok(output) => {
            let rendered = output.render(format);
            let mime = match format {
                ExportFormat::Json | ExportFormat::VerboseJson => "application/json",
                ExportFormat::Vtt => "text/vtt; charset=utf-8",
                ExportFormat::Srt => "application/x-subrip; charset=utf-8",
                ExportFormat::Text => "text/plain; charset=utf-8",
            };
            respond_bytes(req, 200, mime, rendered.into_bytes());
        }
        Err(err) => {
            warn!(error = %err, "HTTP /v1/audio/transcriptions failed");
            respond_json(req, 500, &json!({ "error": err.to_string() }));
        }
    }
}

fn handle_mcp(req: Request, body: &[u8], orch: &DictationOrchestrator) {
    let rpc: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(err) => {
            respond_json(
                req,
                400,
                &json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {err}") }
                }),
            );
            return;
        }
    };

    let id = rpc.get("id").cloned().unwrap_or(Value::Null);
    let method = rpc.get("method").and_then(Value::as_str).unwrap_or("");
    let params = rpc.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            respond_json(
                req,
                200,
                &json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {
                            "tools": {}
                        },
                        "serverInfo": {
                            "name": "visk",
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }
                }),
            );
        }
        "notifications/initialized" => {
            respond_bytes(req, 202, "application/json", Vec::new());
        }
        "tools/list" => {
            respond_json(
                req,
                200,
                &json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "tools": [
                            {
                                "name": "transcribe",
                                "description": "Transcribe a local audio/video file (wav, mp3, m4a, mp4, mov, ogg, flac, webm) on Apple Silicon Metal 4 Whisper with optional Danglish LLM polish and safe non-overwriting file export.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "path": { "type": "string", "description": "Absolute path to local audio/video file." },
                                        "language": { "type": "string", "description": "Optional ISO language code (auto, da, en)." },
                                        "prompt": { "type": "string", "description": "Optional spelling hint prompt." },
                                        "format": { "type": "string", "enum": ["text", "json", "verbose_json", "srt", "vtt"], "default": "text" },
                                        "polish": { "type": "boolean", "default": false },
                                        "whisper_mode": { "type": "string", "enum": ["off", "auto", "boost"], "description": "Optional Whisper Mode acoustic preconditioning profile." },
                                        "save_to": { "type": "string", "description": "Optional output file path (refuses to overwrite existing files)." }
                                    },
                                    "required": ["path"]
                                }
                            },
                            {
                                "name": "list_models",
                                "description": "List Visk speech models, installation status, and active warm Metal 4 engine state.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {}
                                }
                            }
                        ]
                    }
                }),
            );
        }
        "tools/call" => {
            let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            match tool_name {
                "list_models" => {
                    let cfg = orch.config_arc().read().clone();
                    let (asr_ready, active_model, fmt_status) = orch.engine_status();
                    let catalog: Vec<Value> = model_catalog()
                        .into_iter()
                        .map(|m| {
                            let installed = is_catalog_model_installed(&cfg, &m);
                            json!({
                                "id": m.id,
                                "display_name": m.display_name,
                                "languages": m.languages,
                                "size_mb": m.size_mb,
                                "installed": installed,
                            })
                        })
                        .collect();
                    let payload = json!({
                        "active_model": active_model,
                        "asr_ready": asr_ready,
                        "formatter_ready": fmt_status.is_ready(),
                        "models": catalog
                    });
                    respond_json(
                        req,
                        200,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{ "type": "text", "text": payload.to_string() }],
                                "isError": false
                            }
                        }),
                    );
                }
                "transcribe" => {
                    let Some(path_str) = args.get("path").and_then(Value::as_str) else {
                        respond_mcp_tool_error(req, id, "missing required argument `path`");
                        return;
                    };
                    let format = args
                        .get("format")
                        .and_then(Value::as_str)
                        .and_then(|s| s.parse::<ExportFormat>().ok())
                        .unwrap_or(ExportFormat::Text);
                    let default_wm = orch.config_arc().read().whisper_mode;
                    let whisper_mode = args
                        .get("whisper_mode")
                        .and_then(Value::as_str)
                        .map(CoreWhisperMode::from_str_lossy)
                        .unwrap_or(default_wm);
                    let opts = FileTranscribeOptions {
                        language: args
                            .get("language")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        initial_prompt: args
                            .get("prompt")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        beam_size: 1,
                        vad_model_path: orch.vad_path().cloned(),
                        polish: args.get("polish").and_then(Value::as_bool).unwrap_or(false),
                        format_mode: FormatMode::Document,
                        whisper_mode: to_audio_whisper_mode(whisper_mode),
                    };

                    match run_transcribe_on_orchestrator(orch, Path::new(path_str), &opts) {
                        Ok(out) => {
                            let rendered = out.render(format);
                            if let Some(save_to) = args
                                .get("save_to")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                let dest = Path::new(save_to);
                                if let Err(err) = write_new_file_no_overwrite(dest, &rendered) {
                                    respond_mcp_tool_error(req, id, &err.to_string());
                                    return;
                                }
                            }
                            respond_json(
                                req,
                                200,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "content": [{ "type": "text", "text": rendered }],
                                        "isError": false
                                    }
                                }),
                            );
                        }
                        Err(err) => {
                            respond_mcp_tool_error(req, id, &err.to_string());
                        }
                    }
                }
                other => {
                    respond_json(
                        req,
                        200,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32601, "message": format!("Unknown MCP tool `{other}`") }
                        }),
                    );
                }
            }
        }
        other => {
            respond_json(
                req,
                200,
                &json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": format!("Method not found: `{other}`") }
                }),
            );
        }
    }
}

fn respond_mcp_tool_error(req: Request, id: Value, message: &str) {
    respond_json(
        req,
        200,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{ "type": "text", "text": message }],
                "isError": true
            }
        }),
    );
}

/// Safely creates a brand-new file and refuses to overwrite any existing file (`O_EXCL`).
pub fn write_new_file_no_overwrite(dest: &Path, contents: &str) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output dir {}", parent.display()))?;
    }
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dest)
        .with_context(|| {
            format!(
                "refusing to overwrite existing file (or cannot create): {}",
                dest.display()
            )
        })?;
    f.write_all(contents.as_bytes())
        .with_context(|| format!("failed to write output to {}", dest.display()))?;
    Ok(())
}

fn run_transcribe_on_orchestrator(
    orch: &DictationOrchestrator,
    path: &Path,
    opts: &FileTranscribeOptions,
) -> Result<crate::recordings::FileTranscriptionOutput> {
    let dict = orch.dictionary_arc().read().clone();
    let fmt = orch.formatter_arc();
    if let Some(local) = orch.local_whisper_snapshot() {
        transcribe_audio_file(local.as_ref() as &dyn AsrEngine, Some(fmt.as_ref()), &dict, path, opts)
    } else if let Some(remote) = orch.asr_snapshot() {
        transcribe_audio_file(remote.as_ref() as &dyn AsrEngine, Some(fmt.as_ref()), &dict, path, opts)
    } else {
        Err(anyhow!("ASR engine is still warming up or not loaded"))
    }
}

fn read_body_limited(req: &mut Request, max_bytes: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut limited = req.as_reader().take((max_bytes + 1) as u64);
    limited
        .read_to_end(&mut buf)
        .context("failed to read HTTP request body")?;
    if buf.len() > max_bytes {
        return Err(anyhow!("request body exceeds {} MiB limit", max_bytes / (1024 * 1024)));
    }
    Ok(buf)
}

fn respond_json(req: Request, status: u16, body: &Value) {
    respond_bytes(req, status, "application/json", body.to_string().into_bytes());
}

fn respond_bytes(req: Request, status: u16, content_type: &str, bytes: Vec<u8>) {
    let mut resp = Response::from_data(bytes).with_status_code(StatusCode(status));
    if let Ok(ct) = Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes()) {
        resp = resp.with_header(ct);
    }
    if let Ok(cc) = Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]) {
        resp = resp.with_header(cc);
    }
    let _ = req.respond(resp);
}

struct ParsedMultipart {
    fields: HashMap<String, String>,
    file: Option<(String, Vec<u8>)>,
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';') {
        let trimmed = part.trim();
        if let Some(rest) = trimmed
            .strip_prefix("boundary=")
            .or_else(|| trimmed.strip_prefix("BOUNDARY="))
        {
            let cleaned = rest.trim().trim_matches('"');
            if !cleaned.is_empty() {
                return Some(cleaned.to_string());
            }
        }
    }
    None
}

fn parse_multipart(body: &[u8], boundary: &str) -> Result<ParsedMultipart> {
    let delim = format!("--{boundary}").into_bytes();
    let mut fields = HashMap::new();
    let mut file: Option<(String, Vec<u8>)> = None;

    let mut positions = Vec::new();
    let mut pos = 0usize;
    while pos + delim.len() <= body.len() {
        if &body[pos..pos + delim.len()] == delim.as_slice() {
            positions.push(pos);
            pos += delim.len();
        } else {
            pos += 1;
        }
    }

    for window in positions.windows(2) {
        let part_start = window[0] + delim.len();
        let part_end = window[1];
        if part_start >= part_end {
            continue;
        }
        let mut part = &body[part_start..part_end];
        if part.starts_with(b"--") {
            break;
        }
        if let Some(rest) = part.strip_prefix(b"\r\n") {
            part = rest;
        } else if let Some(rest) = part.strip_prefix(b"\n") {
            part = rest;
        }
        if let Some(rest) = part.strip_suffix(b"\r\n") {
            part = rest;
        } else if let Some(rest) = part.strip_suffix(b"\n") {
            part = rest;
        }

        let (header_bytes, payload) = if let Some(idx) = find_subslice(part, b"\r\n\r\n") {
            (&part[..idx], &part[idx + 4..])
        } else if let Some(idx) = find_subslice(part, b"\n\n") {
            (&part[..idx], &part[idx + 2..])
        } else {
            continue;
        };

        let header_str = String::from_utf8_lossy(header_bytes);
        let mut field_name: Option<String> = None;
        let mut filename: Option<String> = None;

        for line in header_str.lines() {
            if line.to_ascii_lowercase().starts_with("content-disposition:") {
                field_name = extract_quoted_param(line, "name");
                filename = extract_quoted_param(line, "filename");
            }
        }

        if let Some(name) = field_name {
            if name == "file" || filename.is_some() {
                let fname = filename.unwrap_or_else(|| "audio.wav".to_string());
                file = Some((fname, payload.to_vec()));
            } else {
                fields.insert(name, String::from_utf8_lossy(payload).trim().to_string());
            }
        }
    }

    Ok(ParsedMultipart { fields, file })
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_quoted_param(header_line: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let idx = header_line.find(&needle)?;
    let rest = &header_line[idx + needle.len()..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_bridge::LoggingUiBridge;
    use codictate_core::{AppConfig, Dictionary, HistoryStore};
    use std::net::TcpStream;

    fn raw_http_request(port: u16, raw_req: &str) -> (u16, String, String) {
        let mut stream = TcpStream::connect(format!("127.0.0.1:{port}")).expect("connect");
        stream.write_all(raw_req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        let (head, body) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
        let status: u16 = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        (status, head.to_string(), body.to_string())
    }

    #[test]
    fn server_security_auth_origin_rejection_and_mcp_jsonrpc() {
        let tmp_tok =
            std::env::temp_dir().join(format!("visk_srv_tok_{}", Uuid::new_v4()));
        let token = load_or_create_server_token(&tmp_tok).expect("create token");
        assert!(token.starts_with("vsk_"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&tmp_tok).expect("meta").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "token file must be 0600");
        }

        let ui = Arc::new(LoggingUiBridge);
        let orch = Arc::new(
            DictationOrchestrator::new(
                AppConfig::default(),
                Dictionary::default_danglish(),
                std::env::temp_dir().join("codictate_srv_test_dict.json"),
                HistoryStore::open_in_memory().expect("history"),
                ui,
            )
            .expect("orch"),
        );

        let mut server = LocalApiServer::start(0, token.clone(), orch).expect("start server");
        let port = server.port();

        // 1. GET /health succeeds without Bearer auth and returns Cache-Control: no-store
        let (s1, h1, b1) = raw_http_request(
            port,
            &format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
        );
        assert_eq!(s1, 200);
        assert!(h1.to_ascii_lowercase().contains("cache-control: no-store"));
        assert!(b1.contains("\"status\":\"ok\""));
        assert!(b1.contains("\"airpods_hfp_status\""));

        // 2. Request with Origin header MUST be rejected with 403 Forbidden!
        let (s2, _, _) = raw_http_request(
            port,
            &format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(s2, 403);

        // 3. OPTIONS preflight MUST be rejected with 403 Forbidden!
        let (s3, _, _) = raw_http_request(
            port,
            &format!("OPTIONS /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
        );
        assert_eq!(s3, 403);

        // 4. Invalid Host header (DNS rebinding) MUST be rejected with 403!
        let (s4, _, _) = raw_http_request(
            port,
            "GET /health HTTP/1.1\r\nHost: attacker.evil.com\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(s4, 403);

        // 5. Missing/wrong Bearer token on /v1/models -> 401 Unauthorized!
        let (s5, _, _) = raw_http_request(
            port,
            &format!(
                "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer vsk_wrong\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(s5, 401);

        // 6. Valid Bearer token on /v1/models -> 200 OK
        let (s6, _, b6) = raw_http_request(
            port,
            &format!(
                "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(s6, 200);
        assert!(b6.contains("danglish-turbo-q8"));

        // 6b. GET /config & POST /config expose and update whisper_mode cleanly
        let (sc1, _, bc1) = raw_http_request(
            port,
            &format!(
                "GET /config HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(sc1, 200);
        assert!(bc1.contains("\"whisper_mode\":\"auto\""));
        assert!(bc1.contains("\"airpods_hfp_mode\":\"high_stereo_instant_mic\""));
        assert!(bc1.contains("\"airpods_hfp_status\""));

        let patch_body = r#"{"whisper_mode":"boost","airpods_hfp_mode":"high_stereo_only"}"#;
        let (sc2, _, bc2) = raw_http_request(
            port,
            &format!(
                "POST /config HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                patch_body.len(),
                patch_body
            ),
        );
        assert_eq!(sc2, 200);
        assert!(bc2.contains("\"whisper_mode\":\"boost\""));
        assert!(bc2.contains("\"airpods_hfp_mode\":\"high_stereo_only\""));

        // 7. MCP JSON-RPC `initialize` + `tools/list`
        let init_body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
        let (s7, _, b7) = raw_http_request(
            port,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                init_body.len(),
                init_body
            ),
        );
        assert_eq!(s7, 200);
        assert!(b7.contains("\"protocolVersion\":\"2024-11-05\""));
        assert!(b7.contains("\"visk\""));

        let list_body = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#;
        let (s8, _, b8) = raw_http_request(
            port,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                list_body.len(),
                list_body
            ),
        );
        assert_eq!(s8, 200);
        assert!(b8.contains("\"transcribe\""));
        assert!(b8.contains("\"list_models\""));

        // 8. Non-overwriting save_to safety check
        let existing_file = std::env::temp_dir().join(format!("codictate_no_overwrite_{}.txt", Uuid::new_v4()));
        fs::write(&existing_file, "do not clobber").expect("write");
        assert!(write_new_file_no_overwrite(&existing_file, "new").is_err());
        assert_eq!(fs::read_to_string(&existing_file).expect("read"), "do not clobber");

        server.stop();
        let _ = fs::remove_file(&tmp_tok);
        let _ = fs::remove_file(&existing_file);
    }
}
