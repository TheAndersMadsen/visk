//! `visk-server`: streaming dictation server for the Visk iPhone keyboard (whisper.cpp on CPU).
//!
//! Paths default to the working directory; override them with `VISK_*` environment variables.
//!
//! Endpoints:
//! - `GET  /health`                   (unauthenticated health & model metadata)
//! - `GET  /v1/stream`                (authenticated WebSocket incremental streaming protocol)
//! - `POST /v1/audio/transcriptions`  (authenticated OpenAI-compatible multipart WAV/PCM fallback)
//! - `POST /v1/admin/reload`          (authenticated 1-command hot-swap reload of `active-asr.bin`)

mod audio;
mod context;
mod dictionary;
mod fast_path;
mod ffi;
mod incremental;
mod llm_hook;
mod whisper_dsp;
mod whisper_engine;

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Multipart, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::task::JoinHandle;
use tracing::{error, info, warn};
use uuid::Uuid;

use crate::audio::{decode_pcm_f32le, decode_pcm_s16le, decode_wav_bytes_to_16k_mono};
use crate::context::{build_whisper_initial_prompt, format_for_cursor_insertion};
use crate::dictionary::Dictionary;
use crate::fast_path::deterministic_clean;
use crate::incremental::{IncrementalAsrSession, IncrementalConfig, IncrementalTickOutcome};
use crate::llm_hook::LlmHook;
use crate::whisper_dsp::{precondition_audio, WhisperDspMode};
use crate::whisper_engine::{
    TranscriptionRequest, WhisperEngine, WhisperEngineConfig, SAMPLE_RATE, WHISPER_LOGPROB_THOLD,
    WHISPER_NO_SPEECH_THOLD, WHISPER_VAD_MIN_SILENCE_MS, WHISPER_VAD_MIN_SPEECH_MS,
    WHISPER_VAD_SPEECH_PAD_MS, WHISPER_VAD_THRESHOLD,
};

const MAX_UPLOAD_BYTES: usize = 64 * 1024 * 1024;
const PREVIEW_INTERVAL_MS: u64 = 1200;
const MIN_NEW_SAMPLES_FOR_PREVIEW: usize = 6_400; // 400 ms at 16 kHz

struct AppState {
    engine: Arc<WhisperEngine>,
    dictionary: Arc<Dictionary>,
    llm_hook: Option<LlmHook>,
    token: String,
    model_path: PathBuf,
    /// Beam size for committed clauses and final transcripts (live previews stay greedy).
    beam_size: i32,
    started_at: Instant,
}

#[derive(Deserialize)]
struct WsAuthQuery {
    token: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum ClientControlFrame {
    Start {
        #[serde(default = "default_pcm_format")]
        format: String,
        #[serde(default = "default_sample_rate")]
        sample_rate: u32,
        #[serde(default = "default_channels")]
        channels: u16,
        #[serde(default)]
        layout_lang: Option<String>,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        context_before: Option<String>,
        #[serde(default = "default_mode")]
        mode: String,
        #[serde(default)]
        whisper_mode: bool,
        #[serde(default)]
        preconditioned: bool,
    },
    Stop,
    Cancel,
}

fn default_pcm_format() -> String {
    "pcm_s16le".to_string()
}

fn default_sample_rate() -> u32 {
    16_000
}

fn default_channels() -> u16 {
    1
}

fn default_mode() -> String {
    "ios".to_string()
}

#[derive(Debug, Serialize)]
struct FinalPayload {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
    raw: String,
    detected_lang: String,
    asr_ms: u64,
    total_ms: u64,
    audio_secs: f64,
    tail_secs: f64,
    audio_ctx: i32,
    commits: usize,
    model: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "visk_server=info".into()),
        )
        .init();

    let bind_addr: SocketAddr = std::env::var("VISK_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8780".to_string())
        .parse()
        .context("invalid VISK_BIND address")?;

    let model_path = PathBuf::from(
        std::env::var("VISK_MODEL_PATH")
            .unwrap_or_else(|_| "models/active-asr.bin".to_string()),
    );
    let vad_path = PathBuf::from(
        std::env::var("VISK_VAD_PATH")
            .unwrap_or_else(|_| "models/ggml-silero-v6.2.0.bin".to_string()),
    );
    let token_path = PathBuf::from(
        std::env::var("VISK_TOKEN_PATH")
            .unwrap_or_else(|_| "server_token".to_string()),
    );
    let dict_path = PathBuf::from(
        std::env::var("VISK_DICT_PATH")
            .unwrap_or_else(|_| "dictionary.json".to_string()),
    );
    let n_threads: i32 = std::env::var("VISK_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let flash_attn = env_flag("VISK_FLASH_ATTN", true);
    // Uses the GPU backend whisper.cpp was built with (Vulkan on Linux); falls back to the CPU.
    let use_gpu = env_flag("VISK_GPU", true);
    // Beam search for final transcripts: 5 is clearly more accurate than greedy (1) on Danglish.
    let beam_size: i32 = std::env::var("VISK_BEAM_SIZE")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(5)
        .clamp(1, 8);
    // `full` (default): final transcripts see the whole 30 s encoder window. `dynamic`: crop it to
    // the clip length like the live previews do (faster on a CPU, less accurate).
    let full_final_audio_ctx = !std::env::var("VISK_FINAL_AUDIO_CTX")
        .map(|v| v.trim().eq_ignore_ascii_case("dynamic"))
        .unwrap_or(false);

    let token = load_or_create_token(&token_path)?;
    let dictionary = Arc::new(Dictionary::load_or_default(&dict_path)?);
    let llm_hook = LlmHook::from_env();

    info!(
        bind = %bind_addr,
        model = %model_path.display(),
        vad = %vad_path.display(),
        dict_entries = dictionary.entries.len(),
        n_threads,
        flash_attn,
        use_gpu,
        full_final_audio_ctx,
        beam_size,
        llm_enabled = llm_hook.is_some(),
        llm_url = llm_hook.as_ref().map(|h| h.url()).unwrap_or("disabled"),
        "Starting visk-server"
    );

    let engine = Arc::new(WhisperEngine::new(WhisperEngineConfig {
        model_path: model_path.clone(),
        vad_model_path: vad_path.exists().then_some(vad_path),
        use_gpu,
        full_final_audio_ctx,
        flash_attn,
        n_threads,
        quiet_logs: true,
    })?);

    let state = Arc::new(AppState {
        engine,
        dictionary,
        llm_hook,
        token,
        model_path,
        beam_size,
        started_at: Instant::now(),
    });

    let protected = Router::new()
        .route("/v1/stream", get(handle_ws_upgrade))
        .route("/v1/audio/transcriptions", post(handle_audio_transcriptions))
        .route("/v1/admin/reload", post(handle_reload_model))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_bearer_auth_middleware,
        ));

    let app = Router::new()
        .route("/health", get(handle_health))
        .merge(protected)
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .with_context(|| format!("failed to bind {bind_addr}"))?;

    info!(addr = %bind_addr, "visk-server listening, model loaded");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("axum server exited with error")?;

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Shutdown signal received, exiting cleanly");
}

fn no_store_json(status: StatusCode, value: serde_json::Value) -> Response {
    let mut resp = (status, Json(value)).into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

async fn require_bearer_auth_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let query_token = req.uri().query().and_then(|q| {
        q.split('&').find_map(|pair| {
            let (k, v) = pair.split_once('=')?;
            (k == "token").then_some(v)
        })
    });
    if !check_bearer_auth(req.headers(), query_token, &state.token) {
        return no_store_json(StatusCode::UNAUTHORIZED, json!({"error": "unauthorized"}));
    }
    next.run(req).await
}

fn check_bearer_auth(headers: &HeaderMap, query_token: Option<&str>, expected: &str) -> bool {
    if let Some(auth_val) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok())
        && let Some(provided) = auth_val.strip_prefix("Bearer ").map(str::trim)
        && constant_time_eq(provided.as_bytes(), expected.as_bytes())
    {
        return true;
    }
    if let Some(qt) = query_token.map(str::trim).filter(|s| !s.is_empty())
        && constant_time_eq(qt.as_bytes(), expected.as_bytes())
    {
        return true;
    }
    false
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn load_or_create_token(path: &Path) -> Result<String> {
    if path.exists() {
        let existing = fs::read_to_string(path)
            .with_context(|| format!("failed to read token file {}", path.display()))?;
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
            .with_context(|| format!("failed to create token file {}", path.display()))?;
        f.write_all(token.as_bytes())?;
        f.write_all(b"\n")?;
    }
    #[cfg(not(unix))]
    {
        fs::write(path, format!("{token}\n"))?;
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
}

fn env_flag(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(default)
}

async fn handle_health(State(state): State<Arc<AppState>>) -> Response {
    no_store_json(
        StatusCode::OK,
        json!({
            "ok": true,
            "status": "ok",
            "service": "visk-server",
            "model": state.engine.active_model_id(),
            "model_file": state.engine.active_model_file(),
            "ready": true,
            "whisper_mode_supported": true,
            "cpu_threads": state.engine.n_threads(),
            "gpu": state.engine.uses_gpu(),
            "beam_size": state.beam_size,
            "audio_ctx_dynamic": !state.engine.full_final_audio_ctx(),
            "vad_loaded": state.engine.has_vad(),
            "dictionary_entries": state.dictionary.entries.len(),
            "llm_enabled": state.llm_hook.is_some(),
            "load_ms": state.engine.last_load_ms(),
            "uptime_secs": state.started_at.elapsed().as_secs()
        }),
    )
}

async fn handle_reload_model(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !check_bearer_auth(&headers, None, &state.token) {
        return no_store_json(StatusCode::UNAUTHORIZED, json!({"error": "unauthorized"}));
    }
    let engine = state.engine.clone();
    let path = state.model_path.clone();
    match tokio::task::spawn_blocking(move || engine.reload_model(&path)).await {
        Ok(Ok((model_id, load_ms))) => no_store_json(
            StatusCode::OK,
            json!({
                "status": "reloaded",
                "model": model_id,
                "load_ms": load_ms
            }),
        ),
        Ok(Err(err)) => no_store_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"error": err.to_string()}),
        ),
        Err(err) => no_store_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"error": format!("reload task failed: {err}")}),
        ),
    }
}

async fn handle_ws_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<WsAuthQuery>,
) -> Response {
    if !check_bearer_auth(&headers, query.token.as_deref(), &state.token) {
        return no_store_json(StatusCode::UNAUTHORIZED, json!({"error": "unauthorized"}));
    }
    ws.on_upgrade(move |socket| handle_ws_connection(socket, state))
}

struct ActiveStream {
    session_id: String,
    format: String,
    sample_rate: u32,
    channels: u16,
    context_before: String,
    mode: String,
    pcm_buf: Arc<Mutex<Vec<f32>>>,
    asr_session: Arc<Mutex<IncrementalAsrSession>>,
    preview_abort: Arc<AtomicBool>,
    last_preview_at: Instant,
    last_preview_samples: usize,
    last_emitted_partial: String,
}

struct BgTickOutput {
    outcome: IncrementalTickOutcome,
    snapshot_samples: usize,
}

async fn await_optional_worker(
    worker: &mut Option<JoinHandle<Result<BgTickOutput>>>,
) -> Result<BgTickOutput> {
    match worker {
        Some(handle) => match handle.await {
            Ok(res) => res,
            Err(join_err) => Err(anyhow::anyhow!("background worker panicked: {join_err}")),
        },
        None => std::future::pending().await,
    }
}

async fn handle_ws_connection(socket: WebSocket, state: Arc<AppState>) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let mut active: Option<ActiveStream> = None;
    let mut bg_worker: Option<JoinHandle<Result<BgTickOutput>>> = None;
    let mut tick_interval = tokio::time::interval(Duration::from_millis(200));
    tick_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            bg_res = await_optional_worker(&mut bg_worker), if bg_worker.is_some() => {
                bg_worker = None;
                if let Some(stream) = active.as_mut() {
                    match bg_res {
                        Ok(done) => {
                            stream.last_preview_samples = done.snapshot_samples;
                            stream.last_preview_at = Instant::now();
                            let committed = done.outcome.newly_committed.is_some();
                            if let Some(raw_partial) = done.outcome.preview_text {
                                let clean_partial = format_partial(&raw_partial, &state.dictionary);
                                if !clean_partial.is_empty() && (committed || clean_partial != stream.last_emitted_partial) {
                                    stream.last_emitted_partial = clean_partial.clone();
                                    let payload = json!({
                                        "type": "partial",
                                        "text": clean_partial,
                                        "committed": committed,
                                        "detected_lang": done.outcome.detected_lang.unwrap_or_else(|| "auto".into()),
                                        "asr_ms": done.outcome.asr_ms,
                                    });
                                    if ws_tx.send(Message::Text(payload.to_string().into())).await.is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            warn!(error = %err, "Background incremental ASR tick failed");
                        }
                    }
                }
            }

            _ = tick_interval.tick() => {
                if bg_worker.is_none()
                    && let Some(stream) = active.as_mut()
                {
                    let snapshot_opt: Option<(Vec<f32>, bool)> = {
                        let buf = stream.pcm_buf.lock();
                        let len = buf.len();
                        if len == 0 {
                            None
                        } else {
                            let pause_ready = {
                                let sess = stream.asr_session.lock();
                                sess.has_rms_pause_ready(&buf)
                            };
                            if pause_ready {
                                Some((buf.clone(), false))
                            } else if stream.last_preview_at.elapsed() >= Duration::from_millis(PREVIEW_INTERVAL_MS)
                                && len.saturating_sub(stream.last_preview_samples) >= MIN_NEW_SAMPLES_FOR_PREVIEW
                            {
                                Some((buf.clone(), true))
                            } else {
                                None
                            }
                        }
                    };

                    if let Some((pcm_snap, run_preview)) = snapshot_opt {
                        let engine = state.engine.clone();
                        let sess_arc = stream.asr_session.clone();
                        let abort_arc = stream.preview_abort.clone();
                        let snap_len = pcm_snap.len();
                        bg_worker = Some(tokio::task::spawn_blocking(move || {
                            let mut sess = sess_arc.lock();
                            let outcome = sess.process_live_buffer(
                                &engine,
                                &pcm_snap,
                                run_preview,
                                Some(abort_arc.as_ref()),
                            )?;
                            Ok(BgTickOutput {
                                outcome,
                                snapshot_samples: snap_len,
                            })
                        }));
                    }
                }
            }

            maybe_msg = ws_rx.next() => {
                let Some(Ok(msg)) = maybe_msg else {
                    break;
                };

                match msg {
                    Message::Text(txt) => {
                        let parsed: Result<ClientControlFrame, _> = serde_json::from_str(&txt);
                        match parsed {
                            Ok(ClientControlFrame::Start {
                                format,
                                sample_rate,
                                channels,
                                layout_lang,
                                language,
                                context_before,
                                mode,
                                whisper_mode,
                                preconditioned,
                            }) => {
                                // Preempt any prior in-flight preview cleanly.
                                if let Some(prev) = active.as_ref() {
                                    prev.preview_abort.store(true, Ordering::Relaxed);
                                }
                                if let Some(handle) = bg_worker.take() {
                                    let _ = handle.await;
                                }

                                let ctx_before = context_before.unwrap_or_default();
                                // Explicit `language` overrides; otherwise `layout_lang` if non-auto is used as
                                // soft prompt hint while keeping single-pass auto-LID so Danish keyboard users
                                // can dictate pure English seamlessly too!
                                let forced_lang = language
                                    .as_deref()
                                    .map(str::trim)
                                    .filter(|l| !l.is_empty() && *l != "auto")
                                    .map(str::to_string);
                                let prompt_lang = forced_lang.as_deref().or(layout_lang.as_deref());
                                let initial_prompt = build_whisper_initial_prompt(
                                    Some(ctx_before.as_str()),
                                    &state.dictionary,
                                    prompt_lang,
                                );

                                let session = IncrementalAsrSession::new(IncrementalConfig {
                                    min_clause_secs: 6.5,
                                    pause_commit_ms: 1_050,
                                    max_uncommitted_secs: 18.0,
                                    min_tail_voiced_ms: 150,
                                    beam_size: state.beam_size,
                                    use_timestamps: true,
                                    language: forced_lang,
                                    initial_prompt,
                                    whisper_mode,
                                    preconditioned,
                                    ..IncrementalConfig::default()
                                });

                                let sid = Uuid::new_v4().simple().to_string();
                                active = Some(ActiveStream {
                                    session_id: sid.clone(),
                                    format: format.to_ascii_lowercase(),
                                    sample_rate: sample_rate.max(8_000),
                                    channels: channels.max(1),
                                    context_before: ctx_before,
                                    mode,
                                    pcm_buf: Arc::new(Mutex::new(Vec::with_capacity(SAMPLE_RATE * 12))),
                                    asr_session: Arc::new(Mutex::new(session)),
                                    preview_abort: Arc::new(AtomicBool::new(false)),
                                    last_preview_at: Instant::now(),
                                    last_preview_samples: 0,
                                    last_emitted_partial: String::new(),
                                });

                                let ack = json!({
                                    "type": "ready",
                                    "session_id": sid,
                                    "model": state.engine.active_model_id(),
                                });
                                if ws_tx.send(Message::Text(ack.to_string().into())).await.is_err() {
                                    break;
                                }
                            }

                            Ok(ClientControlFrame::Stop) => {
                                let t_stop = Instant::now();
                                // Immediately preempt any running live preview (<20ms) while letting
                                // genuine clause commits finish so Stop never stalls behind an obsolete preview!
                                if let Some(stream) = active.as_ref() {
                                    stream.preview_abort.store(true, Ordering::Relaxed);
                                }
                                if let Some(handle) = bg_worker.take() {
                                    let _ = handle.await;
                                }

                                let Some(stream) = active.take() else {
                                    let err_msg = json!({"type": "error", "message": "no active session"});
                                    let _ = ws_tx.send(Message::Text(err_msg.to_string().into())).await;
                                    continue;
                                };

                                let pcm = stream.pcm_buf.lock().clone();
                                let audio_secs = pcm.len() as f64 / SAMPLE_RATE as f64;
                                let engine = state.engine.clone();
                                let sess_arc = stream.asr_session.clone();

                                let finish_res = tokio::task::spawn_blocking(move || {
                                    let mut sess = sess_arc.lock();
                                    let (res, tail_secs) = sess.finish(&engine, &pcm)?;
                                    let commits = sess.commits_count();
                                    Ok::<_, anyhow::Error>((res, tail_secs, commits))
                                })
                                .await;

                                match finish_res {
                                    Ok(Ok((asr_res, tail_secs, commits))) => {
                                        let raw = asr_res.text.clone();
                                        let formatted = post_process_text(
                                            &raw,
                                            &stream.context_before,
                                            &stream.mode,
                                            &state.dictionary,
                                            state.llm_hook.as_ref(),
                                        )
                                        .await;

                                        let total_ms = t_stop.elapsed().as_millis() as u64;
                                        info!(
                                            session_id = %stream.session_id,
                                            audio_secs = format!("{audio_secs:.2}"),
                                            tail_secs = format!("{tail_secs:.2}"),
                                            audio_ctx = asr_res.audio_ctx,
                                            commits,
                                            detected_lang = %asr_res.detected_lang,
                                            asr_ms = asr_res.asr_ms,
                                            total_ms,
                                            "WS stream finalized"
                                        );

                                        let payload = FinalPayload {
                                            kind: "final",
                                            text: formatted,
                                            raw,
                                            detected_lang: asr_res.detected_lang,
                                            asr_ms: asr_res.asr_ms,
                                            total_ms,
                                            audio_secs: (audio_secs * 100.0).round() / 100.0,
                                            tail_secs: (tail_secs * 100.0).round() / 100.0,
                                            audio_ctx: asr_res.audio_ctx,
                                            commits,
                                            model: asr_res.model_id,
                                        };
                                        if let Ok(json_str) = serde_json::to_string(&payload)
                                            && ws_tx.send(Message::Text(json_str.into())).await.is_err()
                                        {
                                            break;
                                        }
                                    }
                                    Ok(Err(err)) => {
                                        error!(error = %err, "Whisper finish failed");
                                        let _ = ws_tx
                                            .send(Message::Text(
                                                json!({"type": "error", "message": err.to_string()})
                                                    .to_string()
                                                    .into(),
                                            ))
                                            .await;
                                    }
                                    Err(err) => {
                                        error!(error = %err, "Whisper finish task panicked");
                                        let _ = ws_tx
                                            .send(Message::Text(
                                                json!({"type": "error", "message": format!("internal worker error: {err}")})
                                                    .to_string()
                                                    .into(),
                                            ))
                                            .await;
                                    }
                                }
                            }

                            Ok(ClientControlFrame::Cancel) => {
                                if let Some(stream) = active.as_ref() {
                                    stream.preview_abort.store(true, Ordering::Relaxed);
                                }
                                if let Some(handle) = bg_worker.take() {
                                    handle.abort();
                                }
                                active = None;
                                if ws_tx
                                    .send(Message::Text(json!({"type": "cancelled"}).to_string().into()))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }

                            Err(err) => {
                                warn!(error = %err, "Invalid WS control frame JSON");
                                let _ = ws_tx
                                    .send(Message::Text(
                                        json!({"type": "error", "message": format!("invalid control frame: {err}")})
                                            .to_string()
                                            .into(),
                                    ))
                                    .await;
                            }
                        }
                    }

                    Message::Binary(bytes) => {
                        if let Some(stream) = active.as_mut() {
                            let samples = if stream.format == "pcm_f32le" {
                                decode_pcm_f32le(&bytes, stream.sample_rate, stream.channels)
                            } else {
                                decode_pcm_s16le(&bytes, stream.sample_rate, stream.channels)
                            };
                            if !samples.is_empty() {
                                let mut buf = stream.pcm_buf.lock();
                                buf.extend_from_slice(&samples);
                                // Immediate pause-commit trigger on arriving PCM chunk if >=1,050ms silence
                                // detected after >=6.5s speech (zero wait for periodic timer!).
                                if bg_worker.is_none() {
                                    let pause_ready = {
                                        let sess = stream.asr_session.lock();
                                        sess.has_rms_pause_ready(&buf)
                                    };
                                    if pause_ready {
                                        let pcm_snap = buf.clone();
                                        let snap_len = pcm_snap.len();
                                        let engine = state.engine.clone();
                                        let sess_arc = stream.asr_session.clone();
                                        let abort_arc = stream.preview_abort.clone();
                                        bg_worker = Some(tokio::task::spawn_blocking(move || {
                                            let mut sess = sess_arc.lock();
                                            let outcome = sess.process_live_buffer(
                                                &engine,
                                                &pcm_snap,
                                                false,
                                                Some(abort_arc.as_ref()),
                                            )?;
                                            Ok(BgTickOutput {
                                                outcome,
                                                snapshot_samples: snap_len,
                                            })
                                        }));
                                    }
                                }
                            }
                        }
                    }

                    Message::Close(_) => break,
                    Message::Ping(_) | Message::Pong(_) => {}
                }
            }
        }
    }

    if let Some(handle) = bg_worker.take() {
        handle.abort();
    }
}

async fn handle_audio_transcriptions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    if !check_bearer_auth(&headers, None, &state.token) {
        return no_store_json(StatusCode::UNAUTHORIZED, json!({"error": "unauthorized"}));
    }

    let t_start = Instant::now();
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut fields: HashMap<String, String> = HashMap::new();

    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => {
                let name = field.name().unwrap_or("").to_string();
                if name == "file" {
                    match field.bytes().await {
                        Ok(b) => file_bytes = Some(b.to_vec()),
                        Err(err) => {
                            return no_store_json(
                                StatusCode::BAD_REQUEST,
                                json!({"error": format!("failed to read audio file field: {err}")}),
                            );
                        }
                    }
                } else if !name.is_empty()
                    && let Ok(val) = field.text().await
                {
                    fields.insert(name, val);
                }
            }
            Ok(None) => break,
            Err(err) => {
                return no_store_json(
                    StatusCode::BAD_REQUEST,
                    json!({"error": format!("multipart parse error: {err}")}),
                );
            }
        }
    }

    let Some(bytes) = file_bytes else {
        return no_store_json(
            StatusCode::BAD_REQUEST,
            json!({"error": "missing multipart `file` field"}),
        );
    };

    let format = fields
        .get("format")
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let sample_rate: u32 = fields
        .get("sample_rate")
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(16_000);
    let channels: u16 = fields
        .get("channels")
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(1);

    let pcm_16k = if format == "pcm_s16le" {
        decode_pcm_s16le(&bytes, sample_rate, channels)
    } else if format == "pcm_f32le" {
        decode_pcm_f32le(&bytes, sample_rate, channels)
    } else {
        match decode_wav_bytes_to_16k_mono(&bytes) {
            Ok(pcm) => pcm,
            Err(err) => {
                return no_store_json(
                    StatusCode::BAD_REQUEST,
                    json!({"error": format!("failed to decode WAV audio: {err}")}),
                );
            }
        }
    };

    let audio_secs = pcm_16k.len() as f64 / SAMPLE_RATE as f64;
    let language = fields
        .get("language")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && s != "auto");
    let context_before = fields
        .get("context_before")
        .cloned()
        .unwrap_or_default();
    let mode = fields
        .get("mode")
        .cloned()
        .unwrap_or_else(|| "ios".to_string());
    let raw_only = fields
        .get("raw_only")
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let whisper_mode = fields.get("whisper_mode").is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "boost"
        )
    });
    let preconditioned = fields
        .get("preconditioned")
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));

    let pcm_16k = if preconditioned {
        pcm_16k
    } else {
        precondition_audio(
            &pcm_16k,
            if whisper_mode {
                WhisperDspMode::Boost
            } else {
                WhisperDspMode::Auto
            },
        )
    };

    let initial_prompt = fields
        .get("prompt")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            build_whisper_initial_prompt(
                Some(context_before.as_str()),
                &state.dictionary,
                language.as_deref(),
            )
        });

    let req = if whisper_mode {
        TranscriptionRequest {
            pcm_16k,
            language,
            known_language: None,
            initial_prompt,
            use_timestamps: true,
            beam_size: state.beam_size,
            use_vad: true,
            whisper_mode: true,
            no_speech_thold: WHISPER_NO_SPEECH_THOLD,
            logprob_thold: WHISPER_LOGPROB_THOLD,
            entropy_thold: 0.0,
            temperature_inc: 0.0,
            vad_threshold: WHISPER_VAD_THRESHOLD,
            vad_min_speech_ms: WHISPER_VAD_MIN_SPEECH_MS,
            vad_min_silence_ms: WHISPER_VAD_MIN_SILENCE_MS,
            vad_speech_pad_ms: WHISPER_VAD_SPEECH_PAD_MS,
        }
    } else {
        TranscriptionRequest {
            pcm_16k,
            language,
            known_language: None,
            initial_prompt,
            use_timestamps: true,
            beam_size: state.beam_size,
            use_vad: audio_secs > 15.0,
            ..TranscriptionRequest::default()
        }
    };

    let engine = state.engine.clone();
    let res = match tokio::task::spawn_blocking(move || engine.transcribe_request(&req)).await {
        Ok(Ok(r)) => r,
        Ok(Err(err)) => {
            return no_store_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": err.to_string()}),
            );
        }
        Err(err) => {
            return no_store_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": format!("transcription worker failed: {err}")}),
            );
        }
    };

    let raw = res.text.clone();
    let text = if raw_only {
        raw.clone()
    } else {
        post_process_text(
            &raw,
            &context_before,
            &mode,
            &state.dictionary,
            state.llm_hook.as_ref(),
        )
        .await
    };

    let total_ms = t_start.elapsed().as_millis() as u64;

    no_store_json(
        StatusCode::OK,
        json!({
            "text": text,
            "raw": raw,
            "detected_lang": res.detected_lang,
            "asr_ms": res.asr_ms,
            "total_ms": total_ms,
            "audio_secs": (audio_secs * 100.0).round() / 100.0,
            "audio_ctx": res.audio_ctx,
            "model": res.model_id
        }),
    )
}

fn format_partial(raw: &str, dict: &Dictionary) -> String {
    let dict_text = dict.apply_readonly(raw);
    deterministic_clean(&dict_text).text
}

async fn post_process_text(
    raw: &str,
    context_before: &str,
    mode: &str,
    dict: &Dictionary,
    llm_hook: Option<&LlmHook>,
) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    // 1. 127-entry 0%-FP Danglish word-boundary dictionary
    let after_dict = dict.apply_readonly(trimmed);

    // 2. Sub-ms deterministic bilingual cleanup (fillers, stutters, DA+EN spoken punctuation, smart caps)
    let cleaned = deterministic_clean(&after_dict).text;

    // 3. Optional LLM hook (off by default on CPU)
    let after_llm = if let Some(hook) = llm_hook {
        hook.polish(&cleaned, mode, context_before)
            .await
            .unwrap_or(cleaned)
    } else {
        cleaned
    };

    // 4. Cursor-aware spacing and mid-sentence continuation
    format_for_cursor_insertion(&after_llm, context_before)
}
