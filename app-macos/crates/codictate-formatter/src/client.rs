use crate::fast_path::{deterministic_clean, should_bypass_llm};
use crate::guardrails::{basic_asr_fallback, detect_accidental_translation};
use crate::prompts::{
    COMPLETION_STOP_SEQUENCES, build_command_user_prompt, build_completion_command_prompt,
    build_completion_format_prompt, build_completion_prefix, build_format_user_prompt_with_text,
    build_response_format, build_system_prompt, build_system_prompt_with_whisper,
    compute_tight_n_predict, parse_formatted_response, parse_prefilled_text_completion,
};
use crate::types::{
    CommandRequest, FormatContext, FormatMode, FormatRequest, FormatResult, FormatterError,
    ServerStatus,
};
use reqwest::blocking::Client;
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tracing::{debug, warn};

const PREWARM_TIMEOUT_MS: u64 = 1500;
const MIN_FALLBACK_BUDGET_MS: u64 = 150;

/// Configuration for [`FormatterClient`].
#[derive(Debug, Clone)]
pub struct FormatterClientConfig {
    /// Default strict per-request timeout in milliseconds (default `3500ms`).
    pub default_timeout_ms: u64,
    /// Sampling temperature for deterministic formatting (default `0.1`).
    pub temperature: f32,
    /// Ceiling on maximum tokens generated per formatting request (default `512`).
    pub max_tokens: u32,
    /// Enable `llama-server` KV prefix prompt caching (`cache_prompt: true`).
    pub cache_prompt: bool,
    /// Use ultra-fast raw `/completion` with `{"text": "` assistant prefill + tight `n_predict`
    /// for single-field modes (`Slack`, `IMessage`, `Code`, `Document`, `Command`), automatically
    /// falling back to `/v1/chat/completions` when unsupported or on parse recovery (default `true`).
    pub use_raw_completion_prefill: bool,
    /// When `true`, [`FormatterClient::format`] also applies the sub-1ms deterministic pre-pass
    /// and smart LLM bypass router (identical to [`FormatterClient::format_smart`]).
    pub enable_smart_fast_path: bool,
    /// Master toggle; when `false`, immediately returns clean ASR fallback without calling LLM.
    pub enabled: bool,
    /// Logical model name sent in the OpenAI-compatible payload.
    pub model_name: String,
}

impl Default for FormatterClientConfig {
    fn default() -> Self {
        Self {
            default_timeout_ms: 3500,
            temperature: 0.1,
            max_tokens: 512,
            cache_prompt: true,
            use_raw_completion_prefill: true,
            enable_smart_fast_path: false,
            enabled: true,
            model_name: "local-formatter".to_string(),
        }
    }
}

/// Ultra-fast local HTTP client for the warm Metal `llama-server` formatter.
///
/// Guarantees zero-drop dictation: every error, timeout, warm-up state, invalid JSON
/// response, or anti-translation rejection degrades gracefully to clean fallback text.
#[derive(Debug, Clone)]
pub struct FormatterClient {
    config: FormatterClientConfig,
    http: Client,
    prewarm_in_flight: Arc<AtomicBool>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawCompletionResponse {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    choices: Vec<RawCompletionChoice>,
}

#[derive(Debug, Deserialize)]
struct RawCompletionChoice {
    #[serde(default)]
    text: Option<String>,
}

struct AtomicFlagReset(Arc<AtomicBool>);
impl Drop for AtomicFlagReset {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

enum CompletionAttempt {
    Success(String),
    FallbackToChat(String),
    HardError(String),
}

impl FormatterClient {
    /// Creates a new `FormatterClient` with a pooled, proxy-free localhost HTTP client.
    pub fn new(config: FormatterClientConfig) -> Result<Self, FormatterError> {
        let http = Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .pool_max_idle_per_host(2)
            .connect_timeout(Duration::from_millis(500))
            .build()
            .map_err(|e| FormatterError::HttpClientInit(e.to_string()))?;

        Ok(Self {
            config,
            http,
            prewarm_in_flight: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Returns a reference to the active client configuration.
    pub fn config(&self) -> &FormatterClientConfig {
        &self.config
    }

    /// Enables or disables LLM formatting at runtime.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.config.enabled = enabled;
    }

    /// Fires a non-blocking Key-Down KV cache pre-warm request (`n_predict: 0`, `cache_prompt: true`)
    /// containing the exact active mode system prompt + `FormatContext` while the user speaks.
    ///
    /// Shaves ~61 ms off key-up prompt evaluation on context/app switches with 0 ms key-down blocking.
    pub fn prewarm_context(&self, status: &ServerStatus, mode: FormatMode, ctx: &FormatContext) {
        if !self.config.enabled || !self.config.cache_prompt {
            return;
        }
        let Some(base_url) = status.base_url() else {
            return;
        };
        if self
            .prewarm_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            debug!("Skipping overlapping KV prewarm while previous prewarm is in-flight");
            return;
        }

        let prompt = build_completion_prefix(mode, ctx);
        let http = self.http.clone();
        let flag = Arc::clone(&self.prewarm_in_flight);

        let spawned = thread::Builder::new()
            .name("codictate-kv-prewarm".to_string())
            .spawn(move || {
                let _reset = AtomicFlagReset(flag);
                match send_prewarm_request(&http, &base_url, &prompt) {
                    Ok(ms) => debug!(%mode, latency_ms = ms, "Key-down KV context pre-warmed"),
                    Err(err) => debug!(%mode, error = %err, "Key-down KV pre-warm skipped"),
                }
            });

        if spawned.is_err() {
            self.prewarm_in_flight.store(false, Ordering::Release);
        }
    }

    /// Synchronous variant of [`Self::prewarm_context`] returning pre-warm latency in milliseconds.
    pub fn prewarm_context_blocking(
        &self,
        status: &ServerStatus,
        mode: FormatMode,
        ctx: &FormatContext,
    ) -> Result<u64, String> {
        if !self.config.enabled {
            return Err("formatter_disabled".to_string());
        }
        let base_url = status
            .base_url()
            .ok_or_else(|| "server_not_ready".to_string())?;
        self.prewarm_context_with_base_url(&base_url, mode, ctx)
    }

    /// Synchronous Key-Down KV pre-warm against an explicit localhost base URL.
    pub fn prewarm_context_with_base_url(
        &self,
        base_url: &str,
        mode: FormatMode,
        ctx: &FormatContext,
    ) -> Result<u64, String> {
        let prompt = build_completion_prefix(mode, ctx);
        send_prewarm_request(&self.http, base_url, &prompt)
    }

    /// Formats a dictation transcript using the supervised [`ServerStatus`].
    pub fn format(&self, status: &ServerStatus, req: &FormatRequest) -> FormatResult {
        if self.config.enable_smart_fast_path {
            return self.format_smart(status, req);
        }
        let start = Instant::now();
        let fallback_text = basic_asr_fallback(&req.raw_text);

        if fallback_text.is_empty() {
            return FormatResult::fallback(String::new(), 0, "empty_input");
        }
        if !self.config.enabled {
            return FormatResult::fallback(fallback_text, elapsed_ms(start), "formatter_disabled");
        }

        match self.resolve_status_url(status, &fallback_text, start) {
            Ok(base_url) => self.format_with_base_url(Some(&base_url), req),
            Err(fallback) => fallback,
        }
    }

    /// Runs the 10× smart pipeline:
    /// 1. Sub-1ms deterministic pre-pass (`deterministic_clean`) for fillers, stutters & spoken punctuation.
    /// 2. Smart Router (`should_bypass_llm`) — bypasses LLM immediately (~0.2 ms!) on clean short or
    ///    code utterances with no self-corrections.
    /// 3. Otherwise runs the warm speculative KV-cached LLM on the pre-aligned transcript (maximizing
    ///    `ngram-simple` draft acceptance to 75–89%) with anti-translation guardrails & zero-drop fallback.
    pub fn format_smart(&self, status: &ServerStatus, req: &FormatRequest) -> FormatResult {
        let start = Instant::now();
        let cleaned = deterministic_clean(&req.raw_text);

        if cleaned.text.is_empty() {
            return FormatResult::fallback(String::new(), 0, "empty_input");
        }
        if !self.config.enabled {
            return FormatResult::fallback(cleaned.text, elapsed_ms(start), "formatter_disabled");
        }
        if !req.whispered && should_bypass_llm(req.mode, &req.raw_text, &cleaned) {
            let latency = elapsed_ms(start);
            debug!(
                mode = %req.mode,
                words = cleaned.word_count,
                latency_ms = latency,
                "Smart router bypassed LLM via sub-1ms deterministic fast path"
            );
            return FormatResult::fallback(cleaned.text, latency, "fast_path_bypass");
        }

        match self.resolve_status_url(status, &cleaned.text, start) {
            Ok(base_url) => {
                self.format_inner(Some(&base_url), req, &cleaned.text, &cleaned.text, start)
            }
            Err(fallback) => fallback,
        }
    }

    /// Smart-routed formatting against an explicit localhost base URL (useful for tests/benchmarks).
    pub fn format_smart_with_base_url(
        &self,
        base_url: Option<&str>,
        req: &FormatRequest,
    ) -> FormatResult {
        let start = Instant::now();
        let cleaned = deterministic_clean(&req.raw_text);

        if cleaned.text.is_empty() {
            return FormatResult::fallback(String::new(), 0, "empty_input");
        }
        if !self.config.enabled {
            return FormatResult::fallback(cleaned.text, elapsed_ms(start), "formatter_disabled");
        }
        if !req.whispered && should_bypass_llm(req.mode, &req.raw_text, &cleaned) {
            return FormatResult::fallback(cleaned.text, elapsed_ms(start), "fast_path_bypass");
        }

        self.format_inner(base_url, req, &cleaned.text, &cleaned.text, start)
    }

    /// Formats a dictation transcript against an explicit localhost base URL (e.g. for tests
    /// or direct endpoint invocation).
    pub fn format_with_base_url(
        &self,
        base_url: Option<&str>,
        req: &FormatRequest,
    ) -> FormatResult {
        let start = Instant::now();
        let fallback_text = basic_asr_fallback(&req.raw_text);

        if fallback_text.is_empty() {
            return FormatResult::fallback(String::new(), 0, "empty_input");
        }
        if !self.config.enabled {
            return FormatResult::fallback(fallback_text, elapsed_ms(start), "formatter_disabled");
        }

        self.format_inner(base_url, req, &req.raw_text, &fallback_text, start)
    }

    fn format_inner(
        &self,
        base_url: Option<&str>,
        req: &FormatRequest,
        transcript: &str,
        fallback_text: &str,
        start: Instant,
    ) -> FormatResult {
        let Some(base) = base_url else {
            return FormatResult::fallback(
                fallback_text.to_string(),
                elapsed_ms(start),
                "server_unavailable",
            );
        };

        let timeout_ms = req.timeout_ms.unwrap_or(self.config.default_timeout_ms);
        let n_predict = compute_tight_n_predict(transcript).min(self.config.max_tokens);

        let llm_outcome = self.execute_dictation_request(base, req, transcript, timeout_ms, n_predict);

        match llm_outcome {
            Ok(formatted) => {
                // Anti-translation sanity check (skipped automatically for FormatMode::Command).
                if let Some(reason) =
                    detect_accidental_translation(&req.raw_text, &formatted, req.mode)
                {
                    warn!(
                        mode = %req.mode,
                        reason = %reason,
                        "Anti-translation guardrail rejected LLM output; falling back to clean ASR"
                    );
                    return FormatResult::fallback(
                        fallback_text.to_string(),
                        elapsed_ms(start),
                        format!("anti_translation_guard: {reason}"),
                    );
                }

                let latency = elapsed_ms(start);
                debug!(mode = %req.mode, latency_ms = latency, "LLM formatting succeeded");
                FormatResult::llm(formatted, latency)
            }
            Err(reason) => {
                let latency = elapsed_ms(start);
                warn!(
                    mode = %req.mode,
                    latency_ms = latency,
                    reason = %reason,
                    "LLM formatting fell back to raw ASR"
                );
                FormatResult::fallback(fallback_text.to_string(), latency, reason)
            }
        }
    }

    /// Executes an in-place voice editing `Command Mode` request (`Option+Fn` on highlighted text).
    ///
    /// On any error or timeout, returns `req.selected_text` unchanged so highlighted user text
    /// is never lost or corrupted.
    pub fn command(&self, status: &ServerStatus, req: &CommandRequest) -> FormatResult {
        let start = Instant::now();
        if req.selected_text.trim().is_empty() {
            return FormatResult::fallback(req.selected_text.clone(), 0, "empty_selected_text");
        }
        if req.instruction.trim().is_empty() {
            return FormatResult::fallback(req.selected_text.clone(), 0, "empty_instruction");
        }
        if !self.config.enabled {
            return FormatResult::fallback(
                req.selected_text.clone(),
                elapsed_ms(start),
                "formatter_disabled",
            );
        }

        match self.resolve_status_url(status, &req.selected_text, start) {
            Ok(base_url) => self.command_with_base_url(Some(&base_url), req),
            Err(fallback) => fallback,
        }
    }

    /// Executes a `Command Mode` request against an explicit localhost base URL.
    pub fn command_with_base_url(
        &self,
        base_url: Option<&str>,
        req: &CommandRequest,
    ) -> FormatResult {
        let start = Instant::now();
        if req.selected_text.trim().is_empty() {
            return FormatResult::fallback(req.selected_text.clone(), 0, "empty_selected_text");
        }
        if req.instruction.trim().is_empty() {
            return FormatResult::fallback(req.selected_text.clone(), 0, "empty_instruction");
        }
        if !self.config.enabled {
            return FormatResult::fallback(
                req.selected_text.clone(),
                elapsed_ms(start),
                "formatter_disabled",
            );
        }
        let Some(base) = base_url else {
            return FormatResult::fallback(
                req.selected_text.clone(),
                elapsed_ms(start),
                "server_unavailable",
            );
        };

        let timeout_ms = req.timeout_ms.unwrap_or(self.config.default_timeout_ms);
        let combined_words = format!("{} {}", req.selected_text, req.instruction);
        let n_predict = compute_tight_n_predict(&combined_words)
            .max(96)
            .min(self.config.max_tokens);

        let outcome = if self.config.use_raw_completion_prefill {
            let prompt = build_completion_command_prompt(req);
            let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
            match self.execute_raw_completion(base, &prompt, timeout_ms, n_predict) {
                CompletionAttempt::Success(text) => Ok(text),
                CompletionAttempt::HardError(err) => Err(err),
                CompletionAttempt::FallbackToChat(reason) => {
                    let rem = remaining_ms(deadline);
                    if rem >= MIN_FALLBACK_BUDGET_MS {
                        debug!(reason = %reason, remaining_ms = rem, "Falling back from /completion to /v1/chat/completions");
                        let sys = build_system_prompt(FormatMode::Command);
                        let user = build_command_user_prompt(req);
                        self.execute_chat_completion(
                            base,
                            FormatMode::Command,
                            &sys,
                            &user,
                            rem,
                            n_predict,
                        )
                    } else {
                        Err(reason)
                    }
                }
            }
        } else {
            let sys = build_system_prompt(FormatMode::Command);
            let user = build_command_user_prompt(req);
            self.execute_chat_completion(
                base,
                FormatMode::Command,
                &sys,
                &user,
                timeout_ms,
                n_predict,
            )
        };

        match outcome {
            Ok(edited) => {
                let latency = elapsed_ms(start);
                debug!(latency_ms = latency, "Command Mode LLM edit succeeded");
                FormatResult::llm(edited, latency)
            }
            Err(reason) => {
                let latency = elapsed_ms(start);
                warn!(
                    latency_ms = latency,
                    reason = %reason,
                    "Command Mode fell back to original selected text"
                );
                FormatResult::fallback(req.selected_text.clone(), latency, reason)
            }
        }
    }

    /// Builds the OpenAI-compatible JSON payload for `POST /v1/chat/completions`.
    pub fn build_request_payload(
        &self,
        mode: FormatMode,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Value {
        self.build_chat_request_payload(mode, system_prompt, user_prompt, self.config.max_tokens)
    }

    fn build_chat_request_payload(
        &self,
        mode: FormatMode,
        system_prompt: &str,
        user_prompt: &str,
        max_tokens: u32,
    ) -> Value {
        json!({
            "model": self.config.model_name,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt }
            ],
            "temperature": self.config.temperature,
            "max_tokens": max_tokens,
            "cache_prompt": self.config.cache_prompt,
            "response_format": build_response_format(mode),
        })
    }

    /// Builds the raw `/completion` JSON payload with `cache_prompt: true`, tight `n_predict`,
    /// and `stop: ["\"}", "<|im_end|>"]`.
    pub fn build_raw_completion_payload(&self, prompt: &str, n_predict: u32) -> Value {
        json!({
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": self.config.temperature,
            "cache_prompt": self.config.cache_prompt,
            "stop": COMPLETION_STOP_SEQUENCES,
        })
    }

    fn resolve_status_url(
        &self,
        status: &ServerStatus,
        fallback_text: &str,
        start: Instant,
    ) -> Result<String, FormatResult> {
        match status {
            ServerStatus::Ready { port, .. } => Ok(format!("http://127.0.0.1:{port}")),
            ServerStatus::Starting => Err(FormatResult::fallback(
                fallback_text.to_string(),
                elapsed_ms(start),
                "server_starting",
            )),
            ServerStatus::Stopped => Err(FormatResult::fallback(
                fallback_text.to_string(),
                elapsed_ms(start),
                "server_stopped",
            )),
            ServerStatus::Failed(reason) => Err(FormatResult::fallback(
                fallback_text.to_string(),
                elapsed_ms(start),
                format!("server_failed: {reason}"),
            )),
        }
    }

    fn execute_dictation_request(
        &self,
        base_url: &str,
        req: &FormatRequest,
        transcript: &str,
        timeout_ms: u64,
        n_predict: u32,
    ) -> Result<String, String> {
        let supports_raw_prefill =
            self.config.use_raw_completion_prefill && req.mode != FormatMode::Email;

        if supports_raw_prefill {
            let prompt = build_completion_format_prompt(req, transcript);
            let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
            match self.execute_raw_completion(base_url, &prompt, timeout_ms, n_predict) {
                CompletionAttempt::Success(text) => return Ok(text),
                CompletionAttempt::HardError(err) => return Err(err),
                CompletionAttempt::FallbackToChat(reason) => {
                    let rem = remaining_ms(deadline);
                    if rem < MIN_FALLBACK_BUDGET_MS {
                        return Err(reason);
                    }
                    debug!(
                        mode = %req.mode,
                        reason = %reason,
                        remaining_ms = rem,
                        "Falling back from /completion prefill to /v1/chat/completions"
                    );
                    let system_prompt = build_system_prompt_with_whisper(req.mode, req.whispered);
                    let user_prompt = build_format_user_prompt_with_text(req, transcript);
                    return self.execute_chat_completion(
                        base_url,
                        req.mode,
                        &system_prompt,
                        &user_prompt,
                        rem,
                        n_predict,
                    );
                }
            }
        }

        let system_prompt = build_system_prompt_with_whisper(req.mode, req.whispered);
        let user_prompt = build_format_user_prompt_with_text(req, transcript);
        self.execute_chat_completion(
            base_url,
            req.mode,
            &system_prompt,
            &user_prompt,
            timeout_ms,
            if req.mode == FormatMode::Email {
                self.config.max_tokens
            } else {
                n_predict
            },
        )
    }

    fn execute_raw_completion(
        &self,
        base_url: &str,
        prompt: &str,
        timeout_ms: u64,
        n_predict: u32,
    ) -> CompletionAttempt {
        let endpoint = format!("{}/completion", base_url.trim_end_matches('/'));
        let payload = self.build_raw_completion_payload(prompt, n_predict);

        let response = match self
            .http
            .post(&endpoint)
            .timeout(Duration::from_millis(timeout_ms.max(1)))
            .json(&payload)
            .send()
        {
            Ok(resp) => resp,
            Err(e) => {
                if e.is_timeout() {
                    return CompletionAttempt::HardError(format!("timeout_after_{timeout_ms}ms"));
                }
                return CompletionAttempt::HardError(format!("http_request_error: {e}"));
            }
        };

        let status = response.status();
        if status.as_u16() == 404 || status.as_u16() == 405 || status.as_u16() == 501 {
            return CompletionAttempt::FallbackToChat(format!(
                "completion_endpoint_unavailable_{}",
                status.as_u16()
            ));
        }
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            let snippet: String = body.chars().take(200).collect();
            return CompletionAttempt::HardError(format!(
                "http_status_{}: {}",
                status.as_u16(),
                snippet
            ));
        }

        let parsed: RawCompletionResponse = match response.json() {
            Ok(v) => v,
            Err(e) => {
                return CompletionAttempt::FallbackToChat(format!(
                    "invalid_raw_completion_envelope: {e}"
                ));
            }
        };

        let raw_content = parsed.content.as_deref().or_else(|| {
            parsed
                .choices
                .first()
                .and_then(|c| c.text.as_deref())
        });

        let Some(content) = raw_content else {
            return CompletionAttempt::FallbackToChat("missing_raw_completion_content".to_string());
        };

        match parse_prefilled_text_completion(content) {
            Ok(text) => CompletionAttempt::Success(text),
            Err(err) => CompletionAttempt::FallbackToChat(err),
        }
    }

    fn execute_chat_completion(
        &self,
        base_url: &str,
        mode: FormatMode,
        system_prompt: &str,
        user_prompt: &str,
        timeout_ms: u64,
        max_tokens: u32,
    ) -> Result<String, String> {
        let endpoint = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
        let payload = self.build_chat_request_payload(mode, system_prompt, user_prompt, max_tokens);

        let response = self
            .http
            .post(&endpoint)
            .timeout(Duration::from_millis(timeout_ms.max(1)))
            .json(&payload)
            .send()
            .map_err(|e| {
                if e.is_timeout() {
                    format!("timeout_after_{timeout_ms}ms")
                } else {
                    format!("http_request_error: {e}")
                }
            })?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            let snippet: String = body.chars().take(200).collect();
            return Err(format!("http_status_{}: {}", status.as_u16(), snippet));
        }

        let completion: ChatCompletionResponse = response
            .json()
            .map_err(|e| format!("invalid_completion_envelope: {e}"))?;

        let raw_content = completion
            .choices
            .first()
            .and_then(|c| c.message.content.as_deref())
            .ok_or_else(|| "missing_choice_content".to_string())?;

        parse_formatted_response(mode, raw_content)
    }
}

fn send_prewarm_request(http: &Client, base_url: &str, prompt: &str) -> Result<u64, String> {
    let start = Instant::now();
    let endpoint = format!("{}/completion", base_url.trim_end_matches('/'));
    let payload = json!({
        "prompt": prompt,
        "n_predict": 0,
        "cache_prompt": true,
    });

    let resp = http
        .post(&endpoint)
        .timeout(Duration::from_millis(PREWARM_TIMEOUT_MS))
        .json(&payload)
        .send()
        .map_err(|e| format!("prewarm_http_error: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("prewarm_http_status_{}", resp.status().as_u16()));
    }

    Ok(elapsed_ms(start))
}

fn remaining_ms(deadline: Instant) -> u64 {
    deadline
        .saturating_duration_since(Instant::now())
        .as_millis()
        .min(u64::MAX as u128) as u64
}

fn elapsed_ms(start: Instant) -> u64 {
    start.elapsed().as_millis().min(u64::MAX as u128) as u64
}
