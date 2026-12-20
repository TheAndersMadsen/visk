//! Optional OpenAI-compatible LLM post-processing hook (`VISK_LLM_URL`).
//! Disabled by default on CPU so tap-to-insert latency stays minimal,
//! ready to point at a local `llama-server` or `md-dgx` endpoint anytime.

use std::time::Duration;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct LlmHookConfig {
    pub url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone)]
pub struct LlmHook {
    config: LlmHookConfig,
    client: reqwest::Client,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    max_tokens: u32,
    messages: [ChatMessage<'a>; 2],
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: String,
}

impl LlmHook {
    pub fn from_env() -> Option<Self> {
        let url = std::env::var("VISK_LLM_URL").ok()?;
        let trimmed = url.trim();
        if trimmed.is_empty() {
            return None;
        }
        let model = std::env::var("VISK_LLM_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "local".to_string());
        let api_key = std::env::var("VISK_LLM_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let timeout_ms = std::env::var("VISK_LLM_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(2500);

        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(timeout_ms))
            .build()
            .ok()?;

        Some(Self {
            config: LlmHookConfig {
                url: trimmed.to_string(),
                model,
                api_key,
                timeout_ms,
            },
            client,
        })
    }

    pub fn url(&self) -> &str {
        &self.config.url
    }

    /// Attempts optional bilingual LLM cleanup; returns `None` on timeout/error so caller
    /// falls back transparently to deterministic fast-path output.
    pub async fn polish(&self, text: &str, mode: &str, context_before: &str) -> Option<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }

        let system = "\
You are Visk, an ultra-accurate bilingual Danish/English (Danglish) dictation post-processor.
Rules:
1. NEVER translate Danish to English or English to Danish. Preserve Danglish code-switching, camelCase/snake_case identifiers, and technical terms verbatim.
2. Stitch false mid-sentence pause breaks where speech recognition inserted a premature period during a brief thinking pause (e.g., \"That model that we use to. To have this. Contextual thing over it.\" -> \"That model that we use to have this contextual thing over it.\"; \"Vi skal lige sende den til. Til teamet.\" -> \"Vi skal lige sende den til teamet.\").
3. Strip verbal fillers/hesitations (\"øh\", \"øhm\", \"um\", \"uh\") and repeated word stutters without changing meaning or tone.
4. Resolve spoken self-corrections naturally so only the speaker's final intended wording remains.
5. Convert spoken Danish/English punctuation commands into real punctuation and keep legitimate sentence boundaries clean.
6. Return ONLY the cleaned text — no commentary, no quotes, no markdown fences.";

        let user = if context_before.trim().is_empty() {
            format!("Mode: {mode}\nTranscript:\n{trimmed}")
        } else {
            format!(
                "Mode: {mode}\nText before cursor: {:?}\nTranscript:\n{trimmed}",
                context_before.trim()
            )
        };

        let body = ChatRequest {
            model: &self.config.model,
            temperature: 0.0,
            max_tokens: ((trimmed.split_whitespace().count() as u32) * 3 + 64).min(1024),
            messages: [
                ChatMessage {
                    role: "system",
                    content: system,
                },
                ChatMessage {
                    role: "user",
                    content: &user,
                },
            ],
        };

        let mut req = self.client.post(&self.config.url).json(&body);
        if let Some(key) = &self.config.api_key {
            req = req.bearer_auth(key);
        }

        let resp = match req.send().await {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                tracing::warn!(status = %r.status(), "Optional VISK_LLM_URL returned non-200; using fast-path");
                return None;
            }
            Err(err) => {
                tracing::warn!(error = %err, timeout_ms = self.config.timeout_ms, "Optional VISK_LLM_URL failed; using fast-path");
                return None;
            }
        };

        let parsed: ChatResponse = resp.json().await.ok()?;
        let content = parsed.choices.into_iter().next()?.message.content;
        let out = strip_think_tags(&content).trim().to_string();
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }
}

fn strip_think_tags(raw: &str) -> &str {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix("<think>")
        && let Some(end) = rest.find("</think>")
    {
        return rest[end + "</think>".len()..].trim();
    }
    s
}
