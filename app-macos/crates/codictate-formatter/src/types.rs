use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

/// Target formatting mode for dictation or in-place voice commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormatMode {
    Email,
    Slack,
    #[serde(rename = "imessage", alias = "i_message")]
    IMessage,
    Code,
    Document,
    Command,
}

impl FormatMode {
    /// Canonical lowercase identifier used in JSON schemas, logs, and API payloads.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Email => "email",
            Self::Slack => "slack",
            Self::IMessage => "imessage",
            Self::Code => "code",
            Self::Document => "document",
            Self::Command => "command",
        }
    }

    /// Returns true if this mode is in-place voice editing (`Command`).
    pub const fn is_command(&self) -> bool {
        matches!(self, Self::Command)
    }
}

impl fmt::Display for FormatMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for FormatMode {
    type Err = FormatterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "email" | "mail" => Ok(Self::Email),
            "slack" | "chat" | "teams" | "discord" => Ok(Self::Slack),
            "imessage" | "i_message" | "messages" | "sms" => Ok(Self::IMessage),
            "code" | "ide" | "terminal" => Ok(Self::Code),
            "document" | "doc" | "notes" | "prose" => Ok(Self::Document),
            "command" | "edit" => Ok(Self::Command),
            other => Err(FormatterError::InvalidMode(other.to_string())),
        }
    }
}

/// Optional 100% local on-screen context extracted from the active macOS application.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatContext {
    /// Frontmost application name (e.g. `"Cursor"`, `"Slack"`, `"Mail"`).
    pub app_name: Option<String>,
    /// Active window title (e.g. `"server.rs — codictate-rs"`).
    pub window_title: Option<String>,
    /// Local on-screen proper nouns, symbols, and identifiers to preserve verbatim.
    #[serde(default)]
    pub screen_terms: Vec<String>,
    /// Snippet of text immediately preceding the insertion caret.
    pub text_before_cursor: Option<String>,
    /// Optional language hint (e.g. `"da"`, `"en"`, `"da-en"`).
    pub language_hint: Option<String>,
}

/// Request to format raw ASR transcript text for a target mode & context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatRequest {
    /// Raw or pre-cleaned ASR transcript text.
    pub raw_text: String,
    /// Target formatting mode.
    pub mode: FormatMode,
    /// Optional local screen/application context.
    #[serde(default)]
    pub context: FormatContext,
    /// Optional per-request timeout override in milliseconds.
    pub timeout_ms: Option<u64>,
    /// True when the utterance was whispered (`WhisperMode::Boost` or auto-detected quiet speech),
    /// enabling contextual minimal-pair voicing & Danish stød/soft-d repair in the LLM prompt.
    #[serde(default)]
    pub whispered: bool,
}

impl FormatRequest {
    /// Creates a new formatting request for the given transcript and mode.
    pub fn new(raw_text: impl Into<String>, mode: FormatMode) -> Self {
        Self {
            raw_text: raw_text.into(),
            mode,
            context: FormatContext::default(),
            timeout_ms: None,
            whispered: false,
        }
    }

    pub fn with_whispered(mut self, whispered: bool) -> Self {
        self.whispered = whispered;
        self
    }

    pub fn with_context(mut self, context: FormatContext) -> Self {
        self.context = context;
        self
    }

    pub fn with_app(mut self, app_name: impl Into<String>) -> Self {
        self.context.app_name = Some(app_name.into());
        self
    }

    pub fn with_window_title(mut self, window_title: impl Into<String>) -> Self {
        self.context.window_title = Some(window_title.into());
        self
    }

    pub fn with_screen_terms<I, S>(mut self, terms: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.context.screen_terms = terms.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_text_before_cursor(mut self, snippet: impl Into<String>) -> Self {
        self.context.text_before_cursor = Some(snippet.into());
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }
}

/// Request for in-place voice editing (`Command Mode`, e.g. `Option+Fn` on highlighted text).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandRequest {
    /// Highlighted text currently selected by the user.
    pub selected_text: String,
    /// Spoken editing instruction (e.g. `"gør det her mere kortfattet på engelsk"`).
    pub instruction: String,
    /// Optional local screen/application context.
    #[serde(default)]
    pub context: FormatContext,
    /// Optional per-request timeout override in milliseconds.
    pub timeout_ms: Option<u64>,
}

impl CommandRequest {
    /// Creates a new in-place voice command request.
    pub fn new(selected_text: impl Into<String>, instruction: impl Into<String>) -> Self {
        Self {
            selected_text: selected_text.into(),
            instruction: instruction.into(),
            context: FormatContext::default(),
            timeout_ms: None,
        }
    }

    pub fn with_context(mut self, context: FormatContext) -> Self {
        self.context = context;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }
}

/// Result returned by the formatter client — guaranteed non-failing with graceful fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatResult {
    /// Final text to insert (either LLM-formatted or safe fallback text).
    pub text: String,
    /// `true` when the warm local LLM produced the accepted output.
    pub used_llm: bool,
    /// End-to-end formatting latency in milliseconds.
    pub latency_ms: u64,
    /// Non-`None` explanation whenever fallback text was returned instead of LLM output.
    pub fallback_reason: Option<String>,
}

impl FormatResult {
    pub fn llm(text: String, latency_ms: u64) -> Self {
        Self {
            text,
            used_llm: true,
            latency_ms,
            fallback_reason: None,
        }
    }

    pub fn fallback(text: String, latency_ms: u64, reason: impl Into<String>) -> Self {
        Self {
            text,
            used_llm: false,
            latency_ms,
            fallback_reason: Some(reason.into()),
        }
    }
}

/// Lifecycle state of the supervised local Metal `llama-server` process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ServerStatus {
    Stopped,
    Starting,
    Ready {
        port: u16,
        model_path: PathBuf,
        /// Unix timestamp (seconds) when the server became warm and healthy.
        warm_since: u64,
    },
    Failed(String),
}

impl ServerStatus {
    /// Returns the localhost base URL (`http://127.0.0.1:<port>`) when `Ready`.
    pub fn base_url(&self) -> Option<String> {
        match self {
            Self::Ready { port, .. } => Some(format!("http://127.0.0.1:{port}")),
            _ => None,
        }
    }

    /// Returns `true` if the server is currently warm and ready for requests.
    pub const fn is_ready(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }

    /// Returns warm uptime in seconds when `Ready`.
    pub fn uptime_secs(&self) -> Option<u64> {
        match self {
            Self::Ready { warm_since, .. } => {
                let now = current_unix_secs();
                Some(now.saturating_sub(*warm_since))
            }
            _ => None,
        }
    }
}

/// Returns current Unix timestamp in seconds without panicking.
pub(crate) fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Errors produced by `codictate-formatter` server supervision and configuration.
#[derive(Debug, Error)]
pub enum FormatterError {
    #[error("invalid format mode: {0}")]
    InvalidMode(String),

    #[error("llama-server binary not found (searched: {0})")]
    BinaryNotFound(String),

    #[error("GGUF model file not found: {0}")]
    ModelNotFound(PathBuf),

    #[error("failed to bind localhost ephemeral port: {0}")]
    PortAllocationFailed(#[source] std::io::Error),

    #[error("failed to spawn llama-server process: {0}")]
    SpawnFailed(#[source] std::io::Error),

    #[error("llama-server exited prematurely during startup ({status}): {stderr}")]
    PrematureExit { status: String, stderr: String },

    #[error("llama-server did not become healthy within {timeout_ms}ms: {detail}")]
    StartupTimeout { timeout_ms: u64, detail: String },

    #[error("http client initialization failed: {0}")]
    HttpClientInit(String),

    #[error("server supervisor stopped")]
    Stopped,
}
