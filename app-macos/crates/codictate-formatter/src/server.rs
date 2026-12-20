use crate::types::{FormatterError, ServerStatus, current_unix_secs};
use parking_lot::{Condvar, Mutex, RwLock};
use reqwest::blocking::Client;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

const STDERR_RING_CAPACITY: usize = 64;
const SIGTERM_GRACE_PERIOD: Duration = Duration::from_millis(500);
const MAX_FLAG_ADAPT_RETRIES: usize = 6;
const CONSECUTIVE_HEALTH_FAILURES_BEFORE_RESTART: u32 = 3;

/// Configuration for the supervised warm local Metal `llama-server`.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Optional explicit path to `llama-server`. Auto-discovered when `None`.
    pub binary_path: Option<PathBuf>,
    /// Optional explicit path to GGUF model. Defaults to
    /// `~/Library/Application Support/codictate/models/Qwen3-4B-Q4_K_M.gguf`.
    pub model_path: Option<PathBuf>,
    /// Number of layers to offload to Metal GPU (`-ngl`, default `99`).
    pub gpu_layers: i32,
    /// Context window size (`-c`, default `4096`).
    pub ctx_size: u32,
    /// Number of server slots (`--parallel`, default `1`).
    pub parallel: u32,
    /// KV cache reuse chunk size (`--cache-reuse`, default `Some(256)`).
    pub cache_reuse: Option<u32>,
    /// Flash Attention setting (`--flash-attn`, default `Some("on")`).
    pub flash_attn: Option<String>,
    /// Reasoning/thinking mode (`--reasoning`, default `Some("off")` — saves ~45–67ms per call on Qwen3).
    pub reasoning: Option<String>,
    /// Speculative decoding mode (`--spec-type`, default `Some("ngram-simple")` — 0 MB RAM, 158–168 tok/s).
    pub spec_type: Option<String>,
    /// N-gram lookup size N for `--spec-type ngram-simple` (`--spec-ngram-simple-size-n`, default `Some(2)`).
    pub spec_ngram_n: Option<u32>,
    /// Draft chunk length M for `--spec-type ngram-simple` (`--spec-ngram-simple-size-m`, default `Some(12)`).
    pub spec_ngram_m: Option<u32>,
    /// Maximum time to wait for `/health` -> `200 OK` on startup (default `30s`).
    pub startup_timeout: Duration,
    /// Polling cadence during startup health checks (default `150ms`).
    pub health_poll_interval: Duration,
    /// Background watchdog liveness cadence while running (default `2s`).
    pub health_check_interval: Duration,
    /// Maximum consecutive unexpected crash restart attempts before transitioning to `Failed`.
    pub max_restart_attempts: u32,
    /// Initial backoff delay before restarting after an unexpected crash (default `500ms`).
    pub base_backoff: Duration,
    /// Maximum capped exponential backoff delay (default `15s`).
    pub max_backoff: Duration,
    /// Additional CLI arguments appended verbatim to `llama-server`.
    pub extra_args: Vec<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            binary_path: None,
            model_path: None,
            gpu_layers: 99,
            ctx_size: 4096,
            parallel: 1,
            cache_reuse: Some(256),
            flash_attn: Some("on".to_string()),
            reasoning: Some("off".to_string()),
            spec_type: Some("ngram-simple".to_string()),
            spec_ngram_n: Some(2),
            spec_ngram_m: Some(12),
            startup_timeout: Duration::from_secs(30),
            health_poll_interval: Duration::from_millis(150),
            health_check_interval: Duration::from_secs(2),
            max_restart_attempts: 5,
            base_backoff: Duration::from_millis(500),
            max_backoff: Duration::from_secs(15),
            extra_args: Vec::new(),
        }
    }
}

/// Detected CLI flag compatibility for a given `llama-server` binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlagCapabilities {
    pub supports_cache_reuse: bool,
    pub flash_attn_style: FlashAttnStyle,
    pub supports_no_webui: bool,
    pub supports_reasoning: bool,
    pub supports_spec_ngram_simple: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashAttnStyle {
    /// Modern `llama.cpp`: `--flash-attn on|off|auto`
    ValueArg,
    /// Older `llama.cpp`: boolean `--flash-attn` (no value)
    BooleanFlag,
    /// Unsupported by this binary
    Unsupported,
}

impl Default for FlagCapabilities {
    fn default() -> Self {
        Self {
            supports_cache_reuse: true,
            flash_attn_style: FlashAttnStyle::ValueArg,
            supports_no_webui: true,
            supports_reasoning: true,
            supports_spec_ngram_simple: true,
        }
    }
}

/// Default model path inside macOS Application Support (`~/Library/Application Support/codictate/models/Qwen3-4B-Q4_K_M.gguf`).
pub fn default_model_path() -> Option<PathBuf> {
    dirs::home_dir().map(|home| {
        home.join("Library")
            .join("Application Support")
            .join("codictate")
            .join("models")
            .join("Qwen3-4B-Q4_K_M.gguf")
    })
}

/// Resolves the `llama-server` binary path from explicit override, bundled app paths,
/// workspace `native-libs/bin/`, Homebrew, or `$PATH`.
pub fn resolve_binary_path(explicit: Option<&Path>) -> Result<PathBuf, FormatterError> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(FormatterError::BinaryNotFound(path.display().to_string()));
    }

    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(env_path) = std::env::var("CODICTATE_LLAMA_SERVER")
        && !env_path.trim().is_empty()
    {
        candidates.push(PathBuf::from(env_path));
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        // Bundled `Codictate.app/Contents/MacOS/llama-server`
        candidates.push(exe_dir.join("llama-server"));
        // Bundled `Contents/Resources/llama-server`
        candidates.push(exe_dir.join("../Resources/llama-server"));
        candidates.push(exe_dir.join("../native-libs/bin/llama-server"));
        candidates.push(exe_dir.join("../../native-libs/bin/llama-server"));
        candidates.push(exe_dir.join("../../../native-libs/bin/llama-server"));
    }

    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("native-libs/bin/llama-server"));
        candidates.push(cwd.join("codictate-rs/native-libs/bin/llama-server"));
    }

    candidates.push(PathBuf::from("/opt/homebrew/bin/llama-server"));
    candidates.push(PathBuf::from("/usr/local/bin/llama-server"));

    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            candidates.push(dir.join("llama-server"));
        }
    }

    for candidate in &candidates {
        if candidate.is_file() {
            return Ok(candidate.clone());
        }
    }

    let searched = candidates
        .iter()
        .take(6)
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(FormatterError::BinaryNotFound(searched))
}

/// Resolves the GGUF model path from explicit override, env var, or default Application Support location.
pub fn resolve_model_path(explicit: Option<&Path>) -> Result<PathBuf, FormatterError> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(FormatterError::ModelNotFound(path.to_path_buf()));
    }

    if let Ok(env_path) = std::env::var("CODICTATE_FORMATTER_MODEL")
        && !env_path.trim().is_empty()
    {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Ok(p);
        }
        return Err(FormatterError::ModelNotFound(p));
    }

    let default_path = default_model_path()
        .unwrap_or_else(|| PathBuf::from("Qwen3-4B-Q4_K_M.gguf"));
    if default_path.is_file() {
        return Ok(default_path);
    }

    Err(FormatterError::ModelNotFound(default_path))
}

/// Allocates a free ephemeral TCP port strictly bound to `127.0.0.1` (zero external exposure).
pub fn pick_ephemeral_port() -> Result<u16, FormatterError> {
    let listener =
        TcpListener::bind("127.0.0.1:0").map_err(FormatterError::PortAllocationFailed)?;
    let port = listener
        .local_addr()
        .map_err(FormatterError::PortAllocationFailed)?
        .port();
    drop(listener);
    Ok(port)
}

/// Probes `<binary> --help` output to detect supported CLI flag spellings.
pub fn probe_flag_capabilities(binary: &Path) -> FlagCapabilities {
    let Ok(output) = Command::new(binary)
        .arg("--help")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
    else {
        return FlagCapabilities::default();
    };

    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    parse_capabilities_from_help(&combined)
}

/// Parses `llama-server --help` text into `FlagCapabilities`.
pub fn parse_capabilities_from_help(help_text: &str) -> FlagCapabilities {
    if help_text.trim().is_empty() {
        return FlagCapabilities::default();
    }

    let supports_cache_reuse = help_text.contains("--cache-reuse");
    let supports_no_webui = help_text.contains("--no-webui");
    let supports_reasoning = help_text.lines().any(|line| {
        line.contains("--reasoning ")
            || line.contains("--reasoning[")
            || line.trim_end().ends_with("--reasoning")
    });
    let supports_spec_ngram_simple = help_text.contains("--spec-type")
        && help_text.contains("--spec-ngram-simple-size-n")
        && help_text.contains("--spec-ngram-simple-size-m");

    let flash_attn_style = if let Some(fa_line) = help_text
        .lines()
        .find(|line| line.contains("--flash-attn"))
    {
        if fa_line.contains("[on|off|auto]")
            || fa_line.contains("on|off")
            || fa_line.contains("--flash-attn <")
            || fa_line.contains("--flash-attn [")
        {
            FlashAttnStyle::ValueArg
        } else {
            FlashAttnStyle::BooleanFlag
        }
    } else {
        FlashAttnStyle::Unsupported
    };

    FlagCapabilities {
        supports_cache_reuse,
        flash_attn_style,
        supports_no_webui,
        supports_reasoning,
        supports_spec_ngram_simple,
    }
}

/// Builds the launch argument list for `llama-server` respecting detected `FlagCapabilities`.
pub fn build_launch_args(
    config: &ServerConfig,
    model_path: &Path,
    port: u16,
    caps: &FlagCapabilities,
) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        model_path.to_string_lossy().into_owned(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "-ngl".to_string(),
        config.gpu_layers.to_string(),
        "-c".to_string(),
        config.ctx_size.to_string(),
        "--parallel".to_string(),
        config.parallel.to_string(),
    ];

    if caps.supports_cache_reuse
        && let Some(reuse) = config.cache_reuse
    {
        args.push("--cache-reuse".to_string());
        args.push(reuse.to_string());
    }

    if caps.supports_no_webui {
        args.push("--no-webui".to_string());
    }

    if let Some(fa_value) = config.flash_attn.as_deref() {
        match caps.flash_attn_style {
            FlashAttnStyle::ValueArg => {
                args.push("--flash-attn".to_string());
                args.push(fa_value.to_string());
            }
            FlashAttnStyle::BooleanFlag => {
                if !fa_value.eq_ignore_ascii_case("off") {
                    args.push("--flash-attn".to_string());
                }
            }
            FlashAttnStyle::Unsupported => {}
        }
    }

    if caps.supports_reasoning
        && let Some(ref reasoning) = config.reasoning
    {
        args.push("--reasoning".to_string());
        args.push(reasoning.clone());
    }

    if caps.supports_spec_ngram_simple
        && let Some(ref spec_type) = config.spec_type
    {
        args.push("--spec-type".to_string());
        args.push(spec_type.clone());
        if spec_type == "ngram-simple" {
            if let Some(n) = config.spec_ngram_n {
                args.push("--spec-ngram-simple-size-n".to_string());
                args.push(n.to_string());
            }
            if let Some(m) = config.spec_ngram_m {
                args.push("--spec-ngram-simple-size-m".to_string());
                args.push(m.to_string());
            }
        }
    }

    args.extend(config.extra_args.iter().cloned());
    args
}

/// Inspects `llama-server` startup stderr for unsupported/incompatible CLI flags and mutates
/// `caps` to omit or downgrade the offending flag. Returns `true` if a flag was adapted.
pub fn adapt_capabilities_from_stderr(caps: &mut FlagCapabilities, stderr: &str) -> bool {
    let lower = stderr.to_ascii_lowercase();
    let looks_like_arg_error = lower.contains("invalid argument")
        || lower.contains("unknown argument")
        || lower.contains("unknown option")
        || lower.contains("unrecognized")
        || lower.contains("invalid option")
        || lower.contains("unexpected argument")
        || lower.contains("error parsing");

    if !looks_like_arg_error {
        return false;
    }

    let mut changed = false;

    if lower.contains("--cache-reuse") && caps.supports_cache_reuse {
        caps.supports_cache_reuse = false;
        changed = true;
    }

    if (lower.contains("--flash-attn") || lower.contains(" -fa"))
        && caps.flash_attn_style != FlashAttnStyle::Unsupported
    {
        caps.flash_attn_style = match caps.flash_attn_style {
            FlashAttnStyle::ValueArg => {
                if lower.contains("unknown") || lower.contains("unrecognized") {
                    FlashAttnStyle::Unsupported
                } else {
                    FlashAttnStyle::BooleanFlag
                }
            }
            FlashAttnStyle::BooleanFlag => FlashAttnStyle::Unsupported,
            FlashAttnStyle::Unsupported => FlashAttnStyle::Unsupported,
        };
        changed = true;
    }

    if lower.contains("--no-webui") && caps.supports_no_webui {
        caps.supports_no_webui = false;
        changed = true;
    }

    if (lower.contains("--reasoning") || lower.contains(" -rea")) && caps.supports_reasoning {
        caps.supports_reasoning = false;
        changed = true;
    }

    if (lower.contains("--spec-type") || lower.contains("--spec-ngram"))
        && caps.supports_spec_ngram_simple
    {
        caps.supports_spec_ngram_simple = false;
        changed = true;
    }

    changed
}

/// Computes bounded exponential backoff duration for crash recovery attempt `attempt` (1-indexed).
pub fn compute_backoff(attempt: u32, base: Duration, max: Duration) -> Duration {
    let shift = attempt.saturating_sub(1).min(16);
    let multiplier = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
    base.saturating_mul(multiplier).min(max)
}

/// Checks whether a `/health` HTTP response indicates the server is warm and ready.
pub(crate) fn is_health_response_ready(status_code: u16, body: &str) -> bool {
    if status_code != 200 {
        return false;
    }
    let trimmed = body.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("ok") {
        return true;
    }
    if let Ok(json_val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(status_str) = json_val.get("status").and_then(|v| v.as_str()) {
            return status_str.eq_ignore_ascii_case("ok");
        }
        return json_val.get("error").is_none();
    }
    true
}

type ReplySlot = Arc<(Mutex<Option<Result<ServerStatus, FormatterError>>>, Condvar)>;

fn new_reply_slot() -> ReplySlot {
    Arc::new((Mutex::new(None), Condvar::new()))
}

fn complete_reply(slot: &mut Option<ReplySlot>, result: Result<ServerStatus, FormatterError>) {
    if let Some(reply) = slot.take() {
        let mut guard = reply.0.lock();
        *guard = Some(result);
        reply.1.notify_all();
    }
}

fn wait_reply(slot: &ReplySlot, timeout: Duration) -> Result<ServerStatus, FormatterError> {
    let mut guard = slot.0.lock();
    let deadline = Instant::now() + timeout;
    while guard.is_none() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(FormatterError::StartupTimeout {
                timeout_ms: timeout.as_millis() as u64,
                detail: "timed out waiting for supervisor reply".to_string(),
            });
        }
        let res = reply_wait_for(reply_cv(slot), &mut guard, remaining);
        if res.timed_out() && guard.is_none() {
            return Err(FormatterError::StartupTimeout {
                timeout_ms: timeout.as_millis() as u64,
                detail: "timed out waiting for supervisor reply".to_string(),
            });
        }
    }
    guard.take().unwrap_or(Err(FormatterError::Stopped))
}

fn reply_cv(slot: &ReplySlot) -> &Condvar {
    &slot.1
}

fn reply_wait_for(
    cv: &Condvar,
    guard: &mut parking_lot::MutexGuard<'_, Option<Result<ServerStatus, FormatterError>>>,
    timeout: Duration,
) -> parking_lot::WaitTimeoutResult {
    cv.wait_for(guard, timeout)
}

struct ControlState {
    shutdown: bool,
    pending_swap: Option<(PathBuf, ReplySlot)>,
    pending_start: Option<ReplySlot>,
}

struct SupervisorShared {
    status: RwLock<ServerStatus>,
    control: Mutex<ControlState>,
    condvar: Condvar,
}

impl SupervisorShared {
    fn set_status(&self, new_status: ServerStatus) {
        *self.status.write() = new_status;
    }

    fn status(&self) -> ServerStatus {
        self.status.read().clone()
    }

    /// Sleeps up to `duration`, waking immediately if `shutdown` or `pending_swap` arrives.
    /// Returns `true` if woken early by a control signal.
    fn sleep_interruptible(&self, duration: Duration) -> bool {
        let mut ctrl = self.control.lock();
        if ctrl.shutdown || ctrl.pending_swap.is_some() {
            return true;
        }
        let _ = self.condvar.wait_for(&mut ctrl, duration);
        ctrl.shutdown || ctrl.pending_swap.is_some()
    }
}

/// RAII guard owning a live `llama-server` child process and its stderr ring buffer.
/// Guarantees clean `SIGTERM` -> 500ms -> `SIGKILL` termination on drop (zero orphans).
struct ChildGuard {
    child: Child,
    port: u16,
    stderr_lines: Arc<Mutex<VecDeque<String>>>,
    stderr_thread: Option<JoinHandle<()>>,
}

impl ChildGuard {
    fn spawn(
        binary: &Path,
        args: &[String],
        port: u16,
    ) -> Result<Self, FormatterError> {
        let mut child = Command::new(binary)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(FormatterError::SpawnFailed)?;

        let stderr_lines = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_RING_CAPACITY)));
        let stderr_thread = child.stderr.take().and_then(|stderr| {
            let ring = Arc::clone(&stderr_lines);
            thread::Builder::new()
                .name("llama-server-stderr".to_string())
                .spawn(move || {
                    let reader = BufReader::new(stderr);
                    for line in reader.lines().map_while(Result::ok) {
                        debug!(target: "codictate_formatter::llama_stderr", "{line}");
                        let mut guard = ring.lock();
                        if guard.len() >= STDERR_RING_CAPACITY {
                            guard.pop_front();
                        }
                        guard.push_back(line);
                    }
                })
                .ok()
        });

        Ok(Self {
            child,
            port,
            stderr_lines,
            stderr_thread,
        })
    }

    fn stderr_tail(&self) -> String {
        let guard = self.stderr_lines.lock();
        guard.iter().cloned().collect::<Vec<_>>().join("\n")
    }

    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child.try_wait()
    }

    fn shutdown_cleanly(&mut self) {
        terminate_child(&mut self.child);
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.shutdown_cleanly();
    }
}

/// Terminates a child process gracefully with `SIGTERM`, waits up to 500ms, then forces `SIGKILL`.
pub fn terminate_child(child: &mut Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }

    let pid = child.id();
    if pid > 0 && pid <= i32::MAX as u32 {
        // SAFETY: `pid` is validated to be a strictly positive OS child PID returned by `Child::id()`.
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGTERM);
        }
    }

    let deadline = Instant::now() + SIGTERM_GRACE_PERIOD;
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => thread::sleep(Duration::from_millis(20)),
            Err(_) => break,
        }
    }

    let _ = child.kill();
    let _ = child.wait();
}

/// Supervised persistent warm local Metal `llama-server` manager.
///
/// - Binds exclusively to `127.0.0.1:<ephemeral_port>`.
/// - Monitors process liveness & `/health` with bounded exponential-backoff auto-restart.
/// - Supports hot-swapping GGUF models with zero stale processes.
/// - Guarantees `SIGTERM` -> 500ms -> `SIGKILL` cleanup on `Drop`.
pub struct LlamaServerSupervisor {
    config: ServerConfig,
    shared: Arc<SupervisorShared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl LlamaServerSupervisor {
    /// Creates a new supervisor in the `Stopped` state. Call [`Self::start`] or
    /// [`Self::start_background`] to launch the warm Metal server.
    pub fn new(config: ServerConfig) -> Self {
        Self {
            config,
            shared: Arc::new(SupervisorShared {
                status: RwLock::new(ServerStatus::Stopped),
                control: Mutex::new(ControlState {
                    shutdown: false,
                    pending_swap: None,
                    pending_start: None,
                }),
                condvar: Condvar::new(),
            }),
            worker: Mutex::new(None),
        }
    }

    /// Returns a snapshot of the current [`ServerStatus`].
    pub fn status(&self) -> ServerStatus {
        self.shared.status()
    }

    /// Returns a cloned handle to the shared status lock (useful for lightweight polling).
    pub fn is_ready(&self) -> bool {
        self.shared.status().is_ready()
    }

    /// Starts the supervisor in the background without blocking on model warm-up.
    pub fn start_background(&self) -> Result<(), FormatterError> {
        let _ = self.launch_worker(false)?;
        Ok(())
    }

    /// Starts the supervisor and blocks until `llama-server` becomes `Ready` or fails
    /// (bounded by `config.startup_timeout`).
    pub fn start(&self) -> Result<ServerStatus, FormatterError> {
        let Some(reply) = self.launch_worker(true)? else {
            return Ok(self.status());
        };
        let wait_budget = self.config.startup_timeout + Duration::from_secs(2);
        wait_reply(&reply, wait_budget)
    }

    fn launch_worker(&self, await_ready: bool) -> Result<Option<ReplySlot>, FormatterError> {
        let mut worker_guard = self.worker.lock();
        if worker_guard.is_some() {
            return Ok(None);
        }

        let binary = resolve_binary_path(self.config.binary_path.as_deref())?;
        let model = resolve_model_path(self.config.model_path.as_deref())?;

        let reply = if await_ready {
            Some(new_reply_slot())
        } else {
            None
        };

        {
            let mut ctrl = self.shared.control.lock();
            ctrl.shutdown = false;
            ctrl.pending_swap = None;
            ctrl.pending_start = reply.clone();
        }
        self.shared.set_status(ServerStatus::Starting);

        let config = self.config.clone();
        let shared = Arc::clone(&self.shared);
        let handle = thread::Builder::new()
            .name("codictate-llama-supervisor".to_string())
            .spawn(move || supervisor_loop(config, binary, model, shared))
            .map_err(FormatterError::SpawnFailed)?;

        *worker_guard = Some(handle);
        Ok(reply)
    }

    /// Hot-swaps the loaded GGUF model, cleanly terminating the previous `llama-server`
    /// instance and waiting for the new model to become warm and healthy.
    pub fn hot_swap_model(&self, new_model_path: PathBuf) -> Result<ServerStatus, FormatterError> {
        if !new_model_path.is_file() {
            return Err(FormatterError::ModelNotFound(new_model_path));
        }

        let reply = {
            let mut worker_guard = self.worker.lock();
            if worker_guard.is_none() {
                let mut cfg = self.config.clone();
                cfg.model_path = Some(new_model_path.clone());
                let binary = resolve_binary_path(cfg.binary_path.as_deref())?;
                let reply = new_reply_slot();
                {
                    let mut ctrl = self.shared.control.lock();
                    ctrl.shutdown = false;
                    ctrl.pending_swap = None;
                    ctrl.pending_start = Some(reply.clone());
                }
                self.shared.set_status(ServerStatus::Starting);
                let shared = Arc::clone(&self.shared);
                let handle = thread::Builder::new()
                    .name("codictate-llama-supervisor".to_string())
                    .spawn(move || supervisor_loop(cfg, binary, new_model_path, shared))
                    .map_err(FormatterError::SpawnFailed)?;
                *worker_guard = Some(handle);
                reply
            } else {
                let reply = new_reply_slot();
                {
                    let mut ctrl = self.shared.control.lock();
                    ctrl.pending_swap = Some((new_model_path, reply.clone()));
                    self.shared.condvar.notify_all();
                }
                reply
            }
        };

        let wait_budget = self.config.startup_timeout + Duration::from_secs(3);
        wait_reply(&reply, wait_budget)
    }

    /// Gracefully shuts down the supervisor thread and guarantees clean child termination.
    pub fn shutdown(&self) {
        {
            let mut ctrl = self.shared.control.lock();
            ctrl.shutdown = true;
            complete_reply(&mut ctrl.pending_start, Err(FormatterError::Stopped));
            if let Some((_, mut swap_reply)) = ctrl.pending_swap.take().map(|(p, r)| (p, Some(r))) {
                complete_reply(&mut swap_reply, Err(FormatterError::Stopped));
            }
            self.shared.condvar.notify_all();
        }

        if let Some(handle) = self.worker.lock().take() {
            let _ = handle.join();
        }
        self.shared.set_status(ServerStatus::Stopped);
    }
}

impl Drop for LlamaServerSupervisor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn supervisor_loop(
    config: ServerConfig,
    binary: PathBuf,
    initial_model: PathBuf,
    shared: Arc<SupervisorShared>,
) {
    let http_client = match Client::builder()
        .no_proxy()
        .timeout(Duration::from_millis(500))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            let err_msg = e.to_string();
            shared.set_status(ServerStatus::Failed(err_msg.clone()));
            let mut ctrl = shared.control.lock();
            complete_reply(
                &mut ctrl.pending_start,
                Err(FormatterError::HttpClientInit(err_msg)),
            );
            return;
        }
    };

    let mut capabilities = probe_flag_capabilities(&binary);
    let mut current_model = initial_model;
    let mut active_child: Option<ChildGuard> = None;
    let mut consecutive_failures: u32 = 0;
    let mut consecutive_health_failures: u32 = 0;
    let mut active_reply: Option<ReplySlot> = {
        let mut ctrl = shared.control.lock();
        ctrl.pending_start.take()
    };

    loop {
        // 1. Check control commands (shutdown or hot-swap).
        {
            let mut ctrl = shared.control.lock();
            if ctrl.shutdown {
                drop(ctrl);
                drop(active_child);
                complete_reply(&mut active_reply, Err(FormatterError::Stopped));
                shared.set_status(ServerStatus::Stopped);
                return;
            }
            if let Some((new_model, swap_reply)) = ctrl.pending_swap.take() {
                drop(ctrl);
                info!(
                    old_model = %current_model.display(),
                    new_model = %new_model.display(),
                    "Hot-swapping formatter GGUF model"
                );
                // Cleanly terminate previous server before launching new model.
                drop(active_child.take());
                current_model = new_model;
                consecutive_failures = 0;
                consecutive_health_failures = 0;
                complete_reply(&mut active_reply, Err(FormatterError::Stopped));
                active_reply = Some(swap_reply);
                shared.set_status(ServerStatus::Starting);
            }
        }

        // 2. If no child is running, spawn and wait for `/health` -> 200 OK.
        if active_child.is_none() {
            shared.set_status(ServerStatus::Starting);
            match spawn_and_wait_healthy(
                &config,
                &binary,
                &current_model,
                &mut capabilities,
                &http_client,
                &shared,
            ) {
                Ok(guard) => {
                    let ready = ServerStatus::Ready {
                        port: guard.port,
                        model_path: current_model.clone(),
                        warm_since: current_unix_secs(),
                    };
                    info!(
                        port = guard.port,
                        model = %current_model.display(),
                        "Warm Metal llama-server is ready"
                    );
                    shared.set_status(ready.clone());
                    complete_reply(&mut active_reply, Ok(ready));
                    consecutive_failures = 0;
                    consecutive_health_failures = 0;
                    active_child = Some(guard);
                }
                Err(FormatterError::Stopped) => {
                    // Interrupted by shutdown or hot-swap; loop top will handle immediately.
                    continue;
                }
                Err(err) => {
                    consecutive_failures = consecutive_failures.saturating_add(1);
                    let err_text = err.to_string();
                    warn!(
                        attempt = consecutive_failures,
                        max_attempts = config.max_restart_attempts,
                        error = %err_text,
                        "llama-server failed to start"
                    );

                    // If caller is synchronously awaiting start/hot-swap, report the error right away
                    // if retries are exhausted or on non-transient startup error.
                    if consecutive_failures >= config.max_restart_attempts {
                        shared.set_status(ServerStatus::Failed(err_text));
                        complete_reply(&mut active_reply, Err(err));
                        // Park cleanly until shutdown or hot-swap resets us.
                        let mut ctrl = shared.control.lock();
                        while !ctrl.shutdown && ctrl.pending_swap.is_none() {
                            shared.condvar.wait(&mut ctrl);
                        }
                        continue;
                    }

                    // Report immediate failure on synchronous start if startup timed out,
                    // while still continuing bounded background recovery if not shut down.
                    if active_reply.is_some()
                        && matches!(err, FormatterError::StartupTimeout { .. })
                    {
                        complete_reply(&mut active_reply, Err(err));
                    }

                    let backoff = compute_backoff(
                        consecutive_failures,
                        config.base_backoff,
                        config.max_backoff,
                    );
                    debug!(backoff_ms = backoff.as_millis(), "Backing off before restart");
                    let _ = shared.sleep_interruptible(backoff);
                }
            }
            continue;
        }

        // 3. Running watchdog: wait for health_check_interval (waking early on control events).
        if shared.sleep_interruptible(config.health_check_interval) {
            continue;
        }

        // 4. Verify child process hasn't crashed and `/health` still responds OK.
        let mut crashed_reason: Option<String> = None;
        if let Some(ref mut child) = active_child {
            match child.try_wait() {
                Ok(Some(exit_status)) => {
                    let stderr = child.stderr_tail();
                    crashed_reason = Some(format!(
                        "process exited unexpectedly ({exit_status}): {stderr}"
                    ));
                }
                Ok(None) => {
                    let health_url = format!("http://127.0.0.1:{}/health", child.port);
                    let healthy = match http_client.get(&health_url).send() {
                        Ok(resp) => {
                            let code = resp.status().as_u16();
                            let body = resp.text().unwrap_or_default();
                            is_health_response_ready(code, &body)
                        }
                        Err(_) => false,
                    };
                    if healthy {
                        consecutive_health_failures = 0;
                    } else {
                        consecutive_health_failures += 1;
                        warn!(
                            failures = consecutive_health_failures,
                            port = child.port,
                            "Warm llama-server health check failed"
                        );
                        if consecutive_health_failures >= CONSECUTIVE_HEALTH_FAILURES_BEFORE_RESTART
                        {
                            crashed_reason = Some(format!(
                                "failed {consecutive_health_failures} consecutive /health checks"
                            ));
                        }
                    }
                }
                Err(e) => {
                    crashed_reason = Some(format!("failed polling child status: {e}"));
                }
            }
        }

        if let Some(reason) = crashed_reason {
            warn!(reason = %reason, "Restarting crashed/unhealthy llama-server");
            drop(active_child.take());
            consecutive_failures = consecutive_failures.saturating_add(1);
            if consecutive_failures >= config.max_restart_attempts {
                shared.set_status(ServerStatus::Failed(reason));
                let mut ctrl = shared.control.lock();
                while !ctrl.shutdown && ctrl.pending_swap.is_none() {
                    shared.condvar.wait(&mut ctrl);
                }
            } else {
                shared.set_status(ServerStatus::Starting);
                let backoff = compute_backoff(
                    consecutive_failures,
                    config.base_backoff,
                    config.max_backoff,
                );
                let _ = shared.sleep_interruptible(backoff);
            }
        }
    }
}

fn spawn_and_wait_healthy(
    config: &ServerConfig,
    binary: &Path,
    model_path: &Path,
    capabilities: &mut FlagCapabilities,
    http_client: &Client,
    shared: &SupervisorShared,
) -> Result<ChildGuard, FormatterError> {
    for flag_attempt in 0..=MAX_FLAG_ADAPT_RETRIES {
        let port = pick_ephemeral_port()?;
        let args = build_launch_args(config, model_path, port, capabilities);
        debug!(
            binary = %binary.display(),
            port,
            attempt = flag_attempt,
            args = ?args,
            "Spawning llama-server"
        );

        let mut guard = ChildGuard::spawn(binary, &args, port)?;
        let deadline = Instant::now() + config.startup_timeout;
        let health_url = format!("http://127.0.0.1:{port}/health");

        loop {
            // Interrupt immediately if shutdown or hot-swap requested.
            {
                let ctrl = shared.control.lock();
                if ctrl.shutdown || ctrl.pending_swap.is_some() {
                    return Err(FormatterError::Stopped);
                }
            }

            // Detect immediate crash or unsupported CLI flag before burning timeout.
            if let Ok(Some(exit_status)) = guard.try_wait() {
                // Give stderr reader a brief moment to flush remaining lines.
                thread::sleep(Duration::from_millis(30));
                let stderr = guard.stderr_tail();
                if flag_attempt < MAX_FLAG_ADAPT_RETRIES
                    && adapt_capabilities_from_stderr(capabilities, &stderr)
                {
                    warn!(
                        ?capabilities,
                        "llama-server rejected an optional flag; retrying with adapted flags"
                    );
                    break;
                }
                return Err(FormatterError::PrematureExit {
                    status: exit_status.to_string(),
                    stderr,
                });
            }

            let last_health_detail = match http_client.get(&health_url).send() {
                Ok(resp) => {
                    let code = resp.status().as_u16();
                    let body = resp.text().unwrap_or_default();
                    if is_health_response_ready(code, &body) {
                        return Ok(guard);
                    }
                    format!("HTTP {code}: {}", body.trim())
                }
                Err(e) => e.to_string(),
            };

            if Instant::now() >= deadline {
                let stderr = guard.stderr_tail();
                let detail = if stderr.is_empty() {
                    last_health_detail
                } else {
                    format!("{last_health_detail}; stderr: {stderr}")
                };
                return Err(FormatterError::StartupTimeout {
                    timeout_ms: config.startup_timeout.as_millis() as u64,
                    detail,
                });
            }

            if shared.sleep_interruptible(config.health_poll_interval) {
                return Err(FormatterError::Stopped);
            }
        }
    }

    Err(FormatterError::PrematureExit {
        status: "flag adaptation exhausted".to_string(),
        stderr: String::new(),
    })
}
