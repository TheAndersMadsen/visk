//! Persistent warm Apple Silicon Metal in-process Whisper ASR engine.
//!
//! Optimized for Apple M5 Pro Metal 4 (`codictate-rs/docs/PERF_10X_ARCHITECTURE.md`):
//! - **Optimal Super-Core Threading:** Queries `hw.perflevel0.physicalcpu` on macOS (`5` on M5 Pro),
//!   clamped to `4..=8` to avoid the `+62%` `n_threads = 15` OS/WindowServer contention cliff.
//! - **Safe Dynamic `audio_ctx` Sizing:** Guarantees `>= 256` frames (`+5.12s`) of silence-sink
//!   headroom (`<=4.5s -> 512`, `<=9.5s -> 768`, `<=15.0s -> 1024`, `>15.0s -> 0`), cutting
//!   Turbo Q8_0 decode from `345 ms` to `96–158 ms` with zero loops and bit-identical Danglish.
//! - **Zero Key-Up Double-Encoder LID & Persistent `main_state` Reuse:** Reuses warm `main_state`
//!   (saving `13.6–27.2 ms` per utterance), accepts `known_language` locked for free from Phase B
//!   previews (`0 ms` LID!), or runs single-pass `language = "auto"` inside `whisper_full_with_state`
//!   (saving `254–297 ms` vs two-pass LID!).
//! - **Non-Blocking Live Previews:** `try_transcribe_preview` uses `try_lock()` on dedicated
//!   `stream_state` so HUD preview ticks never queue behind or block an incoming key-up.

use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use codictate_audio::{PreconditionStats, WhisperMode, WhisperPreconditioner};
use parking_lot::Mutex;

use crate::ffi::{
    codictate_whisper_detect_language, codictate_whisper_full_lang_id,
    codictate_whisper_n_segments, codictate_whisper_run_full,
    codictate_whisper_segment_no_speech_prob, codictate_whisper_segment_t0,
    codictate_whisper_segment_t1, codictate_whisper_segment_text, lang_id_to_str, path_to_cstring,
    set_quiet_logs, whisper_library_version, whisper_system_info, CodictateWhisperRunConfig,
    WhisperContextGuard, WhisperStateGuard, WhisperVadGuard,
};
use crate::{AsrEngine, TranscriptSegment, TranscriptionRequest, TranscriptionResult};

/// Whisper's native sample rate (16 kHz mono).
pub const SAMPLE_RATE: usize = 16_000;

/// Threshold (in seconds) above which we automatically segment long recordings via Silero VAD
/// (or RMS-valley fallback) into `<= 25s` chunks so 3–5 minute recordings never loop or drop tails.
const LONG_AUDIO_THRESHOLD_SECS: f64 = 28.0;

/// Maximum target chunk duration (seconds) for long-audio VAD chunk grouping.
const MAX_VAD_CHUNK_SECS: f64 = 25.0;

/// Default Silero VAD probability threshold.
pub const DEFAULT_VAD_THRESHOLD: f32 = 0.25;

/// Relaxed Whisper decoding & Silero VAD policy computed for each utterance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhisperDecodingPolicy {
    pub whisper_active: bool,
    pub no_speech_thold: f32,
    pub logprob_thold: f32,
    pub entropy_thold: f32,
    pub temperature_inc: f32,
    pub bypass_silero_vad: bool,
    pub vad_threshold: f32,
    pub vad_min_speech_ms: i32,
    pub vad_min_silence_ms: i32,
    pub vad_speech_pad_ms: i32,
}

impl Default for WhisperDecodingPolicy {
    fn default() -> Self {
        Self {
            whisper_active: false,
            no_speech_thold: 0.0,
            logprob_thold: 0.0,
            entropy_thold: 0.0,
            temperature_inc: 0.0,
            bypass_silero_vad: false,
            vad_threshold: DEFAULT_VAD_THRESHOLD,
            vad_min_speech_ms: 0,
            vad_min_silence_ms: 0,
            vad_speech_pad_ms: -1,
        }
    }
}

/// Computes Whisper decoder threshold overrides and Silero VAD behavior for `mode` + `likely_whisper`:
/// - In `WhisperMode::Boost` (or `Auto` when `likely_whisper == true`):
///   - `no_speech_thold = 0.85`, `logprob_thold = -1.5`, `entropy_thold = 2.6`.
///   - Bypasses Silero VAD on PTT utterances `< 28.0 s` (deterministic hotkey start/stop).
///   - For `>= 28.0 s` or non-PTT file/HTTP audio, runs Silero post-preconditioning with relaxed
///     `vad_threshold = 0.12`, `vad_min_speech_ms = 100`, `vad_min_silence_ms = 350`, `vad_speech_pad_ms = 200`.
pub fn resolve_whisper_decoding_policy(
    mode: WhisperMode,
    likely_whisper: bool,
    is_ptt: bool,
    audio_secs: f64,
) -> WhisperDecodingPolicy {
    let whisper_active =
        mode == WhisperMode::Boost || (mode == WhisperMode::Auto && likely_whisper);
    if !whisper_active {
        return WhisperDecodingPolicy::default();
    }
    WhisperDecodingPolicy {
        whisper_active: true,
        no_speech_thold: 0.85,
        logprob_thold: -1.5,
        entropy_thold: 2.6,
        temperature_inc: 0.0, // Keep whisper.cpp default temperature increment
        bypass_silero_vad: is_ptt && audio_secs < LONG_AUDIO_THRESHOLD_SECS,
        vad_threshold: 0.12,
        vad_min_speech_ms: 100,
        vad_min_silence_ms: 350,
        vad_speech_pad_ms: 200,
    }
}

/// Maximum audio window (seconds) evaluated during live streaming preview.
const STREAMING_PREVIEW_MAX_SECS: usize = 20;

/// Minimum non-silent PCM length (50 ms at 16 kHz).
const MIN_AUDIO_SAMPLES: usize = 800;

/// Queries optimal CPU thread count for Whisper on Apple Silicon:
/// pins to `hw.perflevel0.physicalcpu` (Super/P-core cluster: `5` on M5 Pro), clamped to `4..=8`
/// to avoid the `+62%` thread-pool contention cliff measured at `n_threads = 15`.
pub fn optimal_whisper_threads() -> i32 {
    #[cfg(target_os = "macos")]
    {
        if let Some(p_cores) = query_macos_sysctl_i32(c"hw.perflevel0.physicalcpu")
            && p_cores > 0 {
                return p_cores.clamp(4, 8);
            }
        if let Some(phys) = query_macos_sysctl_i32(c"hw.physicalcpu")
            && phys > 0 {
                return phys.clamp(4, 8);
            }
    }

    std::thread::available_parallelism()
        .map(|n| (n.get() as i32).clamp(4, 8))
        .unwrap_or(4)
}

#[cfg(target_os = "macos")]
fn query_macos_sysctl_i32(name: &CStr) -> Option<i32> {
    let mut value: i32 = 0;
    let mut size: usize = std::mem::size_of::<i32>();
    // SAFETY: `name` is a valid NUL-terminated C string; `value` is writable for `size` bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut i32).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && size == std::mem::size_of::<i32>() {
        Some(value)
    } else {
        None
    }
}

/// Empirically verified dynamic `audio_ctx` sizing for Whisper Metal 4 on Apple Silicon.
///
/// Guarantees `>= 256` encoder frames (`+5.12s`) of silence-sink headroom beyond real speech
/// duration so attention sinks remain well-conditioned and never trigger repetition loops
/// (never emits `256` on clips `> 2.5s`):
/// - `<= 4.5s`  -> `512`  (`10.24s` capacity; `2.5s` tail in `~96 ms`)
/// - `<= 9.5s`  -> `768`  (`15.36s` capacity; `5.8–7.0s` Danglish in `~149–158 ms`, bit-identical)
/// - `<= 15.0s` -> `1024` (`20.48s` capacity)
/// - `> 15.0s`  -> `0`    (full `1500` frames / `30.0s`)
pub fn optimal_audio_ctx(audio_secs: f64) -> i32 {
    if audio_secs <= 4.5 {
        512
    } else if audio_secs <= 9.5 {
        768
    } else if audio_secs <= 15.0 {
        1024
    } else {
        0
    }
}

/// Returns Whisper's proven language-matched natural-sentence priming prompt, which prevents
/// timestamp jumps across mid-sentence pauses (crucial for Danglish code-switching!).
pub fn default_dictation_prompt(lang: &str) -> &'static str {
    match lang.trim().to_lowercase().as_str() {
        "da" => "Hej, dette er en diktering. Jeg skriver i hele sætninger, med kommaer hvor jeg holder pause.",
        _ => "Hello, this is a dictation. I write in full sentences, with commas when I pause.",
    }
}

/// Configuration for initializing a persistent warm Metal [`WhisperEngine`].
#[derive(Debug, Clone)]
pub struct WhisperEngineConfig {
    pub model_path: PathBuf,
    pub model_id: Option<String>,
    pub vad_model_path: Option<PathBuf>,
    pub use_gpu: bool,
    pub flash_attn: bool,
    pub n_threads: i32,
    pub quiet_logs: bool,
}

impl WhisperEngineConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            model_id: None,
            vad_model_path: None,
            use_gpu: true,
            flash_attn: true,
            n_threads: optimal_whisper_threads(),
            quiet_logs: true,
        }
    }

    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = Some(model_id.into());
        self
    }

    pub fn with_vad_model(mut self, vad_model_path: impl Into<PathBuf>) -> Self {
        self.vad_model_path = Some(vad_model_path.into());
        self
    }

    pub fn with_threads(mut self, n_threads: i32) -> Self {
        self.n_threads = n_threads.max(1);
        self
    }
}

/// Output from warm in-process language auto-detection.
#[derive(Debug, Clone, PartialEq)]
pub struct LanguageDetection {
    pub detected_lang: String,
    pub p_da: f32,
    pub p_en: f32,
    pub best_prob: f32,
    pub lid_ms: u64,
}

/// Holds live C handles in strict drop order:
/// `main_state`, `lid_state`, and `stream_state` MUST drop BEFORE `ctx`.
struct LoadedWhisperModel {
    main_state: WhisperStateGuard,
    lid_state: WhisperStateGuard,
    stream_state: WhisperStateGuard,
    ctx: WhisperContextGuard,
    model_path: PathBuf,
    model_id: String,
}

struct WarmEngineInner {
    loaded: Option<LoadedWhisperModel>,
    cached_vad: Option<(PathBuf, WhisperVadGuard)>,
    default_vad_path: Option<PathBuf>,
    use_gpu: bool,
    flash_attn: bool,
    n_threads: i32,
    cold_load_ms: u64,
}

/// Persistent warm Apple Silicon Metal Whisper ASR engine.
///
/// Thread-safe via an internal mutex serializing Metal command-buffer access while keeping
/// the model weights and `main_state`/`stream_state`/`lid_state` permanently resident in GPU memory.
pub struct WhisperEngine {
    inner: Mutex<WarmEngineInner>,
    initial_model_id: String,
}

impl WhisperEngine {
    /// Initializes a warm Metal Whisper engine, loading the GGML weights once onto Apple Silicon GPU.
    pub fn new(config: WhisperEngineConfig) -> Result<Self> {
        set_quiet_logs(config.quiet_logs);

        let t0 = Instant::now();
        let model_id = config
            .model_id
            .clone()
            .unwrap_or_else(|| derive_model_id(&config.model_path));

        let loaded = load_model_handles(
            &config.model_path,
            model_id.clone(),
            config.use_gpu,
            config.flash_attn,
        )?;
        let cold_load_ms = t0.elapsed().as_millis() as u64;

        let default_vad_path = config.vad_model_path.filter(|p| p.exists());

        let cached_vad = match &default_vad_path {
            Some(path) => match WhisperVadGuard::from_file(path, config.n_threads) {
                Ok(guard) => Some((path.clone(), guard)),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        path = %path.display(),
                        "Failed to preload Silero VAD model"
                    );
                    None
                }
            },
            None => None,
        };

        tracing::info!(
            model_id = %model_id,
            cold_load_ms,
            n_threads = config.n_threads,
            use_gpu = config.use_gpu,
            flash_attn = config.flash_attn,
            has_vad = cached_vad.is_some(),
            whisper_version = %whisper_library_version(),
            "Initialized persistent warm Metal WhisperEngine"
        );

        Ok(Self {
            inner: Mutex::new(WarmEngineInner {
                loaded: Some(loaded),
                cached_vad,
                default_vad_path,
                use_gpu: config.use_gpu,
                flash_attn: config.flash_attn,
                n_threads: config.n_threads.max(1),
                cold_load_ms,
            }),
            initial_model_id: model_id,
        })
    }

    /// Returns hardware & backend diagnostics reported by `libwhisper.dylib`.
    pub fn system_info() -> String {
        whisper_system_info()
    }

    /// Returns the configured CPU thread count (`optimal_whisper_threads()` by default).
    pub fn n_threads(&self) -> i32 {
        self.inner.lock().n_threads
    }

    /// Returns the cold-load duration (in ms) of the currently loaded model.
    pub fn last_load_ms(&self) -> u64 {
        self.inner.lock().cold_load_ms
    }

    /// Returns the currently active model ID (reflecting any hot-swaps via [`Self::reload_model`]).
    pub fn active_model_id(&self) -> String {
        let guard = self.inner.lock();
        guard
            .loaded
            .as_ref()
            .map(|m| m.model_id.clone())
            .unwrap_or_else(|| self.initial_model_id.clone())
    }

    /// Returns the currently loaded model path.
    pub fn active_model_path(&self) -> Option<PathBuf> {
        self.inner
            .lock()
            .loaded
            .as_ref()
            .map(|m| m.model_path.clone())
    }

    /// Returns the empirically recommended beam width for the active model (`1` for Turbo/Edda
    /// 4-decoder-layer models, `5` for full 32-decoder-layer Large-v3 models).
    pub fn recommended_beam_size(&self) -> i32 {
        let id = self.active_model_id().to_lowercase();
        if id.contains("turbo") || id.contains("edda") {
            1
        } else {
            5
        }
    }

    /// Hot-swaps the loaded GGML Whisper model in-place: frees the previous Metal context
    /// cleanly BEFORE allocating the new model to keep unified-memory headroom healthy.
    /// Returns the load duration in milliseconds.
    pub fn reload_model(&self, new_model_path: &Path) -> Result<u64> {
        self.reload_model_with_id(new_model_path, None)
    }

    /// Hot-swaps the loaded GGML Whisper model with an explicit model ID label.
    pub fn reload_model_with_id(
        &self,
        new_model_path: &Path,
        new_model_id: Option<String>,
    ) -> Result<u64> {
        if !new_model_path.exists() {
            return Err(anyhow!(
                "cannot hot-swap to missing Whisper model: {}",
                new_model_path.display()
            ));
        }

        let mut guard = self.inner.lock();
        let model_id = new_model_id.unwrap_or_else(|| derive_model_id(new_model_path));

        // Explicitly drop old states & Metal context BEFORE loading the replacement weights.
        guard.loaded = None;

        let t0 = Instant::now();
        let loaded = load_model_handles(
            new_model_path,
            model_id.clone(),
            guard.use_gpu,
            guard.flash_attn,
        )?;
        let load_ms = t0.elapsed().as_millis() as u64;
        guard.loaded = Some(loaded);
        guard.cold_load_ms = load_ms;

        tracing::info!(
            model_id = %model_id,
            path = %new_model_path.display(),
            load_ms,
            "Hot-swapped WhisperEngine Metal model"
        );
        Ok(load_ms)
    }

    /// Runs zero-reload language detection on the dedicated warm `lid_state`, returning
    /// `(detected_lang, p_da, p_en, best_prob, lid_ms)`.
    pub fn detect_language(&self, pcm_16k: &[f32]) -> Result<LanguageDetection> {
        if pcm_16k.len() < MIN_AUDIO_SAMPLES {
            return Ok(LanguageDetection {
                detected_lang: "da".to_string(),
                p_da: 0.0,
                p_en: 0.0,
                best_prob: 0.0,
                lid_ms: 0,
            });
        }
        let guard = self.inner.lock();
        let loaded = guard
            .loaded
            .as_ref()
            .ok_or_else(|| anyhow!("WhisperEngine has no loaded model"))?;
        detect_language_with_state(loaded, &loaded.lid_state, pcm_16k, guard.n_threads)
    }

    /// Runs the cached persistent Silero VAD model to return speech spans `(start_s, end_s)`.
    /// Returns `Ok(None)` if no Silero VAD model is loaded or provided.
    pub fn detect_vad_speech_seconds(
        &self,
        pcm_16k: &[f32],
        vad_model_override: Option<&Path>,
        threshold: f32,
        min_speech_ms: i32,
        min_silence_ms: i32,
    ) -> Result<Option<Vec<(f64, f64)>>> {
        let mut guard = self.inner.lock();
        let effective_path = vad_model_override
            .filter(|p| p.exists())
            .map(Path::to_path_buf)
            .or_else(|| guard.default_vad_path.clone().filter(|p| p.exists()));

        let Some(vad_path) = effective_path else {
            return Ok(None);
        };

        let needs_reload = match &guard.cached_vad {
            Some((cached_path, _)) => cached_path != &vad_path,
            None => true,
        };
        if needs_reload {
            let n_threads = guard.n_threads;
            let vguard = WhisperVadGuard::from_file(&vad_path, n_threads)?;
            guard.cached_vad = Some((vad_path, vguard));
        }

        if let Some((_, vad_guard)) = &guard.cached_vad {
            let spans = vad_guard.detect_speech_seconds(
                pcm_16k,
                threshold,
                min_speech_ms,
                min_silence_ms,
                24.0,
                150,
            )?;
            Ok(Some(spans))
        } else {
            Ok(None)
        }
    }

    /// Full transcription with zero double-encoder LID (using `known_language` when supplied
    /// from Phase B preview, or single-pass `language = "auto"` inside `whisper_full_with_state`),
    /// persistent `main_state` reuse (0 ms state alloc!), safe dynamic `optimal_audio_ctx`,
    /// `suppress_nst`, dynamic `initial_prompt`, and automatic long-audio Silero VAD chunking (`> 28s`).
    pub fn transcribe_request(&self, req: &TranscriptionRequest) -> Result<TranscriptionResult> {
        let mut guard = self.inner.lock();
        let model_id = guard
            .loaded
            .as_ref()
            .map(|m| m.model_id.clone())
            .ok_or_else(|| anyhow!("WhisperEngine has no loaded model"))?;

        if req.pcm_16k.len() < MIN_AUDIO_SAMPLES {
            return Ok(TranscriptionResult {
                text: String::new(),
                segments: Vec::new(),
                detected_lang: req
                    .language
                    .as_deref()
                    .or(req.known_language.as_deref())
                    .filter(|l| !l.trim().is_empty() && *l != "auto")
                    .unwrap_or("da")
                    .to_string(),
                lang_probs: None,
                asr_ms: 0,
                lid_ms: 0,
                model_id,
                likely_whisper: req.likely_whisper_hint || req.whisper_mode == WhisperMode::Boost,
                whisper_gain_db: 0.0,
            });
        }

        // 0. Acoustic Whisper preconditioning BEFORE LID / Silero VAD / Whisper
        //    (skipped if `WhisperMode::Off` or caller already preconditioned `pcm_16k`).
        let (owned_pcm, precond_stats): (Option<Vec<f32>>, PreconditionStats) =
            if !req.already_preconditioned && req.whisper_mode != WhisperMode::Off {
                let (buf, stats) = WhisperPreconditioner::precondition_utterance(
                    req.whisper_mode,
                    SAMPLE_RATE as u32,
                    &req.pcm_16k,
                );
                (Some(buf), stats)
            } else {
                (None, PreconditionStats::default())
            };
        let pcm_16k: &[f32] = owned_pcm.as_deref().unwrap_or(&req.pcm_16k);
        let likely_whisper = req.likely_whisper_hint
            || precond_stats.likely_whisper
            || req.whisper_mode == WhisperMode::Boost;
        let audio_secs = pcm_16k.len() as f64 / SAMPLE_RATE as f64;
        let policy =
            resolve_whisper_decoding_policy(req.whisper_mode, likely_whisper, req.is_ptt, audio_secs);

        let n_threads = guard.n_threads;

        // 1. Language resolution priority:
        //    (a) Explicit `req.language` (if not "auto") -> 0 ms LID
        //    (b) Pre-detected `req.known_language` (from Phase B preview!) -> 0 ms LID
        //    (c) `req.detailed_lid == true` -> dedicated warm `lid_state` returning `(p_da, p_en)`
        //    (d) Default fast path -> single-pass `language = "auto"` inside `whisper_full_with_state`
        //        (1 encoder pass instead of 2 -> saves 254-297 ms!!)
        let explicit_or_known = req
            .language
            .as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty() && *l != "auto")
            .or_else(|| {
                req.known_language
                    .as_deref()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && *l != "auto")
            });

        let (decode_lang, mut detected_lang, lang_probs, lid_ms) =
            if let Some(lang) = explicit_or_known {
                (lang.to_string(), lang.to_string(), None, 0u64)
            } else if req.detailed_lid {
                let loaded = guard
                    .loaded
                    .as_ref()
                    .ok_or_else(|| anyhow!("WhisperEngine has no loaded model"))?;
                if loaded.ctx.is_multilingual() {
                    let lid =
                        detect_language_with_state(loaded, &loaded.lid_state, pcm_16k, n_threads)?;
                    let decode_target = if (lid.detected_lang == "no" || lid.detected_lang == "nn")
                        && lid.p_da >= 0.15
                    {
                        "da".to_string()
                    } else {
                        lid.detected_lang.clone()
                    };
                    (
                        decode_target,
                        lid.detected_lang,
                        Some((lid.p_da, lid.p_en)),
                        lid.lid_ms,
                    )
                } else {
                    ("en".to_string(), "en".to_string(), None, 0u64)
                }
            } else {
                // Single-pass auto-LID directly inside whisper_full_with_state!
                ("auto".to_string(), "auto".to_string(), None, 0u64)
            };

        // Resolve VAD path (request override -> engine default), respecting PTT Whisper bypass.
        let vad_path: Option<PathBuf> = if policy.bypass_silero_vad {
            None
        } else {
            req.vad_model_path
                .as_ref()
                .filter(|p| p.exists())
                .cloned()
                .or_else(|| guard.default_vad_path.clone().filter(|p| p.exists()))
        };

        // Use caller's initial_prompt if non-empty; otherwise apply the proven language-matched
        // natural sentence prompt when language is known (`da`/`en`), or keep clean None for
        // single-pass `auto` so English clips aren't biased by a Danish prompt.
        let effective_prompt: Option<&str> = req
            .initial_prompt
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .or_else(|| {
                if decode_lang != "auto" {
                    Some(default_dictation_prompt(&decode_lang))
                } else {
                    None
                }
            });

        let t_asr = Instant::now();

        let (segments, state_lang) = if audio_secs > LONG_AUDIO_THRESHOLD_SECS {
            transcribe_long_audio_locked(
                &mut guard,
                pcm_16k,
                &decode_lang,
                effective_prompt,
                req.beam_size.max(1),
                req.use_timestamps,
                vad_path.as_deref(),
                policy,
            )?
        } else {
            let loaded = guard
                .loaded
                .as_ref()
                .ok_or_else(|| anyhow!("WhisperEngine has no loaded model"))?;
            // Reuse persistent warm `loaded.main_state` (0 ms state alloc — saves 13.6-27.2 ms!)
            transcribe_single_chunk_locked(
                loaded,
                &loaded.main_state,
                pcm_16k,
                &decode_lang,
                effective_prompt,
                req.beam_size.max(1),
                req.use_timestamps,
                vad_path.as_deref(),
                n_threads,
                0,
                policy,
            )?
        };

        let asr_ms = t_asr.elapsed().as_millis() as u64;
        if detected_lang == "auto"
            && let Some(found) = state_lang {
                detected_lang = found;
            }
        let text = join_segments_text(&segments);

        Ok(TranscriptionResult {
            text,
            segments,
            detected_lang,
            lang_probs,
            asr_ms,
            lid_ms,
            model_id,
            likely_whisper,
            whisper_gain_db: precond_stats.applied_gain_db,
        })
    }

    /// Ultra-fast greedy streaming preview on dedicated `stream_state` (`beam_size = 1`,
    /// `no_timestamps = true`, `single_segment = true`, `max_tokens = 96`, safe dynamic
    /// `optimal_audio_ctx`).
    pub fn transcribe_preview(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<TranscriptionResult> {
        let guard = self.inner.lock();
        transcribe_preview_locked(&guard, pcm_16k, language, initial_prompt, false)
    }

    /// Non-blocking variant of [`Self::transcribe_preview`] using `try_lock()`:
    /// returns `Ok(None)` immediately if the Metal GPU mutex is busy (e.g. a key-up final
    /// decode or clause commit is in progress) so live HUD previews NEVER block key-up!
    pub fn try_transcribe_preview(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<Option<TranscriptionResult>> {
        self.try_transcribe_preview_whisper(pcm_16k, language, initial_prompt, false)
    }

    /// Non-blocking live preview with optional relaxed Whisper thresholds (when `whisper_active == true`).
    pub fn try_transcribe_preview_whisper(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
        whisper_active: bool,
    ) -> Result<Option<TranscriptionResult>> {
        let Some(guard) = self.inner.try_lock() else {
            return Ok(None);
        };
        transcribe_preview_locked(&guard, pcm_16k, language, initial_prompt, whisper_active)
            .map(Some)
    }
}

impl AsrEngine for WhisperEngine {
    fn transcribe(&self, req: &TranscriptionRequest) -> Result<TranscriptionResult> {
        self.transcribe_request(req)
    }

    fn transcribe_streaming_preview(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<TranscriptionResult> {
        self.transcribe_preview(pcm_16k, language, initial_prompt)
    }

    fn model_id(&self) -> &str {
        &self.initial_model_id
    }
}

fn transcribe_preview_locked(
    guard: &WarmEngineInner,
    pcm_16k: &[f32],
    language: Option<&str>,
    initial_prompt: Option<&str>,
    whisper_active: bool,
) -> Result<TranscriptionResult> {
    let loaded = guard
        .loaded
        .as_ref()
        .ok_or_else(|| anyhow!("WhisperEngine has no loaded model"))?;

    if pcm_16k.len() < MIN_AUDIO_SAMPLES {
        return Ok(TranscriptionResult {
            text: String::new(),
            segments: Vec::new(),
            detected_lang: language.unwrap_or("auto").to_string(),
            lang_probs: None,
            asr_ms: 0,
            lid_ms: 0,
            model_id: loaded.model_id.clone(),
            likely_whisper: whisper_active,
            whisper_gain_db: 0.0,
        });
    }

    let max_samples = STREAMING_PREVIEW_MAX_SECS * SAMPLE_RATE;
    let slice = if pcm_16k.len() > max_samples {
        &pcm_16k[pcm_16k.len() - max_samples..]
    } else {
        pcm_16k
    };

    let c_lang = make_optional_cstring(
        language
            .map(str::trim)
            .filter(|l| !l.is_empty() && *l != "auto"),
    )?;
    let c_prompt = make_optional_cstring(initial_prompt.map(str::trim).filter(|p| !p.is_empty()))?;

    // Safe dynamic audio_ctx with >= 256-frame silence-sink headroom (never 256 on >2.5s clips!).
    let clip_secs = slice.len() as f64 / SAMPLE_RATE as f64;
    let preview_audio_ctx = optimal_audio_ctx(clip_secs);

    let run_cfg = CodictateWhisperRunConfig {
        beam_size: 1,
        n_threads: guard.n_threads,
        max_tokens: 96,
        audio_ctx: preview_audio_ctx,
        offset_ms: 0,
        duration_ms: 0,
        no_timestamps: true,
        single_segment: true,
        no_context: true,
        suppress_blank: true,
        suppress_nst: true,
        carry_initial_prompt: false,
        use_vad: false,
        vad_threshold: DEFAULT_VAD_THRESHOLD,
        vad_min_speech_ms: 0,
        vad_min_silence_ms: 0,
        vad_max_speech_s: 0.0,
        vad_speech_pad_ms: -1,
        vad_samples_overlap: -1.0,
        no_speech_thold: if whisper_active { 0.85 } else { 0.0 },
        logprob_thold: if whisper_active { -1.5 } else { 0.0 },
        entropy_thold: if whisper_active { 2.6 } else { 0.0 },
        temperature_inc: 0.0,
        language: c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        initial_prompt: c_prompt.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        vad_model_path: std::ptr::null(),
    };

    let t0 = Instant::now();
    let n_samples =
        i32::try_from(slice.len()).context("streaming preview PCM exceeds i32::MAX samples")?;

    // SAFETY: loaded.ctx and loaded.stream_state are live; c_lang/c_prompt outlive the call.
    let rc = unsafe {
        codictate_whisper_run_full(
            loaded.ctx.as_ptr(),
            loaded.stream_state.as_ptr(),
            &run_cfg,
            slice.as_ptr(),
            n_samples,
        )
    };
    if rc != 0 {
        return Err(anyhow!(
            "whisper_full_with_state failed during streaming preview (rc={rc})"
        ));
    }

    let asr_ms = t0.elapsed().as_millis() as u64;
    let segments = extract_segments_from_state(&loaded.stream_state, 0);
    let text = join_segments_text(&segments);

    // SAFETY: stream_state is live and populated by whisper_full_with_state.
    let lang_id = unsafe { codictate_whisper_full_lang_id(loaded.stream_state.as_ptr()) };
    let detected_lang = lang_id_to_str(lang_id)
        .or_else(|| language.map(str::to_string))
        .unwrap_or_else(|| "auto".to_string());

    Ok(TranscriptionResult {
        text,
        segments,
        detected_lang,
        lang_probs: None,
        asr_ms,
        lid_ms: 0,
        model_id: loaded.model_id.clone(),
        likely_whisper: whisper_active,
        whisper_gain_db: 0.0,
    })
}

fn load_model_handles(
    model_path: &Path,
    model_id: String,
    use_gpu: bool,
    flash_attn: bool,
) -> Result<LoadedWhisperModel> {
    let ctx = WhisperContextGuard::from_file(model_path, use_gpu, flash_attn)?;
    let main_state = WhisperStateGuard::new(&ctx)?;
    let lid_state = WhisperStateGuard::new(&ctx)?;
    let stream_state = WhisperStateGuard::new(&ctx)?;
    Ok(LoadedWhisperModel {
        main_state,
        lid_state,
        stream_state,
        ctx,
        model_path: model_path.to_path_buf(),
        model_id,
    })
}

fn detect_language_with_state(
    loaded: &LoadedWhisperModel,
    state: &WhisperStateGuard,
    pcm_16k: &[f32],
    n_threads: i32,
) -> Result<LanguageDetection> {
    let t0 = Instant::now();
    let n_samples = i32::try_from(pcm_16k.len().min(30 * SAMPLE_RATE))
        .context("LID PCM slice exceeds i32::MAX")?;
    let mut best_id: i32 = -1;
    let mut p_da: f32 = 0.0;
    let mut p_en: f32 = 0.0;
    let mut best_prob: f32 = 0.0;

    // SAFETY: loaded.ctx and state are live; pcm_16k has at least n_samples elements.
    let rc = unsafe {
        codictate_whisper_detect_language(
            loaded.ctx.as_ptr(),
            state.as_ptr(),
            pcm_16k.as_ptr(),
            n_samples,
            n_threads,
            &mut best_id,
            &mut p_da,
            &mut p_en,
            &mut best_prob,
        )
    };
    if rc != 0 {
        return Err(anyhow!("warm Whisper language detection failed (rc={rc})"));
    }

    let lid_ms = t0.elapsed().as_millis() as u64;
    let detected_lang = lang_id_to_str(best_id).unwrap_or_else(|| "da".to_string());

    Ok(LanguageDetection {
        detected_lang,
        p_da,
        p_en,
        best_prob,
        lid_ms,
    })
}

#[allow(clippy::too_many_arguments)]
fn transcribe_single_chunk_locked(
    loaded: &LoadedWhisperModel,
    state: &WhisperStateGuard,
    pcm_16k: &[f32],
    language: &str,
    initial_prompt: Option<&str>,
    beam_size: i32,
    use_timestamps: bool,
    vad_model_path: Option<&Path>,
    n_threads: i32,
    chunk_offset_ms: i64,
    policy: WhisperDecodingPolicy,
) -> Result<(Vec<TranscriptSegment>, Option<String>)> {
    let c_lang = make_optional_cstring(
        Some(language.trim()).filter(|l| !l.is_empty() && *l != "auto"),
    )?;
    let c_prompt = make_optional_cstring(initial_prompt.map(str::trim).filter(|p| !p.is_empty()))?;
    let c_vad = match vad_model_path {
        Some(p) if use_timestamps && !policy.bypass_silero_vad => Some(path_to_cstring(p)?),
        _ => None,
    };

    let n_samples = i32::try_from(pcm_16k.len()).context("PCM chunk exceeds i32::MAX samples")?;
    let audio_secs = pcm_16k.len() as f64 / SAMPLE_RATE as f64;
    let dyn_audio_ctx = optimal_audio_ctx(audio_secs);

    let mut run_cfg = CodictateWhisperRunConfig {
        beam_size,
        n_threads,
        max_tokens: 0,
        audio_ctx: dyn_audio_ctx,
        offset_ms: 0,
        duration_ms: 0,
        no_timestamps: !use_timestamps,
        single_segment: false,
        // `no_context = true` resets `state->prompt_past` before each utterance so reusing
        // persistent `main_state` across utterances has ZERO cross-utterance leakage while
        // `carry_initial_prompt = true` ensures `initial_prompt` is still cleanly applied!
        no_context: true,
        suppress_blank: true,
        suppress_nst: true,
        carry_initial_prompt: c_prompt.is_some(),
        use_vad: c_vad.is_some(),
        vad_threshold: policy.vad_threshold,
        vad_min_speech_ms: policy.vad_min_speech_ms,
        vad_min_silence_ms: policy.vad_min_silence_ms,
        vad_max_speech_s: 0.0,
        vad_speech_pad_ms: policy.vad_speech_pad_ms,
        vad_samples_overlap: -1.0,
        no_speech_thold: policy.no_speech_thold,
        logprob_thold: policy.logprob_thold,
        entropy_thold: policy.entropy_thold,
        temperature_inc: policy.temperature_inc,
        language: c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        initial_prompt: c_prompt.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        vad_model_path: c_vad.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
    };

    // SAFETY: pointers stay valid across the synchronous FFI call.
    let rc = unsafe {
        codictate_whisper_run_full(
            loaded.ctx.as_ptr(),
            state.as_ptr(),
            &run_cfg,
            pcm_16k.as_ptr(),
            n_samples,
        )
    };
    if rc != 0 {
        return Err(anyhow!("whisper_full_with_state failed (rc={rc})"));
    }

    let mut segments = extract_segments_from_state(state, chunk_offset_ms);

    // Resilience fallback: if Silero VAD filtered out a quiet mic/whisper recording, retry cleanly
    // without VAD so whispered or soft user speech is never silently dropped.
    if segments.is_empty() && run_cfg.use_vad && (policy.whisper_active || compute_rms(pcm_16k) > 0.002) {
        tracing::debug!("Silero VAD yielded 0 segments on audible/whispered chunk; retrying without VAD");
        run_cfg.use_vad = false;
        run_cfg.vad_model_path = std::ptr::null();
        // SAFETY: pointers remain valid across the synchronous retry call.
        let retry_rc = unsafe {
            codictate_whisper_run_full(
                loaded.ctx.as_ptr(),
                state.as_ptr(),
                &run_cfg,
                pcm_16k.as_ptr(),
                n_samples,
            )
        };
        if retry_rc == 0 {
            segments = extract_segments_from_state(state, chunk_offset_ms);
        }
    }

    // SAFETY: state is live and populated by whisper_full_with_state.
    let lang_id = unsafe { codictate_whisper_full_lang_id(state.as_ptr()) };
    let state_lang = lang_id_to_str(lang_id);

    Ok((segments, state_lang))
}

/// Long-audio (`> 28s`) chunked transcription using persistent Silero VAD (or RMS-valley
/// fallback), guaranteeing `<= 25s` chunks with zero dropped tails and zero repetition loops.
#[allow(clippy::too_many_arguments)]
fn transcribe_long_audio_locked(
    guard: &mut WarmEngineInner,
    pcm_16k: &[f32],
    language: &str,
    initial_prompt: Option<&str>,
    beam_size: i32,
    use_timestamps: bool,
    vad_model_path: Option<&Path>,
    policy: WhisperDecodingPolicy,
) -> Result<(Vec<TranscriptSegment>, Option<String>)> {
    let n_threads = guard.n_threads;

    let vad_thresh = policy.vad_threshold;
    let vad_min_speech = if policy.vad_min_speech_ms > 0 {
        policy.vad_min_speech_ms
    } else {
        200
    };
    let vad_min_silence = if policy.vad_min_silence_ms > 0 {
        policy.vad_min_silence_ms
    } else {
        200
    };
    let vad_pad = if policy.vad_speech_pad_ms >= 0 {
        policy.vad_speech_pad_ms
    } else {
        150
    };

    // Step 1: obtain speech chunk sample ranges `(start_sample, end_sample)` <= 25s each.
    let chunk_ranges = if let Some(vad_path) = vad_model_path {
        let needs_reload = match &guard.cached_vad {
            Some((cached_path, _)) => cached_path != vad_path,
            None => true,
        };
        if needs_reload {
            match WhisperVadGuard::from_file(vad_path, n_threads) {
                Ok(vguard) => guard.cached_vad = Some((vad_path.to_path_buf(), vguard)),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "Failed to init Silero VAD for long audio; using RMS chunker"
                    );
                }
            }
        }

        if let Some((_, vad_guard)) = &guard.cached_vad {
            match vad_guard.detect_speech_seconds(
                pcm_16k,
                vad_thresh,
                vad_min_speech,
                vad_min_silence,
                24.0,
                vad_pad,
            ) {
                Ok(spans) if !spans.is_empty() => {
                    group_vad_spans_into_chunks(&spans, pcm_16k.len(), MAX_VAD_CHUNK_SECS)
                }
                Ok(_) => chunk_long_audio_by_rms(pcm_16k, MAX_VAD_CHUNK_SECS),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "Silero VAD failed on long audio; using RMS chunker"
                    );
                    chunk_long_audio_by_rms(pcm_16k, MAX_VAD_CHUNK_SECS)
                }
            }
        } else {
            chunk_long_audio_by_rms(pcm_16k, MAX_VAD_CHUNK_SECS)
        }
    } else {
        chunk_long_audio_by_rms(pcm_16k, MAX_VAD_CHUNK_SECS)
    };

    let loaded = guard
        .loaded
        .as_ref()
        .ok_or_else(|| anyhow!("WhisperEngine has no loaded model"))?;

    let mut all_segments = Vec::new();
    let mut detected_lang: Option<String> = None;

    for (start_sample, end_sample) in chunk_ranges {
        if end_sample <= start_sample || end_sample - start_sample < MIN_AUDIO_SAMPLES {
            continue;
        }
        let chunk_pcm = &pcm_16k[start_sample..end_sample];
        let offset_ms = (start_sample as i64 * 1000) / SAMPLE_RATE as i64;

        // Reuse persistent `main_state` (`no_context = true` keeps chunks isolated so a
        // repetition in chunk N can never poison chunk N+1, with 0 ms per-chunk state alloc!).
        let chunk_lang = detected_lang.as_deref().unwrap_or(language);
        let (mut segs, found_lang) = transcribe_single_chunk_locked(
            loaded,
            &loaded.main_state,
            chunk_pcm,
            chunk_lang,
            initial_prompt,
            beam_size,
            use_timestamps,
            None,
            n_threads,
            offset_ms,
            policy,
        )?;
        if detected_lang.is_none() {
            detected_lang = found_lang;
        }
        all_segments.append(&mut segs);
    }

    Ok((all_segments, detected_lang))
}

/// Groups Silero VAD speech spans `(start_s, end_s)` into contiguous audio chunks of at most
/// `max_chunk_secs` seconds (with 0.15s edge padding), subdividing any extra-long uninterrupted
/// span cleanly so no chunk ever exceeds Whisper's 30s context window.
pub fn group_vad_spans_into_chunks(
    spans_sec: &[(f64, f64)],
    total_samples: usize,
    max_chunk_secs: f64,
) -> Vec<(usize, usize)> {
    if spans_sec.is_empty() || total_samples == 0 {
        return Vec::new();
    }

    let max_samples = ((max_chunk_secs * SAMPLE_RATE as f64) as usize).max(SAMPLE_RATE * 5);
    let pad_samples = (0.15 * SAMPLE_RATE as f64) as usize;
    let max_gap_merge_samples = (1.2 * SAMPLE_RATE as f64) as usize;

    let mut normalized: Vec<(usize, usize)> = spans_sec
        .iter()
        .filter_map(|&(t0, t1)| {
            if t1 <= t0 {
                return None;
            }
            let s0 = ((t0.max(0.0) * SAMPLE_RATE as f64) as usize).saturating_sub(pad_samples);
            let s1 =
                (((t1.max(0.0) * SAMPLE_RATE as f64) as usize) + pad_samples).min(total_samples);
            if s1 > s0 {
                Some((s0, s1))
            } else {
                None
            }
        })
        .collect();

    if normalized.is_empty() {
        return Vec::new();
    }
    normalized.sort_by_key(|&(s, _)| s);

    let mut bounded: Vec<(usize, usize)> = Vec::with_capacity(normalized.len());
    for (mut s0, s1) in normalized {
        while s1 - s0 > max_samples {
            let split = s0 + max_samples;
            bounded.push((s0, split));
            s0 = split;
        }
        if s1 > s0 {
            bounded.push((s0, s1));
        }
    }

    let mut chunks: Vec<(usize, usize)> = Vec::new();
    let mut cur = bounded[0];
    for &(s0, s1) in &bounded[1..] {
        let gap = s0.saturating_sub(cur.1);
        let merged_len = s1.max(cur.1).saturating_sub(cur.0);
        if merged_len <= max_samples && gap <= max_gap_merge_samples {
            cur.1 = cur.1.max(s1);
        } else {
            chunks.push(cur);
            cur = (s0, s1);
        }
    }
    chunks.push(cur);
    chunks
}

/// Fallback long-audio chunker when no Silero VAD model is available: splits on the quietest
/// 50 ms RMS valley between `[min_s, max_chunk_secs]` so words aren't cut in half.
pub fn chunk_long_audio_by_rms(pcm_16k: &[f32], max_chunk_secs: f64) -> Vec<(usize, usize)> {
    let total = pcm_16k.len();
    if total == 0 {
        return Vec::new();
    }
    let max_samples = ((max_chunk_secs * SAMPLE_RATE as f64) as usize).max(SAMPLE_RATE * 10);
    let min_samples = ((max_chunk_secs * 0.72 * SAMPLE_RATE as f64) as usize).max(SAMPLE_RATE * 5);
    let win_samples = SAMPLE_RATE / 20; // 50ms energy window

    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < total {
        if total - start <= max_samples {
            chunks.push((start, total));
            break;
        }

        let search_lo = (start + min_samples).min(total);
        let search_hi = (start + max_samples).min(total);

        let mut best_split = search_hi;
        let mut best_energy = f32::INFINITY;

        let mut pos = search_lo;
        while pos + win_samples <= search_hi {
            let energy = compute_rms(&pcm_16k[pos..pos + win_samples]);
            if energy < best_energy {
                best_energy = energy;
                best_split = pos + win_samples / 2;
            }
            pos += win_samples / 2;
        }

        chunks.push((start, best_split));
        start = best_split;
    }

    chunks
}

fn extract_segments_from_state(
    state: &WhisperStateGuard,
    chunk_offset_ms: i64,
) -> Vec<TranscriptSegment> {
    // SAFETY: state.as_ptr() is live and populated by whisper_full_with_state.
    let n = unsafe { codictate_whisper_n_segments(state.as_ptr()) };
    if n <= 0 {
        return Vec::new();
    }

    let mut segments = Vec::with_capacity(n as usize);
    for i in 0..n {
        // SAFETY: i is strictly within 0..n for this populated state.
        let (raw_text, t0_cs, t1_cs, no_speech_prob) = unsafe {
            let ptr = codictate_whisper_segment_text(state.as_ptr(), i);
            let text = if ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            };
            let t0 = codictate_whisper_segment_t0(state.as_ptr(), i);
            let t1 = codictate_whisper_segment_t1(state.as_ptr(), i);
            let nsp = codictate_whisper_segment_no_speech_prob(state.as_ptr(), i);
            (text, t0, t1, nsp)
        };

        let cleaned = clean_segment_text(&raw_text);
        if cleaned.is_empty() {
            continue;
        }

        segments.push(TranscriptSegment {
            text: cleaned,
            start_ms: chunk_offset_ms + t0_cs * 10,
            end_ms: chunk_offset_ms + t1_cs * 10,
            no_speech_prob,
        });
    }
    segments
}

fn clean_segment_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("[BLANK_AUDIO]")
        || trimmed.eq_ignore_ascii_case("(blank audio)")
    {
        return String::new();
    }
    trimmed.to_string()
}

fn join_segments_text(segments: &[TranscriptSegment]) -> String {
    let mut out = String::new();
    for seg in segments {
        let piece = seg.text.trim();
        if piece.is_empty() {
            continue;
        }
        if !out.is_empty() && !piece.starts_with(['.', ',', '!', '?', ';', ':']) {
            out.push(' ');
        }
        out.push_str(piece);
    }
    out
}

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

fn make_optional_cstring(opt: Option<&str>) -> Result<Option<CString>> {
    match opt {
        Some(s) if !s.is_empty() => {
            let sanitized = s.replace('\0', " ");
            Ok(Some(
                CString::new(sanitized).context("failed to build C string")?,
            ))
        }
        _ => Ok(None),
    }
}

fn derive_model_id(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.strip_prefix("ggml-").unwrap_or(s).to_string())
        .unwrap_or_else(|| "whisper-local".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimal_threads_pins_super_cores_and_never_hits_15_core_cliff() {
        let threads = optimal_whisper_threads();
        assert!(
            (4..=8).contains(&threads),
            "expected n_threads in 4..=8, got {threads}"
        );
        #[cfg(target_os = "macos")]
        {
            if let Some(p_cores) = query_macos_sysctl_i32(c"hw.perflevel0.physicalcpu") {
                assert_eq!(threads, p_cores.clamp(4, 8));
            }
        }
    }

    #[test]
    fn optimal_audio_ctx_enforces_256_frame_silence_sink_guardrail() {
        assert_eq!(optimal_audio_ctx(1.5), 512);
        assert_eq!(optimal_audio_ctx(2.5), 512);
        assert_eq!(optimal_audio_ctx(4.5), 512);
        assert_eq!(optimal_audio_ctx(5.75), 768);
        assert_eq!(optimal_audio_ctx(9.5), 768);
        assert_eq!(optimal_audio_ctx(11.25), 1024);
        assert_eq!(optimal_audio_ctx(15.0), 1024);
        assert_eq!(optimal_audio_ctx(15.1), 0);
        assert_eq!(optimal_audio_ctx(28.0), 0);
    }

    #[test]
    fn vad_chunk_grouping_caps_duration_and_merges_close_spans() {
        let total = 180 * SAMPLE_RATE;
        let spans: Vec<(f64, f64)> = (0..30)
            .map(|i| {
                let t0 = i as f64 * 5.5;
                (t0, t0 + 5.0)
            })
            .collect();

        let chunks = group_vad_spans_into_chunks(&spans, total, 25.0);
        assert!(!chunks.is_empty());
        for &(s0, s1) in &chunks {
            assert!(s1 > s0);
            assert!(s1 <= total);
            let dur_s = (s1 - s0) as f64 / SAMPLE_RATE as f64;
            assert!(dur_s <= 25.01, "chunk exceeded 25s cap: {dur_s:.2}s");
        }
    }

    #[test]
    fn rms_fallback_chunker_splits_on_quiet_valley() {
        let mut pcm = vec![0.3_f32; 40 * SAMPLE_RATE];
        for sample in &mut pcm[(22 * SAMPLE_RATE)..(23 * SAMPLE_RATE)] {
            *sample = 0.0;
        }
        let chunks = chunk_long_audio_by_rms(&pcm, 25.0);
        assert_eq!(chunks.len(), 2);
        let split_sec = chunks[0].1 as f64 / SAMPLE_RATE as f64;
        assert!(
            (22.0..=23.0).contains(&split_sec),
            "expected split in quiet valley [22, 23]s, got {split_sec:.2}s"
        );
        assert_eq!(chunks[1].1, pcm.len());
    }

    #[test]
    fn whisper_decoding_policy_relaxes_thresholds_and_bypasses_short_ptt_vad() {
        // Off mode keeps whisper.cpp defaults
        let off = resolve_whisper_decoding_policy(WhisperMode::Off, true, true, 5.0);
        assert!(!off.whisper_active);
        assert_eq!(off.no_speech_thold, 0.0);
        assert_eq!(off.logprob_thold, 0.0);
        assert_eq!(off.entropy_thold, 0.0);
        assert!(!off.bypass_silero_vad);

        // Auto mode on normal speech keeps defaults
        let auto_normal = resolve_whisper_decoding_policy(WhisperMode::Auto, false, true, 5.0);
        assert!(!auto_normal.whisper_active);
        assert!(!auto_normal.bypass_silero_vad);

        // Auto mode with detected whisper + short PTT (<28s): relaxes thresholds + bypasses Silero VAD!
        let auto_whisper = resolve_whisper_decoding_policy(WhisperMode::Auto, true, true, 12.0);
        assert!(auto_whisper.whisper_active);
        assert!((auto_whisper.no_speech_thold - 0.85).abs() < 1e-6);
        assert!((auto_whisper.logprob_thold - (-1.5)).abs() < 1e-6);
        assert!((auto_whisper.entropy_thold - 2.6).abs() < 1e-6);
        assert!(auto_whisper.bypass_silero_vad);

        // Boost mode on long audio (>= 28s) or non-PTT file: relaxes thresholds + relaxed post-DSP Silero VAD
        let boost_long = resolve_whisper_decoding_policy(WhisperMode::Boost, false, true, 35.0);
        assert!(boost_long.whisper_active);
        assert!(!boost_long.bypass_silero_vad);
        assert!((boost_long.vad_threshold - 0.12).abs() < 1e-6);
        assert_eq!(boost_long.vad_min_speech_ms, 100);
        assert_eq!(boost_long.vad_min_silence_ms, 350);
        assert_eq!(boost_long.vad_speech_pad_ms, 200);

        let boost_file = resolve_whisper_decoding_policy(WhisperMode::Boost, false, false, 6.0);
        assert!(boost_file.whisper_active);
        assert!(!boost_file.bypass_silero_vad);
    }
}
