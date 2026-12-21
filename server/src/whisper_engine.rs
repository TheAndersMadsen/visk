//! Persistent, warm Whisper engine (CPU, or the GPU backend whisper.cpp was built with).
//! Keeps the model weights and `main_state`/`stream_state` loaded. Live previews use a reduced
//! `audio_ctx` for speed; final transcripts use the full 30 s context by default, because the
//! fine-tuned models were trained on full windows and lose accuracy on cropped ones.

use std::ffi::{CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::audio::compute_rms;
use crate::ffi::{
    codictate_whisper_full_lang_id, codictate_whisper_n_segments, codictate_whisper_run_full,
    codictate_whisper_segment_no_speech_prob, codictate_whisper_segment_t0,
    codictate_whisper_segment_t1, codictate_whisper_segment_text, lang_id_to_str, path_to_cstring,
    set_quiet_logs, whisper_library_version, whisper_system_info, CodictateWhisperRunConfig,
    WhisperContextGuard, WhisperStateGuard, WhisperVadGuard,
};

pub const SAMPLE_RATE: usize = 16_000;
const LONG_AUDIO_THRESHOLD_SECS: f64 = 28.0;
const MAX_VAD_CHUNK_SECS: f64 = 25.0;
pub const DEFAULT_VAD_THRESHOLD: f32 = 0.25;
pub const WHISPER_NO_SPEECH_THOLD: f32 = 0.85;
pub const WHISPER_LOGPROB_THOLD: f32 = -1.5;
pub const WHISPER_VAD_THRESHOLD: f32 = 0.12;
pub const WHISPER_VAD_MIN_SPEECH_MS: i32 = 100;
pub const WHISPER_VAD_MIN_SILENCE_MS: i32 = 350;
pub const WHISPER_VAD_SPEECH_PAD_MS: i32 = 200;
const STREAMING_PREVIEW_MAX_SECS: usize = 8;
const MIN_AUDIO_SAMPLES: usize = 800; // 50ms at 16kHz

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub text: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub no_speech_prob: f32,
}

#[derive(Debug, Clone)]
pub struct TranscriptionRequest {
    pub pcm_16k: Vec<f32>,
    pub language: Option<String>,
    pub known_language: Option<String>,
    pub initial_prompt: Option<String>,
    pub use_timestamps: bool,
    pub beam_size: i32,
    pub use_vad: bool,
    pub whisper_mode: bool,
    pub no_speech_thold: f32,
    pub logprob_thold: f32,
    pub entropy_thold: f32,
    pub temperature_inc: f32,
    pub vad_threshold: f32,
    pub vad_min_speech_ms: i32,
    pub vad_min_silence_ms: i32,
    pub vad_speech_pad_ms: i32,
}

impl Default for TranscriptionRequest {
    fn default() -> Self {
        Self {
            pcm_16k: Vec::new(),
            language: None,
            known_language: None,
            initial_prompt: None,
            use_timestamps: true,
            beam_size: 1,
            use_vad: false,
            whisper_mode: false,
            no_speech_thold: 0.0,
            logprob_thold: 0.0,
            entropy_thold: 0.0,
            temperature_inc: 0.0,
            vad_threshold: DEFAULT_VAD_THRESHOLD,
            vad_min_speech_ms: 0,
            vad_min_silence_ms: 0,
            vad_speech_pad_ms: -1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResult {
    pub text: String,
    pub segments: Vec<TranscriptSegment>,
    pub detected_lang: String,
    pub asr_ms: u64,
    pub audio_ctx: i32,
    pub model_id: String,
}

/// Safe dynamic `audio_ctx` sizing guaranteeing `>= 256` encoder frames (`+5.12s`) of
/// silence-sink headroom beyond speech duration (zero repetition loops, identical Danglish):
/// - `<= 4.5s`  -> `512`  (`10.24s` capacity)
/// - `<= 9.5s`  -> `768`  (`15.36s` capacity)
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

pub fn default_dictation_prompt(lang: &str) -> &'static str {
    match lang.trim().to_lowercase().as_str() {
        "da" => "Hej, dette er en diktering. Jeg skriver i hele sætninger, med kommaer hvor jeg holder pause.",
        _ => "Hello, this is a dictation. I write in full sentences, with commas when I pause.",
    }
}

#[derive(Debug, Clone)]
pub struct WhisperEngineConfig {
    pub model_path: PathBuf,
    pub vad_model_path: Option<PathBuf>,
    pub use_gpu: bool,
    /// Decode final transcripts with the full encoder context (`audio_ctx = 0`).
    pub full_final_audio_ctx: bool,
    pub flash_attn: bool,
    pub n_threads: i32,
    pub quiet_logs: bool,
}

struct LoadedWhisperModel {
    main_state: WhisperStateGuard,
    stream_state: WhisperStateGuard,
    ctx: WhisperContextGuard,
    model_path: PathBuf,
    model_file: String,
    model_id: String,
}

struct WarmEngineInner {
    loaded: Option<LoadedWhisperModel>,
    cached_vad: Option<(PathBuf, WhisperVadGuard)>,
    default_vad_path: Option<PathBuf>,
    use_gpu: bool,
    full_final_audio_ctx: bool,
    flash_attn: bool,
    n_threads: i32,
    cold_load_ms: u64,
}

pub struct WhisperEngine {
    inner: Mutex<WarmEngineInner>,
}

impl WhisperEngine {
    pub fn new(config: WhisperEngineConfig) -> Result<Self> {
        set_quiet_logs(config.quiet_logs);

        let t0 = Instant::now();
        let (loaded, use_gpu) = load_model_handles(&config.model_path, config.use_gpu, config.flash_attn)?;
        let cold_load_ms = t0.elapsed().as_millis() as u64;

        let default_vad_path = config.vad_model_path.filter(|p| p.exists());
        let cached_vad = match &default_vad_path {
            Some(path) => match WhisperVadGuard::from_file(path, config.n_threads.min(4)) {
                Ok(guard) => Some((path.clone(), guard)),
                Err(err) => {
                    tracing::warn!(error = %err, path = %path.display(), "Failed to preload Silero VAD");
                    None
                }
            },
            None => None,
        };

        tracing::info!(
            model_id = %loaded.model_id,
            model_file = %loaded.model_file,
            cold_load_ms,
            n_threads = config.n_threads,
            use_gpu,
            full_final_audio_ctx = config.full_final_audio_ctx,
            flash_attn = config.flash_attn,
            has_vad = cached_vad.is_some(),
            whisper_version = %whisper_library_version(),
            system_info = %whisper_system_info(),
            "Initialized persistent warm WhisperEngine"
        );

        let engine = Self {
            inner: Mutex::new(WarmEngineInner {
                loaded: Some(loaded),
                cached_vad,
                default_vad_path,
                use_gpu,
                full_final_audio_ctx: config.full_final_audio_ctx,
                flash_attn: config.flash_attn,
                n_threads: config.n_threads.max(1),
                cold_load_ms,
            }),
        };

        // Run a tiny 1s silent warmup pass so ggml CPU compute buffers & thread pools are hot.
        let warmup_pcm = vec![0.0_f32; SAMPLE_RATE];
        if let Err(err) = engine.transcribe_preview(&warmup_pcm, Some("da"), None) {
            tracing::warn!(error = %err, "Warmup preview pass failed (non-fatal)");
        }

        Ok(engine)
    }

    pub fn n_threads(&self) -> i32 {
        self.inner.lock().n_threads
    }

    pub fn uses_gpu(&self) -> bool {
        self.inner.lock().use_gpu
    }

    pub fn full_final_audio_ctx(&self) -> bool {
        self.inner.lock().full_final_audio_ctx
    }

    pub fn has_vad(&self) -> bool {
        self.inner.lock().cached_vad.is_some()
    }

    pub fn active_model_id(&self) -> String {
        self.inner
            .lock()
            .loaded
            .as_ref()
            .map(|m| m.model_id.clone())
            .unwrap_or_else(|| "unloaded".into())
    }

    pub fn active_model_file(&self) -> String {
        self.inner
            .lock()
            .loaded
            .as_ref()
            .map(|m| m.model_file.clone())
            .unwrap_or_else(|| "unloaded".into())
    }

    pub fn last_load_ms(&self) -> u64 {
        self.inner.lock().cold_load_ms
    }

    pub fn reload_model(&self, model_path: &Path) -> Result<(String, u64)> {
        if !model_path.exists() {
            return Err(anyhow!("model file does not exist: {}", model_path.display()));
        }
        let mut guard = self.inner.lock();
        guard.loaded = None;
        let t0 = Instant::now();
        let (loaded, use_gpu) = load_model_handles(model_path, guard.use_gpu, guard.flash_attn)?;
        guard.use_gpu = use_gpu;
        let load_ms = t0.elapsed().as_millis() as u64;
        let id = loaded.model_id.clone();
        guard.loaded = Some(loaded);
        guard.cold_load_ms = load_ms;
        tracing::info!(model_id = %id, load_ms, use_gpu, "Hot-swapped WhisperEngine model");
        Ok((id, load_ms))
    }

    pub fn detect_vad_speech_seconds(
        &self,
        pcm_16k: &[f32],
        threshold: f32,
        min_speech_ms: i32,
        min_silence_ms: i32,
    ) -> Result<Option<Vec<(f64, f64)>>> {
        let guard = self.inner.lock();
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

    /// Non-blocking VAD check using `try_lock()` so background checks never stall final decode.
    pub fn try_detect_vad_speech_seconds(
        &self,
        pcm_16k: &[f32],
        threshold: f32,
        min_speech_ms: i32,
        min_silence_ms: i32,
    ) -> Result<Option<Vec<(f64, f64)>>> {
        let Some(guard) = self.inner.try_lock() else {
            return Ok(None);
        };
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
                asr_ms: 0,
                audio_ctx: 512,
                model_id,
            });
        }

        let n_threads = guard.n_threads;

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

        let (decode_lang, mut detected_lang) = if let Some(lang) = explicit_or_known {
            (lang.to_string(), lang.to_string())
        } else {
            ("auto".to_string(), "auto".to_string())
        };

        let vad_path: Option<PathBuf> = if req.use_vad {
            guard.default_vad_path.clone().filter(|p| p.exists())
        } else {
            None
        };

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

        let audio_secs = req.pcm_16k.len() as f64 / SAMPLE_RATE as f64;
        let full_ctx = guard.full_final_audio_ctx;
        let final_audio_ctx = if full_ctx { 0 } else { optimal_audio_ctx(audio_secs) };
        let t_asr = Instant::now();

        let (segments, state_lang) = if audio_secs >= LONG_AUDIO_THRESHOLD_SECS {
            transcribe_long_audio_locked(
                &mut guard,
                &req.pcm_16k,
                &decode_lang,
                effective_prompt,
                req,
            )?
        } else {
            let loaded = guard
                .loaded
                .as_ref()
                .ok_or_else(|| anyhow!("WhisperEngine has no loaded model"))?;
            transcribe_single_chunk_locked(
                loaded,
                &loaded.main_state,
                &req.pcm_16k,
                &decode_lang,
                effective_prompt,
                req,
                vad_path.as_deref(),
                n_threads,
                0,
                full_ctx,
            )?
        };

        let asr_ms = t_asr.elapsed().as_millis() as u64;
        if detected_lang == "auto"
            && let Some(found) = state_lang
        {
            detected_lang = found;
        }
        // Nordic safeguard: Norwegian detection on Danish/Danglish maps to `da` unless explicitly forced.
        if (detected_lang == "no" || detected_lang == "nn")
            && req.language.as_deref() != Some("no")
            && req.language.as_deref() != Some("nn")
        {
            detected_lang = "da".to_string();
        }

        let text = join_segments_text(&segments);

        Ok(TranscriptionResult {
            text,
            segments,
            detected_lang,
            asr_ms,
            audio_ctx: final_audio_ctx,
            model_id,
        })
    }

    pub fn transcribe_preview(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<TranscriptionResult> {
        let guard = self.inner.lock();
        transcribe_preview_locked(&guard, pcm_16k, language, initial_prompt, false, None)
    }

    pub fn try_transcribe_preview(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
        whisper_mode: bool,
        abort_flag: Option<&AtomicBool>,
    ) -> Result<Option<TranscriptionResult>> {
        if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        let Some(guard) = self.inner.try_lock() else {
            return Ok(None);
        };
        if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        match transcribe_preview_locked(
            &guard,
            pcm_16k,
            language,
            initial_prompt,
            whisper_mode,
            abort_flag,
        ) {
            Ok(res) => {
                if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    Ok(None)
                } else {
                    Ok(Some(res))
                }
            }
            Err(_) if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) => Ok(None),
            Err(err) => Err(err),
        }
    }
}

fn transcribe_preview_locked(
    guard: &WarmEngineInner,
    pcm_16k: &[f32],
    language: Option<&str>,
    initial_prompt: Option<&str>,
    whisper_mode: bool,
    abort_flag: Option<&AtomicBool>,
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
            asr_ms: 0,
            audio_ctx: 512,
            model_id: loaded.model_id.clone(),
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

    let clip_secs = slice.len() as f64 / SAMPLE_RATE as f64;
    let preview_audio_ctx = optimal_audio_ctx(clip_secs);

    let run_cfg = CodictateWhisperRunConfig {
        beam_size: 1,
        n_threads: guard.n_threads,
        max_tokens: 64,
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
        no_speech_thold: if whisper_mode { WHISPER_NO_SPEECH_THOLD } else { 0.0 },
        logprob_thold: if whisper_mode { WHISPER_LOGPROB_THOLD } else { 0.0 },
        entropy_thold: 0.0,
        temperature_inc: 0.0,
        language: c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        initial_prompt: c_prompt.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        vad_model_path: std::ptr::null(),
        abort_flag: abort_flag.map_or(std::ptr::null(), |f| (f as *const AtomicBool).cast()),
    };

    let t0 = Instant::now();
    let n_samples =
        i32::try_from(slice.len()).context("streaming preview PCM exceeds i32::MAX samples")?;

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

    let lang_id = unsafe { codictate_whisper_full_lang_id(loaded.stream_state.as_ptr()) };
    let mut detected_lang = lang_id_to_str(lang_id)
        .or_else(|| language.map(str::to_string))
        .unwrap_or_else(|| "auto".to_string());
    if detected_lang == "no" || detected_lang == "nn" {
        detected_lang = "da".to_string();
    }

    Ok(TranscriptionResult {
        text,
        segments,
        detected_lang,
        asr_ms,
        audio_ctx: preview_audio_ctx,
        model_id: loaded.model_id.clone(),
    })
}

/// Loads the model, on the GPU if asked. Falls back to the CPU when the GPU context fails, and
/// returns whether the GPU is in use.
fn load_model_handles(
    model_path: &Path,
    use_gpu: bool,
    flash_attn: bool,
) -> Result<(LoadedWhisperModel, bool)> {
    if use_gpu {
        match load_model_handles_on(model_path, true, flash_attn) {
            Ok(loaded) => return Ok((loaded, true)),
            Err(err) => {
                tracing::warn!(error = %err, "GPU model load failed; falling back to the CPU");
            }
        }
    }
    Ok((load_model_handles_on(model_path, false, flash_attn)?, false))
}

fn load_model_handles_on(model_path: &Path, use_gpu: bool, flash_attn: bool) -> Result<LoadedWhisperModel> {
    let canonical = fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let model_file = canonical
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("active-asr.bin")
        .to_string();
    let model_id = derive_model_id(&canonical);

    let ctx = WhisperContextGuard::from_file(&canonical, use_gpu, flash_attn)?;
    let main_state = WhisperStateGuard::new(&ctx)?;
    let stream_state = WhisperStateGuard::new(&ctx)?;

    Ok(LoadedWhisperModel {
        main_state,
        stream_state,
        ctx,
        model_path: canonical,
        model_file,
        model_id,
    })
}

#[allow(clippy::too_many_arguments)]
fn transcribe_single_chunk_locked(
    loaded: &LoadedWhisperModel,
    state: &WhisperStateGuard,
    pcm_16k: &[f32],
    language: &str,
    initial_prompt: Option<&str>,
    req: &TranscriptionRequest,
    vad_model_path: Option<&Path>,
    n_threads: i32,
    chunk_offset_ms: i64,
    full_audio_ctx: bool,
) -> Result<(Vec<TranscriptSegment>, Option<String>)> {
    let beam_size = req.beam_size.max(1);
    let use_timestamps = req.use_timestamps;
    let c_lang = make_optional_cstring(
        Some(language.trim()).filter(|l| !l.is_empty() && *l != "auto"),
    )?;
    let c_prompt = make_optional_cstring(initial_prompt.map(str::trim).filter(|p| !p.is_empty()))?;
    let c_vad = match vad_model_path {
        Some(p) if use_timestamps => Some(path_to_cstring(p)?),
        _ => None,
    };

    let n_samples = i32::try_from(pcm_16k.len()).context("PCM chunk exceeds i32::MAX samples")?;
    let audio_secs = pcm_16k.len() as f64 / SAMPLE_RATE as f64;
    let audio_ctx = if full_audio_ctx { 0 } else { optimal_audio_ctx(audio_secs) };

    let vad_threshold = if req.vad_threshold > 0.0 {
        req.vad_threshold
    } else if req.whisper_mode {
        WHISPER_VAD_THRESHOLD
    } else {
        DEFAULT_VAD_THRESHOLD
    };
    let vad_min_speech_ms = if req.vad_min_speech_ms > 0 {
        req.vad_min_speech_ms
    } else if req.whisper_mode {
        WHISPER_VAD_MIN_SPEECH_MS
    } else {
        0
    };
    let vad_min_silence_ms = if req.vad_min_silence_ms > 0 {
        req.vad_min_silence_ms
    } else if req.whisper_mode {
        WHISPER_VAD_MIN_SILENCE_MS
    } else {
        0
    };
    let vad_speech_pad_ms = if req.vad_speech_pad_ms >= 0 {
        req.vad_speech_pad_ms
    } else if req.whisper_mode {
        WHISPER_VAD_SPEECH_PAD_MS
    } else {
        -1
    };

    let mut run_cfg = CodictateWhisperRunConfig {
        beam_size,
        n_threads,
        max_tokens: 0,
        audio_ctx,
        offset_ms: 0,
        duration_ms: 0,
        no_timestamps: !use_timestamps,
        single_segment: false,
        no_context: true,
        suppress_blank: true,
        suppress_nst: true,
        carry_initial_prompt: c_prompt.is_some(),
        use_vad: c_vad.is_some(),
        vad_threshold,
        vad_min_speech_ms,
        vad_min_silence_ms,
        vad_max_speech_s: 0.0,
        vad_speech_pad_ms,
        vad_samples_overlap: -1.0,
        no_speech_thold: req.no_speech_thold,
        logprob_thold: req.logprob_thold,
        entropy_thold: req.entropy_thold,
        temperature_inc: req.temperature_inc,
        language: c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        initial_prompt: c_prompt.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        vad_model_path: c_vad.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        abort_flag: std::ptr::null(),
    };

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

    let retry_rms_floor = if req.whisper_mode { 0.0005 } else { 0.002 };
    if segments.is_empty() && run_cfg.use_vad && compute_rms(pcm_16k) > retry_rms_floor {
        run_cfg.use_vad = false;
        run_cfg.vad_model_path = std::ptr::null();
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

    let lang_id = unsafe { codictate_whisper_full_lang_id(state.as_ptr()) };
    let state_lang = lang_id_to_str(lang_id);

    Ok((segments, state_lang))
}

fn transcribe_long_audio_locked(
    guard: &mut WarmEngineInner,
    pcm_16k: &[f32],
    language: &str,
    initial_prompt: Option<&str>,
    req: &TranscriptionRequest,
) -> Result<(Vec<TranscriptSegment>, Option<String>)> {
    let n_threads = guard.n_threads;
    let full_ctx = guard.full_final_audio_ctx;

    let (vad_thold, vad_min_speech, vad_min_silence, vad_pad) = if req.whisper_mode {
        (
            if req.vad_threshold > 0.0 {
                req.vad_threshold
            } else {
                WHISPER_VAD_THRESHOLD
            },
            if req.vad_min_speech_ms > 0 {
                req.vad_min_speech_ms
            } else {
                WHISPER_VAD_MIN_SPEECH_MS
            },
            if req.vad_min_silence_ms > 0 {
                req.vad_min_silence_ms
            } else {
                WHISPER_VAD_MIN_SILENCE_MS
            },
            if req.vad_speech_pad_ms >= 0 {
                req.vad_speech_pad_ms
            } else {
                WHISPER_VAD_SPEECH_PAD_MS
            },
        )
    } else {
        (DEFAULT_VAD_THRESHOLD, 200, 200, 150)
    };

    let chunk_ranges = if let Some((_, vad_guard)) = &guard.cached_vad {
        match vad_guard.detect_speech_seconds(
            pcm_16k,
            vad_thold,
            vad_min_speech,
            vad_min_silence,
            24.0,
            vad_pad,
        ) {
            Ok(spans) if !spans.is_empty() => {
                group_vad_spans_into_chunks(&spans, pcm_16k.len(), MAX_VAD_CHUNK_SECS)
            }
            _ => chunk_long_audio_by_rms(pcm_16k, MAX_VAD_CHUNK_SECS),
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
        let chunk_lang = detected_lang.as_deref().unwrap_or(language);

        let (mut segs, found_lang) = transcribe_single_chunk_locked(
            loaded,
            &loaded.main_state,
            chunk_pcm,
            chunk_lang,
            initial_prompt,
            req,
            None,
            n_threads,
            offset_ms,
            full_ctx,
        )?;
        if detected_lang.is_none() {
            detected_lang = found_lang;
        }
        all_segments.append(&mut segs);
    }

    Ok((all_segments, detected_lang))
}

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
            (s1 > s0).then_some((s0, s1))
        })
        .collect();

    if normalized.is_empty() {
        return Vec::new();
    }
    normalized.sort_by_key(|&(s, _)| s);

    let mut bounded = Vec::with_capacity(normalized.len());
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

    let mut chunks = Vec::new();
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

pub fn chunk_long_audio_by_rms(pcm_16k: &[f32], max_chunk_secs: f64) -> Vec<(usize, usize)> {
    let total = pcm_16k.len();
    if total == 0 {
        return Vec::new();
    }
    let max_samples = ((max_chunk_secs * SAMPLE_RATE as f64) as usize).max(SAMPLE_RATE * 10);
    let min_samples = ((max_chunk_secs * 0.72 * SAMPLE_RATE as f64) as usize).max(SAMPLE_RATE * 5);
    let win_samples = SAMPLE_RATE / 20;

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
    let n = unsafe { codictate_whisper_n_segments(state.as_ptr()) };
    if n <= 0 {
        return Vec::new();
    }
    let mut segments = Vec::with_capacity(n as usize);
    for i in 0..n {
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
        .unwrap_or_else(|| "whisper-cpu".to_string())
}
