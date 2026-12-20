//! `codictate-asr`: Persistent warm Apple Silicon Metal 4 Whisper ASR engine,
//! dynamic `audio_ctx` sizing, Phase B incremental clause-commit sessions,
//! fast streaming preview, Silero VAD long-audio segmentation, and optional remote
//! Tailscale `Hviske-v6` Audio-LLM backend.

pub mod ffi;
pub mod incremental;
pub mod remote_engine;
pub mod whisper_engine;

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};

pub use codictate_audio::{PreconditionStats, WhisperMode};
pub use incremental::{
    estimate_voiced_ms, estimate_voiced_ms_with_threshold, select_vad_pause_split, stitch_clauses,
    voice_rms_threshold, IncrementalAsrSession, IncrementalConfig, IncrementalTickOutcome,
};
pub use remote_engine::{encode_pcm16_wav, RemoteAsrConfig, RemoteAsrEngine};
pub use whisper_engine::{
    chunk_long_audio_by_rms, default_dictation_prompt, group_vad_spans_into_chunks,
    optimal_audio_ctx, optimal_whisper_threads, resolve_whisper_decoding_policy, LanguageDetection,
    WhisperDecodingPolicy, WhisperEngine, WhisperEngineConfig, DEFAULT_VAD_THRESHOLD, SAMPLE_RATE,
};

/// Input payload for an ASR transcription request.
#[derive(Debug, Clone)]
pub struct TranscriptionRequest {
    /// Mono 16 kHz floating-point PCM in `[-1.0, 1.0]`.
    pub pcm_16k: Vec<f32>,
    /// Optional explicit ISO language code (`"da"`, `"en"`). `None` or `"auto"` uses `known_language`
    /// (if provided) or single-pass `"auto"` inside `whisper_full_with_state` (0 ms extra encoder pass!).
    pub language: Option<String>,
    /// Pre-detected language grabbed for FREE from Phase B `transcribe_preview`'s `whisper_full_lang_id`
    /// (`0 ms` LID at key-up!).
    pub known_language: Option<String>,
    /// Dynamic initial prompt (bilingual Danglish hints + local on-screen symbols + dictionary).
    pub initial_prompt: Option<String>,
    /// Whether to generate timestamps (also enables Silero VAD when `vad_model_path` is provided).
    pub use_timestamps: bool,
    /// Beam width (defaults to `1` for Turbo Q8_0 — matches/beats `5` on Danglish while saving `17–48 ms`;
    /// configurable to `5` for Large-v3 or offline archival mode).
    pub beam_size: i32,
    /// Optional path to `ggml-silero-v6.2.0.bin`.
    pub vad_model_path: Option<PathBuf>,
    /// When `true` and no language/`known_language` is set, runs dedicated warm LID to return
    /// `(p_da, p_en)` probabilities (adds one encoder pass; keep `false` for minimum latency).
    pub detailed_lid: bool,
    /// Whisper Mode acoustic preconditioning & decoder sensitivity (`Off`, `Auto`, `Boost`).
    pub whisper_mode: WhisperMode,
    /// True for interactive push-to-talk / hands-free utterances where hotkey boundaries are
    /// deterministic (allows bypassing Silero VAD on `< 28.0 s` whispered clips).
    pub is_ptt: bool,
    /// True if the caller (e.g. `IncrementalAsrSession`) already ran `WhisperPreconditioner`
    /// on `pcm_16k`, preventing double preconditioning.
    pub already_preconditioned: bool,
    /// Carries a pre-computed `likely_whisper` signal when `already_preconditioned == true`.
    pub likely_whisper_hint: bool,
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
            vad_model_path: None,
            detailed_lid: false,
            whisper_mode: WhisperMode::Auto,
            is_ptt: false,
            already_preconditioned: false,
            likely_whisper_hint: false,
        }
    }
}

impl TranscriptionRequest {
    pub fn new(pcm_16k: Vec<f32>) -> Self {
        Self {
            pcm_16k,
            ..Self::default()
        }
    }
}

/// Single timed transcript segment returned by Whisper or a remote ASR server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub text: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub no_speech_prob: f32,
}

/// Rich structured ASR result including language probabilities and exact timing breakdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResult {
    pub text: String,
    pub segments: Vec<TranscriptSegment>,
    pub detected_lang: String,
    /// `(p_da, p_en)` from warm in-process language auto-detection, when `detailed_lid = true`.
    pub lang_probs: Option<(f32, f32)>,
    pub asr_ms: u64,
    pub lid_ms: u64,
    pub model_id: String,
    /// True when the utterance was whispered (`WhisperMode::Boost` or auto-detected quiet speech),
    /// signaling Tier 3 LLM minimal-pair contextual repair.
    #[serde(default)]
    pub likely_whisper: bool,
    /// Gain (dB) applied by [`codictate_audio::WhisperPreconditioner`], if any.
    #[serde(default)]
    pub whisper_gain_db: f32,
}

/// Unified ASR interface implemented by both local Metal [`WhisperEngine`] and remote
/// Tailscale [`RemoteAsrEngine`].
pub trait AsrEngine: Send + Sync {
    fn transcribe(&self, req: &TranscriptionRequest) -> Result<TranscriptionResult>;

    fn transcribe_streaming_preview(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<TranscriptionResult>;

    fn model_id(&self) -> &str;
}

/// Runtime-switchable facade wrapping either a local Metal Whisper engine or a remote Tailscale server.
pub enum UnifiedAsrEngine {
    LocalWhisper(WhisperEngine),
    Remote(RemoteAsrEngine),
}

impl AsrEngine for UnifiedAsrEngine {
    fn transcribe(&self, req: &TranscriptionRequest) -> Result<TranscriptionResult> {
        match self {
            Self::LocalWhisper(e) => e.transcribe(req),
            Self::Remote(e) => e.transcribe(req),
        }
    }

    fn transcribe_streaming_preview(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<TranscriptionResult> {
        match self {
            Self::LocalWhisper(e) => {
                e.transcribe_streaming_preview(pcm_16k, language, initial_prompt)
            }
            Self::Remote(e) => e.transcribe_streaming_preview(pcm_16k, language, initial_prompt),
        }
    }

    fn model_id(&self) -> &str {
        match self {
            Self::LocalWhisper(e) => e.model_id(),
            Self::Remote(e) => e.model_id(),
        }
    }
}

/// Loads a WAV file into normalized mono 16 kHz `Vec<f32>` PCM (downmixing multi-channel
/// and linearly resampling if the source WAV is not 16 kHz).
pub fn load_wav_mono_16k(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("failed to open WAV file {}", path.display()))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels.max(1));

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to decode float32 WAV samples")?,
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|r| r.map(|s| f32::from(s) / 32768.0))
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to decode int16 WAV samples")?,
        (hound::SampleFormat::Int, 24) => reader
            .samples::<i32>()
            .map(|r| r.map(|s| s as f32 / 8_388_608.0))
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to decode int24 WAV samples")?,
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|r| r.map(|s| s as f32 / 2_147_483_648.0))
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to decode int32 WAV samples")?,
        (fmt, bits) => {
            return Err(anyhow!(
                "unsupported WAV format {fmt:?} {bits}-bit in {}",
                path.display()
            ));
        }
    };

    let mono: Vec<f32> = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };

    if spec.sample_rate == SAMPLE_RATE as u32 || mono.is_empty() {
        return Ok(mono);
    }

    let ratio = f64::from(spec.sample_rate) / SAMPLE_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).round() as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let s0 = mono[idx.min(mono.len() - 1)];
        let s1 = mono[(idx + 1).min(mono.len() - 1)];
        resampled.push(s0 + (s1 - s0) * frac);
    }
    Ok(resampled)
}

#[cfg(test)]
mod metal_integration_tests {
    use super::*;
    use std::path::PathBuf;

    /// Live tests read their model and clips from the environment so they run on any machine:
    /// `VISK_TEST_MODEL=/path/to/ggml-model.bin VISK_TEST_CLIPS=/path/to/clips cargo test -- --ignored`
    fn test_model() -> PathBuf {
        PathBuf::from(std::env::var_os("VISK_TEST_MODEL").expect("set VISK_TEST_MODEL"))
    }

    fn test_clips() -> PathBuf {
        PathBuf::from(std::env::var_os("VISK_TEST_CLIPS").expect("set VISK_TEST_CLIPS"))
    }

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    #[ignore = "needs VISK_TEST_MODEL and VISK_TEST_CLIPS (danglish_heavy_mix.wav, danglish_1.wav, en_pure.wav, optional long.wav)"]
    fn real_apple_silicon_metal_10x_benchmark_and_incremental_session() {
        let clips = test_clips();
        let workspace = workspace_root();

        let model_path = test_model();
        let vad_path = workspace.join("assets/ggml-silero-v6.2.0.bin");
        let heavy_mix_wav = clips.join("danglish_heavy_mix.wav");
        let danglish_1_wav = clips.join("danglish_1.wav");
        let en_pure_wav = clips.join("en_pure.wav");
        let long_wav = clips.join("long.wav");

        assert!(
            model_path.exists(),
            "Expected Danglish Turbo Q8 model at {}",
            model_path.display()
        );
        assert!(
            vad_path.exists(),
            "Expected Silero VAD model at {}",
            vad_path.display()
        );

        // 1. Cold load ONCE onto Apple Silicon Metal 4 GPU with M5 Pro Super-Core threading!
        let cfg = WhisperEngineConfig::new(&model_path)
            .with_model_id("danglish-turbo-q8")
            .with_vad_model(&vad_path);
        let engine = WhisperEngine::new(cfg).expect("load warm Metal WhisperEngine");
        assert_eq!(engine.n_threads(), optimal_whisper_threads());
        assert_eq!(engine.recommended_beam_size(), 1);
        println!(
            "=== 1. Cold Model Load (Metal 4 + Silero VAD) ===\n  cold_load_ms = {} ms | n_threads = {} | recommended_beam = {}",
            engine.last_load_ms(),
            engine.n_threads(),
            engine.recommended_beam_size()
        );

        let pcm_heavy = load_wav_mono_16k(&heavy_mix_wav).expect("load danglish_heavy_mix.wav");
        let pcm_d1 = load_wav_mono_16k(&danglish_1_wav).expect("load danglish_1.wav");
        let pcm_en = load_wav_mono_16k(&en_pure_wav).expect("load en_pure.wav");

        // Warmup both stream_state and main_state so Metal pipelines are steady-state warm.
        let _w1 = engine
            .transcribe_streaming_preview(&pcm_d1[..2 * SAMPLE_RATE], Some("da"), None)
            .expect("warmup stream_state");
        let _w2 = engine
            .transcribe(&TranscriptionRequest {
                pcm_16k: pcm_d1[..2 * SAMPLE_RATE].to_vec(),
                known_language: Some("da".into()),
                ..TranscriptionRequest::default()
            })
            .expect("warmup main_state");

        // 2. 2.5s Tail Benchmark (`audio_ctx = 512`, `beam = 1`, `known_language` = 0ms LID, reused `main_state`!)
        let tail_2_5s = pcm_d1[..pcm_d1.len().min((2.5 * SAMPLE_RATE as f64) as usize)].to_vec();
        let res_tail = engine
            .transcribe(&TranscriptionRequest {
                pcm_16k: tail_2_5s,
                known_language: Some("da".into()),
                use_timestamps: true,
                beam_size: 1,
                vad_model_path: None,
                ..TranscriptionRequest::default()
            })
            .expect("transcribe 2.5s tail");
        println!(
            "=== 2. Warm 2.5s Tail (audio_ctx=512, beam=1, known_lang=da, reused main_state) ===\n  lid_ms={}ms asr_ms={}ms total={}ms\n  text: {}",
            res_tail.lid_ms,
            res_tail.asr_ms,
            res_tail.lid_ms + res_tail.asr_ms,
            res_tail.text
        );
        assert_eq!(res_tail.lid_ms, 0);
        assert!(!res_tail.text.is_empty());

        // 3a. Warm `danglish_1.wav` (5.75s -> `audio_ctx = 768`, `beam = 1`, single-pass auto LID!)
        let res_d1_auto = engine
            .transcribe(&TranscriptionRequest {
                pcm_16k: pcm_d1.clone(),
                language: None, // single-pass auto-LID (1 encoder pass!)
                known_language: None,
                use_timestamps: true,
                beam_size: 1,
                vad_model_path: None,
                ..TranscriptionRequest::default()
            })
            .expect("transcribe danglish_1 single-pass auto");
        println!(
            "=== 3a. Warm danglish_1.wav (5.75s, audio_ctx=768, beam=1, SINGLE-PASS auto-LID) ===\n  detected_lang={} lid_ms={}ms asr_ms={}ms total={}ms\n  text: {}",
            res_d1_auto.detected_lang,
            res_d1_auto.lid_ms,
            res_d1_auto.asr_ms,
            res_d1_auto.lid_ms + res_d1_auto.asr_ms,
            res_d1_auto.text
        );
        assert_eq!(res_d1_auto.lid_ms, 0);
        assert_eq!(res_d1_auto.detected_lang, "da");
        let d1_auto_lower = res_d1_auto.text.to_lowercase();
        assert!(
            d1_auto_lower.contains("branch") && d1_auto_lower.contains("request"),
            "Expected Danglish tech terms in single-pass auto decode: {}",
            res_d1_auto.text
        );

        // 3b. Warm `danglish_1.wav` with `known_language = Some("da")` (Phase B pre-detected!) + ScreenContext prompt
        let res_d1_known = engine
            .transcribe(&TranscriptionRequest {
                pcm_16k: pcm_d1.clone(),
                known_language: Some("da".into()),
                initial_prompt: Some("GitHub, pull request, standup meeting, branch.".into()),
                use_timestamps: true,
                beam_size: 1,
                vad_model_path: None,
                ..TranscriptionRequest::default()
            })
            .expect("transcribe danglish_1 known_lang");
        println!(
            "=== 3b. Warm danglish_1.wav (5.75s, audio_ctx=768, beam=1, known_lang=da) ===\n  detected_lang={} lid_ms={}ms asr_ms={}ms total={}ms\n  text: {}",
            res_d1_known.detected_lang,
            res_d1_known.lid_ms,
            res_d1_known.asr_ms,
            res_d1_known.lid_ms + res_d1_known.asr_ms,
            res_d1_known.text
        );
        assert_eq!(res_d1_known.lid_ms, 0);
        assert!(res_d1_known.text.to_lowercase().contains("pull request"));

        // 4. Warm `danglish_heavy_mix.wav` (11.25s -> `audio_ctx = 1024`, `beam = 1`, `known_language = da`)
        let res_heavy = engine
            .transcribe(&TranscriptionRequest {
                pcm_16k: pcm_heavy.clone(),
                known_language: Some("da".into()),
                use_timestamps: true,
                beam_size: 1,
                vad_model_path: Some(vad_path.clone()),
                ..TranscriptionRequest::default()
            })
            .expect("transcribe danglish_heavy_mix");
        println!(
            "=== 4. Warm danglish_heavy_mix.wav (11.25s, audio_ctx=1024, beam=1, known_lang=da) ===\n  detected_lang={} lid_ms={}ms asr_ms={}ms total={}ms\n  text: {}",
            res_heavy.detected_lang,
            res_heavy.lid_ms,
            res_heavy.asr_ms,
            res_heavy.lid_ms + res_heavy.asr_ms,
            res_heavy.text
        );
        let heavy_lower = res_heavy.text.to_lowercase();
        assert!(
            heavy_lower.contains("deploy") && heavy_lower.contains("staging"),
            "Expected full English code-switch preserved on danglish_heavy_mix, got: {}",
            res_heavy.text
        );

        // 5. Warm `en_pure.wav` IMMEDIATELY after Danish utterances (single-pass auto-LID, reused `main_state`!)
        // Proves ZERO cross-utterance prompt_past leakage from Danish into English!
        let res_en = engine
            .transcribe(&TranscriptionRequest {
                pcm_16k: pcm_en.clone(),
                language: None,
                known_language: None,
                use_timestamps: false,
                beam_size: 1,
                vad_model_path: None,
                ..TranscriptionRequest::default()
            })
            .expect("transcribe en_pure single-pass auto");
        println!(
            "=== 5. Warm en_pure.wav (5.93s, audio_ctx=768, single-pass auto-LID, reused main_state) ===\n  detected_lang={} lid_ms={}ms asr_ms={}ms total={}ms\n  text: {}",
            res_en.detected_lang,
            res_en.lid_ms,
            res_en.asr_ms,
            res_en.lid_ms + res_en.asr_ms,
            res_en.text
        );
        assert_eq!(res_en.detected_lang, "en");
        assert!(
            res_en.text.to_lowercase().starts_with("i have"),
            "Expected zero cross-utterance Danish leakage on reused main_state, got: {}",
            res_en.text
        );

        // 6. Warm Streaming Preview (first 4.0s -> `audio_ctx = 512`) + `try_transcribe_preview`
        let first_4s = &pcm_heavy[..pcm_heavy.len().min(4 * SAMPLE_RATE)];
        let preview = engine
            .try_transcribe_preview(first_4s, None, None)
            .expect("try_transcribe_preview")
            .expect("uncontended lock");
        println!(
            "=== 6. Warm Streaming Preview (first 4.0s, audio_ctx=512, auto-LID for free!) ===\n  detected_lang={} asr_ms={}ms\n  preview: {}",
            preview.detected_lang, preview.asr_ms, preview.text
        );
        assert_eq!(preview.detected_lang, "da");
        assert!(!preview.text.is_empty());

        // 7. Phase B `IncrementalAsrSession` end-to-end simulation:
        //    Simulate a 2-sentence dictation (danglish_1 + 500ms pause + trailing 2.5s speech)
        //    so Phase B locks `da` on preview, commits clause 1 on the 500ms pause, and key-up
        //    `finish()` ONLY decodes the ~2.5s uncommitted tail!
        let mut simulated_stream = Vec::new();
        simulated_stream.extend_from_slice(&pcm_d1); // 5.75s clause 1
        simulated_stream.extend(std::iter::repeat_n(0.0_f32, SAMPLE_RATE / 2)); // 500ms pause (> 350ms!)
        let tail_start_sample = simulated_stream.len();
        let clause2 = &pcm_heavy[..pcm_heavy.len().min((3.0 * SAMPLE_RATE as f64) as usize)];
        simulated_stream.extend_from_slice(clause2); // 3.0s clause 2

        let mut session = IncrementalAsrSession::new(IncrementalConfig {
            min_clause_secs: 4.0,
            pause_commit_ms: 350,
            vad_model_path: Some(vad_path.clone()),
            initial_prompt: Some("GitHub, pull request, standup meeting, branch, Dotspeak.".into()),
            ..IncrementalConfig::default()
        });

        // Tick 1 at t = 2.0s: live preview locks `detected_lang = "da"` for FREE!
        let tick1 = session
            .process_live_buffer(&engine, &simulated_stream[..2 * SAMPLE_RATE])
            .expect("tick 1");
        assert_eq!(session.detected_lang(), Some("da"));
        assert!(tick1.newly_committed.is_none());

        // Tick 2 at t = 6.25s (after 5.75s speech + 500ms pause): commits clause 1 in background!
        let tick2 = session
            .process_live_buffer(&engine, &simulated_stream[..tail_start_sample])
            .expect("tick 2 commit");
        assert!(
            tick2.newly_committed.is_some(),
            "expected clause 1 commit on 500ms pause"
        );
        assert!(session.committed_sample_offset() > 4 * SAMPLE_RATE);

        // Key-up `finish()` with full stream: decodes ONLY the 3.0s uncommitted tail!
        let inc_final = session
            .finish(&engine, &simulated_stream)
            .expect("incremental finish");
        println!(
            "=== 7. IncrementalAsrSession Key-Up (9.25s total, clause 1 pre-committed) ===\n  commits={} bg_commit_ms={}ms keyup_tail_asr_ms={}ms detected_lang={}\n  stitched_text: {}",
            session.commits_count(),
            session.total_commit_ms(),
            inc_final.asr_ms,
            inc_final.detected_lang,
            inc_final.text
        );
        assert_eq!(inc_final.lid_ms, 0);
        assert_eq!(inc_final.detected_lang, "da");
        assert!(inc_final.text.to_lowercase().contains("pull request"));
        assert!(inc_final.text.to_lowercase().contains("installeret"));

        // 8. Long Audio 65s Silero VAD Chunked (with optimal_audio_ctx + beam=1 + reused main_state!)
        if long_wav.exists() {
            let pcm_long = load_wav_mono_16k(&long_wav).expect("load long.wav");
            let slice_65s = pcm_long[..pcm_long.len().min(65 * SAMPLE_RATE)].to_vec();
            let res_long = engine
                .transcribe(&TranscriptionRequest {
                    pcm_16k: slice_65s,
                    known_language: Some("da".into()),
                    use_timestamps: true,
                    beam_size: 1,
                    vad_model_path: Some(vad_path.clone()),
                    ..TranscriptionRequest::default()
                })
                .expect("transcribe 65s long audio");
            let word_count = res_long.text.split_whitespace().count();
            let last_end_ms = res_long.segments.last().map_or(0, |s| s.end_ms);
            println!(
                "=== 8. Long Audio 65s Silero VAD Chunked (beam=1, reused main_state) ===\n  asr_ms={}ms segments={} words={} last_end_ms={}ms",
                res_long.asr_ms,
                res_long.segments.len(),
                word_count,
                last_end_ms,
            );
            assert!(word_count > 60);
            assert!(last_end_ms > 45_000);
        }

        // 9. Hot-swap reload_model + error safety + UnifiedAsrEngine check
        let reload_ms = engine
            .reload_model(&model_path)
            .expect("hot-swap reload_model");
        println!("=== 9. Hot-Swap reload_model ===\n  reload_ms = {reload_ms} ms");

        let empty_res = engine
            .transcribe(&TranscriptionRequest::new(vec![0.0_f32; 100]))
            .expect("tiny pcm graceful");
        assert!(empty_res.text.is_empty());
        assert_eq!(empty_res.asr_ms, 0);

        assert!(engine
            .reload_model(Path::new("/nonexistent/missing-model.bin"))
            .is_err());

        let unified = UnifiedAsrEngine::LocalWhisper(engine);
        assert_eq!(unified.model_id(), "danglish-turbo-q8");
        let unified_preview = unified
            .transcribe_streaming_preview(first_4s, Some("da"), None)
            .expect("unified preview");
        assert!(!unified_preview.text.is_empty());
    }

    #[test]
    fn missing_model_init_returns_error_without_panicking() {
        let cfg = WhisperEngineConfig::new("/nonexistent/whisper-model.bin");
        assert!(WhisperEngine::new(cfg).is_err());
    }

    #[test]
    fn load_wav_mono_16k_downmixes_and_resamples_stereo_48k() {
        let tmp = std::env::temp_dir().join("codictate_asr_resample_48k_test.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::create(&tmp, spec).expect("create stereo wav");
            for _ in 0..24_000 {
                writer.write_sample(16_384_i16).expect("L");
                writer.write_sample(16_384_i16).expect("R");
            }
            writer.finalize().expect("finalize");
        }
        let pcm = load_wav_mono_16k(&tmp).expect("load & resample");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            (7_990..=8_010).contains(&pcm.len()),
            "got {} samples",
            pcm.len()
        );
        assert!((pcm[100] - 0.5).abs() < 0.01);
    }

    /// Live M5 Pro Metal 4 verification: attenuates real Danglish & English clips down to
    /// `-45 dBFS` RMS AND injects a `-6 dBFS` (0.50 peak) key-press click spike, comparing
    /// `WhisperMode::Off` vs `WhisperMode::Auto` vs `WhisperMode::Boost`.
    #[test]
    #[ignore = "needs VISK_TEST_MODEL (ggml file) and VISK_TEST_CLIPS (folder with danglish_1.wav, en_pure.wav)"]
    fn live_whisper_45dbfs_click_spike_rescue() {
        let model_path = test_model();
        let clip_dir = test_clips();
        let vad_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/ggml-silero-v6.2.0.bin");
        assert!(model_path.exists(), "missing model at {}", model_path.display());

        let engine = WhisperEngine::new(
            WhisperEngineConfig::new(&model_path)
                .with_model_id("danglish-turbo-q8")
                .with_vad_model(&vad_path),
        )
        .expect("load warm Metal Whisper");

        let make_whisper_clip = |src: &[f32], target_dbfs: f32| -> Vec<f32> {
            let sum_sq: f64 = src.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
            let rms = (sum_sq / src.len().max(1) as f64).sqrt() as f32;
            let target_rms = 10.0_f32.powf(target_dbfs / 20.0);
            let scale = if rms > 1e-9 { target_rms / rms } else { 1.0 };
            let mut out: Vec<f32> = src.iter().map(|&s| s * scale).collect();
            // Inject a realistic -6 dBFS (0.50 peak, 10 ms) broadband Fn-key click transient at t=150 ms
            let spike_start = (0.15 * SAMPLE_RATE as f64) as usize;
            let mut rng: u32 = 0xDEAD_BEEF;
            for k in 0..160usize {
                if let Some(slot) = out.get_mut(spike_start + k) {
                    rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let white = ((rng >> 16) as f32 / 32768.0) - 1.0;
                    let env = (-(k as f32) / 36.0).exp();
                    *slot = (*slot + 0.50 * env * white).clamp(-1.0, 1.0);
                }
            }
            out
        };

        let clips = [
            (
                "danglish_1",
                clip_dir.join("danglish_1.wav"),
                Some("da"),
                Some("GitHub, pull request, standup meeting, branch."),
            ),
            (
                "en_pure",
                clip_dir.join("en_pure.wav"),
                Some("en"),
                Some("Dotspeak, Danish, English."),
            ),
        ];

        for (label, wav_path, lang, prompt) in clips {
            if !wav_path.exists() {
                continue;
            }
            let src = load_wav_mono_16k(&wav_path).expect("load wav");

            // Scenario 1: -45 dBFS + -6 dBFS broadband click through full Whisper + Silero VAD path
            // (file / long-utterance path where unconditioned Silero rejects quiet whispers).
            let whisper_45 = make_whisper_clip(&src, -45.0);
            println!("\n==================== {label} (-45 dBFS + -6 dBFS click, Silero VAD path) ====================");
            let mut off_vad_text = String::new();
            let mut boost_vad_text = String::new();
            for mode in [WhisperMode::Off, WhisperMode::Auto, WhisperMode::Boost] {
                let req = TranscriptionRequest {
                    pcm_16k: whisper_45.clone(),
                    language: lang.map(str::to_string),
                    initial_prompt: prompt.map(str::to_string),
                    vad_model_path: Some(vad_path.clone()),
                    whisper_mode: mode,
                    is_ptt: false,
                    ..TranscriptionRequest::default()
                };
                let res = engine.transcribe_request(&req).expect("transcribe -45 dBFS clip");
                println!(
                    "  [{mode:?}] asr_ms={}ms likely_whisper={} gain=+{:.1}dB\n    text: {:?}",
                    res.asr_ms, res.likely_whisper, res.whisper_gain_db, res.text
                );
                if mode == WhisperMode::Off {
                    off_vad_text = res.text;
                } else if mode == WhisperMode::Boost {
                    boost_vad_text = res.text;
                }
            }
            assert!(
                boost_vad_text.split_whitespace().count() >= 8,
                "Boost mode must rescue -45 dBFS + -6 dBFS click clip (got {:?}, off={:?})",
                boost_vad_text,
                off_vad_text
            );

            // Scenario 2: -52 dBFS ultra-quiet late-night whisper + -6 dBFS click through PTT
            // IncrementalAsrSession (below Off's 0.008 RMS gate: Off drops it to "", Boost rescues it!).
            let whisper_52 = make_whisper_clip(&src, -52.0);
            println!("\n==================== {label} (-52 dBFS + -6 dBFS click, PTT IncrementalAsrSession) ====================");
            let mut off_ptt_text = String::new();
            let mut boost_ptt_text = String::new();
            for mode in [WhisperMode::Off, WhisperMode::Auto, WhisperMode::Boost] {
                let mut session = IncrementalAsrSession::new(IncrementalConfig {
                    language: lang.map(str::to_string),
                    initial_prompt: prompt.map(str::to_string),
                    vad_model_path: Some(vad_path.clone()),
                    whisper_mode: mode,
                    ..IncrementalConfig::default()
                });
                let res = session
                    .finish(&engine, &whisper_52)
                    .expect("incremental finish -52 dBFS clip");
                println!(
                    "  [{mode:?}] asr_ms={}ms likely_whisper={} gain=+{:.1}dB\n    text: {:?}",
                    res.asr_ms, res.likely_whisper, res.whisper_gain_db, res.text
                );
                if mode == WhisperMode::Off {
                    off_ptt_text = res.text;
                } else if mode == WhisperMode::Boost {
                    boost_ptt_text = res.text;
                }
            }
            assert!(
                off_ptt_text.is_empty(),
                "Off mode's unconditioned 0.008 RMS gate should drop -52 dBFS whisper (got {:?})",
                off_ptt_text
            );
            assert!(
                boost_ptt_text.split_whitespace().count() >= 8,
                "Boost mode must rescue -52 dBFS PTT whisper cleanly (got {:?})",
                boost_ptt_text
            );
        }
    }
}
