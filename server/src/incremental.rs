//! Streaming incremental clause-commit session (`IncrementalAsrSession`).
//!
//! While audio frames arrive over WebSocket (~80 ms chunks):
//! - Tracks speech energy + silence pause detection (`>= 1,050 ms` pause after `>= 6.5s` speech)
//!   using Silero VAD + RMS energy confirmation, committing completed clauses in the background
//!   and advancing `committed_sample_offset` while keeping short mid-thought pauses (`0.3–1.0s`)
//!   inside a single coherent Whisper context.
//! - Sends periodic sliding-window partial previews (`~1.2s` interval) non-blockingly on
//!   `stream_state` so the iPhone Top Bar shows live words while speaking.
//! - On `stop`, `finish()` decodes ONLY the remaining uncommitted tail with safe dynamic
//!   `optimal_audio_ctx` and stitches cleanly with all committed clauses.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::Result;

use crate::audio::compute_rms;
use crate::whisper_dsp::{precondition_audio, WhisperDspMode};
use crate::whisper_engine::{
    chunk_long_audio_by_rms, default_dictation_prompt, optimal_audio_ctx, TranscriptSegment,
    TranscriptionRequest, TranscriptionResult, WhisperEngine, DEFAULT_VAD_THRESHOLD, SAMPLE_RATE,
    WHISPER_LOGPROB_THOLD, WHISPER_NO_SPEECH_THOLD, WHISPER_VAD_MIN_SILENCE_MS,
    WHISPER_VAD_MIN_SPEECH_MS, WHISPER_VAD_SPEECH_PAD_MS, WHISPER_VAD_THRESHOLD,
};

/// Gentle normal-mode RMS voice threshold (lowered from 0.008 -> 0.003 so quiet speakers aren't dropped).
pub const NORMAL_VOICE_RMS_THRESHOLD: f32 = 0.003;
/// Whisper-mode RMS voice threshold (-61.9 dBFS) paired with server-side Float32 AGC.
pub const WHISPER_VOICE_RMS_THRESHOLD: f32 = 0.0008;
/// Never drop a full Whisper Mode PTT stream purely on RMS if at least 100 ms (1600 samples).
const WHISPER_MIN_PTT_SAMPLES: usize = 1_600;

#[derive(Debug, Clone)]
pub struct IncrementalConfig {
    /// Minimum uncommitted speech duration (seconds) before pause-committing a clause (`6.5s`).
    pub min_clause_secs: f64,
    /// Minimum silence pause duration (ms) triggering background clause commit (`1,050 ms`).
    pub pause_commit_ms: u32,
    /// Hard upper bound (seconds) on uncommitted audio before forcing a valley-split commit.
    pub max_uncommitted_secs: f64,
    /// Minimum voiced duration (ms) required in the final tail to run ASR.
    pub min_tail_voiced_ms: u32,
    pub vad_threshold: f32,
    pub beam_size: i32,
    pub use_timestamps: bool,
    /// Explicit forced language (None / "auto" -> single-pass auto-LID).
    pub language: Option<String>,
    /// Optional base initial prompt seeded from `context_before` + Danglish dictionary.
    pub initial_prompt: Option<String>,
    /// Whisper Mode Tier 1: Boost AGC (+30 dB), relaxed thresholds (`no_speech_thold=0.85`,
    /// `logprob_thold=-1.5`), low RMS floor (`0.0008`), bypass Silero VAD on `< 28.0 s` PTT streams.
    pub whisper_mode: bool,
    /// When `true`, client already ran Float32 HPF/AGC preconditioning (skip server DSP).
    pub preconditioned: bool,
}

impl Default for IncrementalConfig {
    fn default() -> Self {
        Self {
            min_clause_secs: 6.5,
            pause_commit_ms: 1_050,
            max_uncommitted_secs: 18.0,
            min_tail_voiced_ms: 150,
            vad_threshold: DEFAULT_VAD_THRESHOLD,
            beam_size: 1,
            use_timestamps: true,
            language: None,
            initial_prompt: None,
            whisper_mode: false,
            preconditioned: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct IncrementalTickOutcome {
    pub preview_text: Option<String>,
    pub newly_committed: Option<String>,
    pub detected_lang: Option<String>,
    pub asr_ms: u64,
    pub tick_ms: u64,
}

#[derive(Debug, Clone)]
pub struct IncrementalAsrSession {
    config: IncrementalConfig,
    committed_sample_offset: usize,
    committed_segments: Vec<String>,
    committed_timed_segments: Vec<TranscriptSegment>,
    detected_lang: Option<String>,
    total_commit_ms: u64,
    commits_count: usize,
}

impl IncrementalAsrSession {
    pub fn new(config: IncrementalConfig) -> Self {
        let initial_lang = config
            .language
            .as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty() && *l != "auto")
            .map(str::to_string);
        Self {
            config,
            committed_sample_offset: 0,
            committed_segments: Vec::new(),
            committed_timed_segments: Vec::new(),
            detected_lang: initial_lang,
            total_commit_ms: 0,
            commits_count: 0,
        }
    }

    pub fn committed_sample_offset(&self) -> usize {
        self.committed_sample_offset
    }

    pub fn committed_text(&self) -> String {
        stitch_clauses(&self.committed_segments, "")
    }

    pub fn commits_count(&self) -> usize {
        self.commits_count
    }

    pub fn detected_lang(&self) -> Option<&str> {
        self.detected_lang.as_deref()
    }

    fn voice_rms_threshold(&self) -> f32 {
        if self.config.whisper_mode {
            WHISPER_VOICE_RMS_THRESHOLD
        } else {
            NORMAL_VOICE_RMS_THRESHOLD
        }
    }

    fn dsp_mode(&self) -> WhisperDspMode {
        if self.config.whisper_mode {
            WhisperDspMode::Boost
        } else {
            WhisperDspMode::Auto
        }
    }

    fn prepare_pcm(&self, raw_pcm: &[f32]) -> Vec<f32> {
        if self.config.preconditioned || raw_pcm.is_empty() {
            raw_pcm.to_vec()
        } else {
            precondition_audio(raw_pcm, self.dsp_mode())
        }
    }

    fn build_transcription_request(
        &self,
        pcm_16k: Vec<f32>,
        prompt: Option<String>,
        use_vad: bool,
    ) -> TranscriptionRequest {
        if self.config.whisper_mode {
            TranscriptionRequest {
                pcm_16k,
                language: self.config.language.clone(),
                known_language: self.detected_lang.clone(),
                initial_prompt: prompt,
                use_timestamps: self.config.use_timestamps,
                beam_size: self.config.beam_size,
                use_vad,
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
                language: self.config.language.clone(),
                known_language: self.detected_lang.clone(),
                initial_prompt: prompt,
                use_timestamps: self.config.use_timestamps,
                beam_size: self.config.beam_size,
                use_vad,
                ..TranscriptionRequest::default()
            }
        }
    }

    /// Fast (< 0.1 ms) check whether uncommitted audio currently has `>= min_clause_secs`
    /// followed by `>= pause_commit_ms` of trailing RMS silence (ready for immediate commit!).
    pub fn has_rms_pause_ready(&self, full_pcm_16k: &[f32]) -> bool {
        if full_pcm_16k.len() <= self.committed_sample_offset {
            return false;
        }
        let uncommitted = &full_pcm_16k[self.committed_sample_offset..];
        let uncommitted_secs = uncommitted.len() as f64 / SAMPLE_RATE as f64;
        if uncommitted_secs
            < self.config.min_clause_secs + (f64::from(self.config.pause_commit_ms) / 1000.0)
        {
            return false;
        }
        let pause_secs = f64::from(self.config.pause_commit_ms) / 1000.0;
        find_rms_pause_split_with_threshold(
            uncommitted,
            self.config.min_clause_secs,
            pause_secs,
            self.voice_rms_threshold(),
        )
        .is_some()
    }

    /// Runs a live streaming tick:
    /// 1. If a natural pause (`>= 420 ms` after `>= 1.2s` speech) or `max_uncommitted_secs` is
    ///    reached, commits the completed clause and advances `committed_sample_offset`.
    /// 2. Otherwise (if `run_preview == true`), runs a non-blocking sliding-window preview.
    pub fn process_live_buffer(
        &mut self,
        engine: &WhisperEngine,
        full_pcm_16k: &[f32],
        run_preview: bool,
        preview_abort: Option<&AtomicBool>,
    ) -> Result<IncrementalTickOutcome> {
        let t0 = Instant::now();
        if full_pcm_16k.len() <= self.committed_sample_offset {
            return Ok(IncrementalTickOutcome {
                preview_text: (!self.committed_segments.is_empty()).then(|| self.committed_text()),
                newly_committed: None,
                detected_lang: self.detected_lang.clone(),
                asr_ms: 0,
                tick_ms: 0,
            });
        }

        let uncommitted = &full_pcm_16k[self.committed_sample_offset..];
        let uncommitted_secs = uncommitted.len() as f64 / SAMPLE_RATE as f64;
        let rms_thold = self.voice_rms_threshold();

        // 1. Check whether a completed clause is ready to commit on a natural >= 1,050ms pause.
        if uncommitted_secs >= self.config.min_clause_secs
            && let Some(split_rel_samples) = self.find_commit_boundary(engine, uncommitted)
        {
            let clause_pcm = self.prepare_pcm(&uncommitted[..split_rel_samples]);
            if estimate_voiced_ms_with_threshold(&clause_pcm, rms_thold)
                >= self.config.min_tail_voiced_ms
            {
                let prompt = self.build_continuity_prompt();
                let req = self.build_transcription_request(clause_pcm, prompt, false);
                let res = engine.transcribe_request(&req)?;
                self.lock_language_if_valid(&res.detected_lang);
                self.total_commit_ms = self.total_commit_ms.saturating_add(res.asr_ms);

                let offset_ms = (self.committed_sample_offset as i64 * 1000) / SAMPLE_RATE as i64;
                for mut seg in res.segments {
                    seg.start_ms += offset_ms;
                    seg.end_ms += offset_ms;
                    self.committed_timed_segments.push(seg);
                }

                self.committed_sample_offset += split_rel_samples;
                let newly_committed = if !res.text.trim().is_empty() {
                    self.committed_segments.push(res.text.trim().to_string());
                    self.commits_count += 1;
                    Some(res.text.trim().to_string())
                } else {
                    None
                };

                return Ok(IncrementalTickOutcome {
                    preview_text: Some(self.committed_text()),
                    newly_committed,
                    detected_lang: self.detected_lang.clone(),
                    asr_ms: res.asr_ms,
                    tick_ms: t0.elapsed().as_millis() as u64,
                });
            } else {
                // Leading pure silence block — advance offset cleanly without wasting ASR.
                self.committed_sample_offset += split_rel_samples;
            }
        }

        if !run_preview || uncommitted_secs < 0.6 {
            return Ok(IncrementalTickOutcome {
                preview_text: None,
                newly_committed: None,
                detected_lang: self.detected_lang.clone(),
                asr_ms: 0,
                tick_ms: t0.elapsed().as_millis() as u64,
            });
        }

        let preview_pcm = self.prepare_pcm(uncommitted);
        if !self.config.whisper_mode
            && estimate_voiced_ms_with_threshold(&preview_pcm, rms_thold) < 240
        {
            return Ok(IncrementalTickOutcome {
                preview_text: None,
                newly_committed: None,
                detected_lang: self.detected_lang.clone(),
                asr_ms: 0,
                tick_ms: t0.elapsed().as_millis() as u64,
            });
        }

        let prompt = self.build_continuity_prompt();
        let preview_opt = engine.try_transcribe_preview(
            &preview_pcm,
            self.detected_lang
                .as_deref()
                .or(self.config.language.as_deref()),
            prompt.as_deref(),
            self.config.whisper_mode,
            preview_abort,
        )?;

        let (preview_text, asr_ms) = if let Some(preview) = preview_opt {
            // Previews never lock the language: a guess from the first second or two of a
            // Danglish sentence that opens with an English word would force the whole final
            // decode into English. Committed clauses and the final pass detect it on more audio.
            let combined = stitch_clauses(&self.committed_segments, &preview.text);
            ((!combined.is_empty()).then_some(combined), preview.asr_ms)
        } else {
            (None, 0)
        };

        Ok(IncrementalTickOutcome {
            preview_text,
            newly_committed: None,
            detected_lang: self.detected_lang.clone(),
            asr_ms,
            tick_ms: t0.elapsed().as_millis() as u64,
        })
    }

    /// Stop-frame critical path: decodes ONLY the remaining uncommitted tail with safe dynamic
    /// `optimal_audio_ctx` (or `0 ms` if the tail is trailing silence after a committed clause!).
    pub fn finish(
        &mut self,
        engine: &WhisperEngine,
        final_pcm_16k: &[f32],
    ) -> Result<(TranscriptionResult, f64)> {
        let model_id = engine.active_model_id();
        let tail = if self.committed_sample_offset < final_pcm_16k.len() {
            &final_pcm_16k[self.committed_sample_offset..]
        } else {
            &[]
        };
        let tail_secs = tail.len() as f64 / SAMPLE_RATE as f64;
        let prepared_tail = self.prepare_pcm(tail);
        let rms_thold = self.voice_rms_threshold();
        let tail_voiced_ms = estimate_voiced_ms_with_threshold(&prepared_tail, rms_thold);

        if tail_voiced_ms < self.config.min_tail_voiced_ms && !self.committed_segments.is_empty() {
            return Ok((
                TranscriptionResult {
                    text: self.committed_text(),
                    segments: self.committed_timed_segments.clone(),
                    detected_lang: self
                        .detected_lang
                        .clone()
                        .unwrap_or_else(|| "da".to_string()),
                    asr_ms: 0,
                    audio_ctx: optimal_audio_ctx(tail_secs),
                    model_id,
                },
                tail_secs,
            ));
        }

        // Whisper Mode safety guarantee: NEVER drop a full PTT stream purely on RMS if >= 1600 samples!
        let should_skip_tail = if self.config.whisper_mode {
            prepared_tail.is_empty()
                || (prepared_tail.len() < WHISPER_MIN_PTT_SAMPLES && tail_voiced_ms < 50)
        } else {
            prepared_tail.is_empty() || tail_voiced_ms < 50
        };

        if should_skip_tail {
            return Ok((
                TranscriptionResult {
                    text: self.committed_text(),
                    segments: self.committed_timed_segments.clone(),
                    detected_lang: self
                        .detected_lang
                        .clone()
                        .unwrap_or_else(|| "da".to_string()),
                    asr_ms: 0,
                    audio_ctx: optimal_audio_ctx(tail_secs),
                    model_id,
                },
                tail_secs,
            ));
        }

        let prompt = self.build_continuity_prompt();
        // In Whisper Mode, bypass Silero VAD on < 28.0 s PTT streams (long >= 28s uses post-AGC
        // relaxed Silero VAD automatically inside `transcribe_long_audio_locked`).
        let use_vad = if self.config.whisper_mode {
            false
        } else {
            tail_secs > 15.0
        };
        let tail_req = self.build_transcription_request(prepared_tail, prompt, use_vad);

        let tail_res = engine.transcribe_request(&tail_req)?;
        self.lock_language_if_valid(&tail_res.detected_lang);

        let offset_ms = (self.committed_sample_offset as i64 * 1000) / SAMPLE_RATE as i64;
        let mut all_segments = self.committed_timed_segments.clone();
        for mut seg in tail_res.segments {
            seg.start_ms += offset_ms;
            seg.end_ms += offset_ms;
            all_segments.push(seg);
        }

        let full_text = stitch_clauses(&self.committed_segments, &tail_res.text);

        Ok((
            TranscriptionResult {
                text: full_text,
                segments: all_segments,
                detected_lang: self
                    .detected_lang
                    .clone()
                    .unwrap_or(tail_res.detected_lang),
                asr_ms: tail_res.asr_ms,
                audio_ctx: tail_res.audio_ctx,
                model_id: tail_res.model_id,
            },
            tail_secs,
        ))
    }

    fn lock_language_if_valid(&mut self, lang: &str) {
        if self.detected_lang.is_some() {
            return;
        }
        let clean = lang.trim();
        if !clean.is_empty() && clean != "auto" {
            let mapped = if clean == "no" || clean == "nn" {
                "da"
            } else {
                clean
            };
            self.detected_lang = Some(mapped.to_string());
        }
    }

    fn build_continuity_prompt(&self) -> Option<String> {
        let base = self
            .config
            .initial_prompt
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty());

        if self.committed_segments.is_empty() {
            return base.map(str::to_string).or_else(|| {
                self.detected_lang
                    .as_deref()
                    .map(|l| default_dictation_prompt(l).to_string())
            });
        }

        let committed_all = self.committed_text();
        let words: Vec<&str> = committed_all.split_whitespace().collect();
        let tail_words = if words.len() > 16 {
            words[words.len() - 16..].join(" ")
        } else {
            committed_all
        };

        match base {
            Some(b) => Some(format!("{b} {tail_words}")),
            None => Some(tail_words),
        }
    }

    fn find_commit_boundary(&self, engine: &WhisperEngine, uncommitted: &[f32]) -> Option<usize> {
        let total_secs = uncommitted.len() as f64 / SAMPLE_RATE as f64;
        let pause_secs = f64::from(self.config.pause_commit_ms) / 1000.0;
        let min_clause_secs = self.config.min_clause_secs;

        // 1. In Whisper Mode, bypass Silero VAD on < 28.0 s PTT streams and use low-floor RMS split.
        if !self.config.whisper_mode {
            if let Ok(Some(spans)) = engine.try_detect_vad_speech_seconds(
                uncommitted,
                self.config.vad_threshold,
                200,
                self.config.pause_commit_ms as i32,
            ) {
                if let Some(split_s) =
                    select_vad_pause_split(&spans, total_secs, min_clause_secs, pause_secs)
                {
                    let split_samples =
                        ((split_s * SAMPLE_RATE as f64) as usize).min(uncommitted.len());
                    if split_samples >= (min_clause_secs * 0.5 * SAMPLE_RATE as f64) as usize {
                        return Some(split_samples);
                    }
                }
            } else if let Some(split_samples) = find_rms_pause_split_with_threshold(
                uncommitted,
                min_clause_secs,
                pause_secs,
                self.voice_rms_threshold(),
            ) {
                return Some(split_samples);
            }
        } else if let Some(split_samples) = find_rms_pause_split_with_threshold(
            uncommitted,
            min_clause_secs,
            pause_secs,
            self.voice_rms_threshold(),
        ) {
            return Some(split_samples);
        }

        // 2. Safety valve so uncommitted audio never approaches Whisper's 30s ceiling.
        if total_secs >= self.config.max_uncommitted_secs {
            let chunks = chunk_long_audio_by_rms(uncommitted, self.config.max_uncommitted_secs);
            if let Some(&(_, end_sample)) = chunks.first()
                && end_sample > 0
                && end_sample < uncommitted.len()
            {
                return Some(end_sample);
            }
        }

        None
    }
}

pub fn select_vad_pause_split(
    spans: &[(f64, f64)],
    total_secs: f64,
    min_clause_secs: f64,
    pause_secs: f64,
) -> Option<f64> {
    if spans.is_empty() {
        return None;
    }

    if let Some(&(_, last_end)) = spans.last() {
        let trailing_silence = total_secs - last_end;
        if last_end >= min_clause_secs && trailing_silence >= pause_secs {
            return Some((last_end + trailing_silence * 0.5).min(total_secs));
        }
    }

    for pair in spans.windows(2).rev() {
        let prev_end = pair[0].1;
        let next_start = pair[1].0;
        let gap = next_start - prev_end;
        if prev_end >= min_clause_secs && gap >= pause_secs {
            return Some(prev_end + gap * 0.5);
        }
    }

    None
}

fn find_rms_pause_split_with_threshold(
    pcm_16k: &[f32],
    min_clause_secs: f64,
    pause_secs: f64,
    silence_rms: f32,
) -> Option<usize> {
    const FRAME_SAMPLES: usize = 800; // 50 ms at 16 kHz

    let min_frames = (min_clause_secs * 20.0).ceil() as usize;
    let needed_silent_frames = (pause_secs * 20.0).ceil().max(1.0) as usize;
    let total_frames = pcm_16k.len() / FRAME_SAMPLES;
    if total_frames < min_frames + needed_silent_frames {
        return None;
    }

    let mut run_len = 0usize;
    let mut best_split_frame: Option<usize> = None;

    for frame_idx in 0..total_frames {
        let slice = &pcm_16k[frame_idx * FRAME_SAMPLES..(frame_idx + 1) * FRAME_SAMPLES];
        if compute_rms(slice) < silence_rms {
            run_len += 1;
            if run_len >= needed_silent_frames {
                let pause_start = frame_idx + 1 - run_len;
                if pause_start >= min_frames {
                    best_split_frame = Some(pause_start + run_len / 2);
                }
            }
        } else {
            run_len = 0;
        }
    }

    best_split_frame.map(|f| (f * FRAME_SAMPLES).min(pcm_16k.len()))
}

pub fn estimate_voiced_ms_with_threshold(pcm_16k: &[f32], voice_rms_threshold: f32) -> u32 {
    const FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz

    let mut voiced_frames = 0u32;
    for chunk in pcm_16k.chunks_exact(FRAME_SAMPLES) {
        if compute_rms(chunk) >= voice_rms_threshold {
            voiced_frames = voiced_frames.saturating_add(1);
        }
    }
    voiced_frames.saturating_mul(20)
}

#[allow(dead_code)]
pub fn estimate_voiced_ms(pcm_16k: &[f32]) -> u32 {
    estimate_voiced_ms_with_threshold(pcm_16k, NORMAL_VOICE_RMS_THRESHOLD)
}

pub fn stitch_clauses(committed: &[String], tail: &str) -> String {
    let mut out = String::new();
    for clause in committed
        .iter()
        .map(String::as_str)
        .chain(std::iter::once(tail))
    {
        let piece = clause.trim();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_pause_thresholds_ignore_short_thinking_pauses_and_commit_long_pauses() {
        let cfg = IncrementalConfig::default();
        assert!((cfg.min_clause_secs - 6.5).abs() < 1e-6);
        assert_eq!(cfg.pause_commit_ms, 1_050);

        let sess = IncrementalAsrSession::new(cfg);

        // 7.0s speech + 750ms thinking pause -> MUST NOT trigger clause commit!
        let mut short_pause = vec![0.1_f32; 7 * SAMPLE_RATE];
        short_pause.extend(std::iter::repeat_n(0.0_f32, (SAMPLE_RATE * 750) / 1000));
        assert!(!sess.has_rms_pause_ready(&short_pause));

        // 4.0s speech + 1,200ms pause (< 6.5s min_clause_secs) -> MUST NOT trigger clause commit!
        let mut too_short_clause = vec![0.1_f32; 4 * SAMPLE_RATE];
        too_short_clause.extend(std::iter::repeat_n(0.0_f32, (SAMPLE_RATE * 1200) / 1000));
        assert!(!sess.has_rms_pause_ready(&too_short_clause));

        // 7.0s speech + 1,150ms genuine sentence break -> DOES trigger clause commit!
        let mut long_pause = vec![0.1_f32; 7 * SAMPLE_RATE];
        long_pause.extend(std::iter::repeat_n(0.0_f32, (SAMPLE_RATE * 1150) / 1000));
        assert!(sess.has_rms_pause_ready(&long_pause));
    }

    #[test]
    fn whisper_mode_lowers_rms_threshold_and_respects_preconditioned_flag() {
        // Quiet -54 dBFS whisper signal (~0.002 RMS): below normal 0.003, above whisper 0.0008
        let quiet_whisper = vec![0.002_f32; SAMPLE_RATE];
        assert_eq!(
            estimate_voiced_ms_with_threshold(&quiet_whisper, NORMAL_VOICE_RMS_THRESHOLD),
            0
        );
        assert!(
            estimate_voiced_ms_with_threshold(&quiet_whisper, WHISPER_VOICE_RMS_THRESHOLD) >= 900
        );

        // Preconditioned=true skips server-side AGC/HPF verbatim
        let precond_sess = IncrementalAsrSession::new(IncrementalConfig {
            whisper_mode: true,
            preconditioned: true,
            ..IncrementalConfig::default()
        });
        assert_eq!(precond_sess.prepare_pcm(&quiet_whisper), quiet_whisper);
    }
}
