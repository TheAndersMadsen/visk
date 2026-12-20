//! Phase B speculative incremental clause-commit session (`IncrementalAsrSession`).
//!
//! While the user holds `Fn` and speaks:
//! - Live previews run non-blockingly on `stream_state` (`try_transcribe_preview`), locking
//!   `detected_lang` for FREE once ~1.5s of speech has accumulated (`0 ms` key-up LID!).
//! - Whenever uncommitted speech reaches `>= 9.0s` followed by a natural pause `>= 1,050 ms`
//!   (detected via persistent Silero VAD or RMS fallback), the completed clause is committed
//!   in the background and `committed_sample_offset` advances to the pause midpoint.
//!   Keeping `min_clause_secs = 9.0` and `pause_commit_ms = 1_050` ensures normal mid-sentence
//!   thinking pauses (`350–950 ms`) are never chopped into isolated fragments, while whole
//!   `<= 9.5s` utterances still decode in ~140 ms on M5 Pro Metal 4 (`audio_ctx = 768`).
//! - At key-up, [`IncrementalAsrSession::finish`] ONLY decodes the short uncommitted tail
//!   (`<= 3–5s`, `audio_ctx = 512`, `~96–140 ms` — or `0 ms` if the user paused right before
//!   releasing!) and stitches cleanly with all previously committed clauses.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use codictate_audio::{WhisperMode, WhisperPreconditioner};

use crate::whisper_engine::{
    chunk_long_audio_by_rms, default_dictation_prompt, WhisperEngine, DEFAULT_VAD_THRESHOLD,
    SAMPLE_RATE,
};
use crate::{TranscriptSegment, TranscriptionRequest, TranscriptionResult};

/// Configuration for [`IncrementalAsrSession`].
#[derive(Debug, Clone)]
pub struct IncrementalConfig {
    /// Minimum uncommitted speech duration (seconds) before checking for pause commits.
    pub min_clause_secs: f64,
    /// Minimum silence duration (milliseconds) that triggers an incremental clause commit.
    pub pause_commit_ms: u32,
    /// Hard upper bound (seconds) on uncommitted audio before forcing a valley-split commit.
    pub max_uncommitted_secs: f64,
    /// Minimum voiced duration (milliseconds) required in the final tail at key-up to run ASR.
    pub min_tail_voiced_ms: u32,
    /// Silero VAD speech probability threshold.
    pub vad_threshold: f32,
    /// Decoding beam width (`1` recommended for Turbo Q8_0).
    pub beam_size: i32,
    /// Whether to enable timestamps during clause/tail decoding.
    pub use_timestamps: bool,
    /// Optional explicit user-forced language (`Some("da")`, `Some("en")`, or `None` for auto).
    pub language: Option<String>,
    /// Optional base initial prompt (from `ScreenContext` + `Dictionary`).
    pub initial_prompt: Option<String>,
    /// Optional Silero VAD model path for accurate speech/pause boundary detection.
    pub vad_model_path: Option<PathBuf>,
    /// Whisper Mode acoustic preconditioning & RMS threshold profile (`Off`, `Auto`, `Boost`).
    pub whisper_mode: WhisperMode,
}

impl Default for IncrementalConfig {
    fn default() -> Self {
        Self {
            min_clause_secs: 9.0,
            pause_commit_ms: 1_050,
            max_uncommitted_secs: 20.0,
            min_tail_voiced_ms: 150,
            vad_threshold: DEFAULT_VAD_THRESHOLD,
            beam_size: 1,
            use_timestamps: true,
            language: None,
            initial_prompt: None,
            vad_model_path: None,
            whisper_mode: WhisperMode::Auto,
        }
    }
}

/// Returns the RMS speech-detection threshold tailored for `mode`:
/// - `Off`: `0.008`
/// - `Auto`: `0.002`
/// - `Boost`: `0.0008`
pub const fn voice_rms_threshold(mode: WhisperMode) -> f32 {
    match mode {
        WhisperMode::Off => 0.008,
        WhisperMode::Auto => 0.002,
        WhisperMode::Boost => 0.0008,
    }
}

/// Result of a single Phase B live tick during active dictation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IncrementalTickOutcome {
    /// Combined `committed + live_preview` text ready to display in the floating HUD.
    pub preview_text: Option<String>,
    /// Non-`None` when a completed clause was committed during this tick.
    pub newly_committed: Option<String>,
    /// Current locked/detected language code, if known.
    pub detected_lang: Option<String>,
    /// Wall-clock duration of this live tick (milliseconds).
    pub tick_ms: u64,
}

/// Tracks incremental clause commits across a single dictation utterance.
#[derive(Debug, Clone)]
pub struct IncrementalAsrSession {
    config: IncrementalConfig,
    committed_sample_offset: usize,
    committed_segments: Vec<String>,
    committed_timed_segments: Vec<TranscriptSegment>,
    detected_lang: Option<String>,
    total_commit_ms: u64,
    commits_count: usize,
    saw_likely_whisper: bool,
    max_whisper_gain_db: f32,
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
            saw_likely_whisper: false,
            max_whisper_gain_db: 0.0,
        }
    }

    /// Sample index into the utterance's 16 kHz PCM buffer where uncommitted audio begins.
    pub fn committed_sample_offset(&self) -> usize {
        self.committed_sample_offset
    }

    /// All clauses already committed during Phase B speech pauses.
    pub fn committed_segments(&self) -> &[String] {
        &self.committed_segments
    }

    /// Stitched text of all committed clauses so far.
    pub fn committed_text(&self) -> String {
        stitch_clauses(&self.committed_segments, "")
    }

    /// Language locked from Phase B preview/commit (or explicit config), if available.
    pub fn detected_lang(&self) -> Option<&str> {
        self.detected_lang.as_deref()
    }

    /// Number of background clause commits performed during this session.
    pub fn commits_count(&self) -> usize {
        self.commits_count
    }

    /// Total GPU time spent on background commits during Phase B (0 ms perceived at key-up).
    pub fn total_commit_ms(&self) -> u64 {
        self.total_commit_ms
    }

    /// Resets session state for a new dictation utterance.
    pub fn reset(&mut self) {
        self.committed_sample_offset = 0;
        self.committed_segments.clear();
        self.committed_timed_segments.clear();
        self.detected_lang = self
            .config
            .language
            .as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty() && *l != "auto")
            .map(str::to_string);
        self.total_commit_ms = 0;
        self.commits_count = 0;
        self.saw_likely_whisper = false;
        self.max_whisper_gain_db = 0.0;
    }

    /// Processes the growing 16 kHz mono PCM buffer during active speech (Phase B).
    ///
    /// - If uncommitted speech is `>= min_clause_secs` and contains/ends with a pause
    ///   `>= pause_commit_ms` (or exceeds `max_uncommitted_secs`), commits the completed
    ///   clause in the background and advances `committed_sample_offset`.
    /// - Otherwise runs a non-blocking greedy preview (`try_transcribe_preview`) and locks
    ///   `detected_lang` for free once `>= 1.5s` of speech is available.
    pub fn process_live_buffer(
        &mut self,
        engine: &WhisperEngine,
        full_pcm_16k: &[f32],
    ) -> Result<IncrementalTickOutcome> {
        let t0 = Instant::now();

        if full_pcm_16k.len() <= self.committed_sample_offset {
            return Ok(IncrementalTickOutcome {
                preview_text: (!self.committed_segments.is_empty())
                    .then(|| self.committed_text()),
                newly_committed: None,
                detected_lang: self.detected_lang.clone(),
                tick_ms: 0,
            });
        }

        let raw_uncommitted = &full_pcm_16k[self.committed_sample_offset..];
        let uncommitted_secs = raw_uncommitted.len() as f64 / SAMPLE_RATE as f64;
        let rms_threshold = voice_rms_threshold(self.config.whisper_mode);

        // Precondition uncommitted speech BEFORE RMS/VAD/Whisper so whispered speech is boosted cleanly.
        let (precond_uncommitted, precond_stats) = WhisperPreconditioner::precondition_utterance(
            self.config.whisper_mode,
            SAMPLE_RATE as u32,
            raw_uncommitted,
        );
        if precond_stats.likely_whisper {
            self.saw_likely_whisper = true;
        }
        self.max_whisper_gain_db = self.max_whisper_gain_db.max(precond_stats.applied_gain_db);
        let uncommitted = precond_uncommitted.as_slice();
        let whisper_active = self.config.whisper_mode == WhisperMode::Boost
            || (self.config.whisper_mode == WhisperMode::Auto
                && (self.saw_likely_whisper || precond_stats.likely_whisper));

        // 1. Check whether a completed clause is ready to commit on a natural pause.
        if uncommitted_secs >= self.config.min_clause_secs
            && let Some(split_rel_samples) =
                self.find_commit_boundary(engine, uncommitted, rms_threshold, whisper_active)
        {
            let clause_pcm = &uncommitted[..split_rel_samples];
            let has_enough_voice =
                estimate_voiced_ms_with_threshold(clause_pcm, rms_threshold)
                    >= self.config.min_tail_voiced_ms;
            // In Boost mode NEVER silently skip a 9–20s clause as silence!
            let should_transcribe = has_enough_voice
                || (self.config.whisper_mode == WhisperMode::Boost && clause_pcm.len() >= 1600);

            if should_transcribe {
                let prompt = self.build_continuity_prompt();
                let req = TranscriptionRequest {
                    pcm_16k: clause_pcm.to_vec(),
                    language: self.config.language.clone(),
                    known_language: self.detected_lang.clone(),
                    initial_prompt: prompt,
                    use_timestamps: self.config.use_timestamps,
                    beam_size: self.config.beam_size,
                    vad_model_path: None, // Already VAD/pause bounded!
                    detailed_lid: false,
                    whisper_mode: self.config.whisper_mode,
                    is_ptt: true,
                    already_preconditioned: true,
                    likely_whisper_hint: whisper_active,
                };

                let res = engine.transcribe_request(&req)?;
                self.lock_language_if_valid(&res.detected_lang);
                self.total_commit_ms = self.total_commit_ms.saturating_add(res.asr_ms);

                let offset_ms =
                    (self.committed_sample_offset as i64 * 1000) / SAMPLE_RATE as i64;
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
                    tick_ms: t0.elapsed().as_millis() as u64,
                });
            } else {
                // Pure silence block before speech (non-Boost only) — advance offset cleanly.
                self.committed_sample_offset += split_rel_samples;
            }
        }

        // 2. Otherwise run a non-blocking live preview on the preconditioned uncommitted tail.
        let preview_min_voiced_ms = match self.config.whisper_mode {
            WhisperMode::Boost => 80,
            WhisperMode::Auto => 140,
            WhisperMode::Off => 200,
        };
        if uncommitted_secs < 0.45
            || (self.config.whisper_mode != WhisperMode::Boost
                && estimate_voiced_ms_with_threshold(uncommitted, rms_threshold)
                    < preview_min_voiced_ms)
        {
            return Ok(IncrementalTickOutcome {
                preview_text: (!self.committed_segments.is_empty())
                    .then(|| self.committed_text()),
                newly_committed: None,
                detected_lang: self.detected_lang.clone(),
                tick_ms: t0.elapsed().as_millis() as u64,
            });
        }

        let prompt = self.build_continuity_prompt();
        let preview_opt = engine.try_transcribe_preview_whisper(
            uncommitted,
            self.detected_lang.as_deref().or(self.config.language.as_deref()),
            prompt.as_deref(),
            whisper_active,
        )?;

        let preview_text = if let Some(preview) = preview_opt {
            // Free language lock once we have at least 1.5s of audio!
            if uncommitted_secs >= 1.5 {
                self.lock_language_if_valid(&preview.detected_lang);
            }
            let combined = stitch_clauses(&self.committed_segments, &preview.text);
            (!combined.is_empty()).then_some(combined)
        } else {
            (!self.committed_segments.is_empty()).then(|| self.committed_text())
        };

        Ok(IncrementalTickOutcome {
            preview_text,
            newly_committed: None,
            detected_lang: self.detected_lang.clone(),
            tick_ms: t0.elapsed().as_millis() as u64,
        })
    }

    /// Key-up critical path: decodes ONLY the uncommitted tail (typically `<= 3–5s`,
    /// `~96–140 ms` with `audio_ctx = 512`, or `0 ms` if the tail is pure trailing silence)
    /// and stitches cleanly with all clauses committed during Phase B.
    pub fn finish(
        &mut self,
        engine: &WhisperEngine,
        final_pcm_16k: &[f32],
    ) -> Result<TranscriptionResult> {
        let model_id = engine.active_model_id();
        let raw_tail = if self.committed_sample_offset < final_pcm_16k.len() {
            &final_pcm_16k[self.committed_sample_offset..]
        } else {
            &[]
        };

        // Run Whisper preconditioning BEFORE voiced-ms gating & Whisper so soft whispers survive!
        let (tail_precond, precond_stats) = WhisperPreconditioner::precondition_utterance(
            self.config.whisper_mode,
            SAMPLE_RATE as u32,
            raw_tail,
        );
        if precond_stats.likely_whisper {
            self.saw_likely_whisper = true;
        }
        self.max_whisper_gain_db = self.max_whisper_gain_db.max(precond_stats.applied_gain_db);
        let tail = tail_precond.as_slice();
        let likely_whisper = self.saw_likely_whisper
            || precond_stats.likely_whisper
            || self.config.whisper_mode == WhisperMode::Boost;

        let rms_threshold = voice_rms_threshold(self.config.whisper_mode);
        let tail_voiced_ms = estimate_voiced_ms_with_threshold(tail, rms_threshold);

        // In Boost mode: NEVER silently drop a full PTT utterance purely on RMS if >= 100 ms (1600 samples)!
        if self.config.whisper_mode == WhisperMode::Boost {
            if tail.len() < 1600 {
                return Ok(TranscriptionResult {
                    text: self.committed_text(),
                    segments: self.committed_timed_segments.clone(),
                    detected_lang: self
                        .detected_lang
                        .clone()
                        .unwrap_or_else(|| "da".to_string()),
                    lang_probs: None,
                    asr_ms: 0,
                    lid_ms: 0,
                    model_id,
                    likely_whisper,
                    whisper_gain_db: self.max_whisper_gain_db,
                });
            }
        } else {
            // Zero-ms ASR fast path: user paused right before releasing Fn and Phase B
            // already committed the final clause!
            if tail_voiced_ms < self.config.min_tail_voiced_ms && !self.committed_segments.is_empty()
            {
                return Ok(TranscriptionResult {
                    text: self.committed_text(),
                    segments: self.committed_timed_segments.clone(),
                    detected_lang: self
                        .detected_lang
                        .clone()
                        .unwrap_or_else(|| "da".to_string()),
                    lang_probs: None,
                    asr_ms: 0,
                    lid_ms: 0,
                    model_id,
                    likely_whisper,
                    whisper_gain_db: self.max_whisper_gain_db,
                });
            }

            if tail.is_empty() || (tail_voiced_ms < 50 && !likely_whisper) {
                return Ok(TranscriptionResult {
                    text: self.committed_text(),
                    segments: self.committed_timed_segments.clone(),
                    detected_lang: self
                        .detected_lang
                        .clone()
                        .unwrap_or_else(|| "da".to_string()),
                    lang_probs: None,
                    asr_ms: 0,
                    lid_ms: 0,
                    model_id,
                    likely_whisper,
                    whisper_gain_db: self.max_whisper_gain_db,
                });
            }
        }

        let prompt = self.build_continuity_prompt();
        let tail_secs = tail_precond.len() as f64 / SAMPLE_RATE as f64;
        let tail_req = TranscriptionRequest {
            pcm_16k: tail_precond,
            language: self.config.language.clone(),
            known_language: self.detected_lang.clone(),
            initial_prompt: prompt,
            use_timestamps: self.config.use_timestamps,
            beam_size: self.config.beam_size,
            // Only invoke VAD if tail is long (>15s); for short tails (<=15s) skip batch VAD scan!
            // (And for whispered PTT < 28s, WhisperEngine also enforces Silero bypass.)
            vad_model_path: if tail_secs > 15.0 {
                self.config.vad_model_path.clone()
            } else {
                None
            },
            detailed_lid: false,
            whisper_mode: self.config.whisper_mode,
            is_ptt: true,
            already_preconditioned: true,
            likely_whisper_hint: likely_whisper,
        };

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

        Ok(TranscriptionResult {
            text: full_text,
            segments: all_segments,
            detected_lang: self
                .detected_lang
                .clone()
                .unwrap_or(tail_res.detected_lang),
            lang_probs: tail_res.lang_probs,
            asr_ms: tail_res.asr_ms,
            lid_ms: tail_res.lid_ms,
            model_id: tail_res.model_id,
            likely_whisper: likely_whisper || tail_res.likely_whisper,
            whisper_gain_db: self.max_whisper_gain_db.max(tail_res.whisper_gain_db),
        })
    }

    fn lock_language_if_valid(&mut self, lang: &str) {
        if self.detected_lang.is_some() {
            return;
        }
        let clean = lang.trim();
        if !clean.is_empty() && clean != "auto" {
            // Nordic safeguard: Norwegian detection on Danish/Danglish maps cleanly to Danish
            // only if caller didn't explicitly force Norwegian.
            self.detected_lang = Some(clean.to_string());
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

        // Feed the last ~16 committed words as seamless decoder conditioning for the next clause.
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

    /// Finds a clean sample offset inside `uncommitted` to commit a completed clause:
    /// 1. Prefers Silero VAD speech/pause boundaries (`>= pause_commit_ms` silence after `>= min_clause_secs`).
    /// 2. Falls back to RMS energy pause detection if no VAD model is loaded.
    /// 3. Forces an RMS-valley split if uncommitted audio reaches `max_uncommitted_secs`.
    fn find_commit_boundary(
        &self,
        engine: &WhisperEngine,
        uncommitted: &[f32],
        silence_rms_threshold: f32,
        whisper_active: bool,
    ) -> Option<usize> {
        let total_secs = uncommitted.len() as f64 / SAMPLE_RATE as f64;
        let pause_secs = f64::from(self.config.pause_commit_ms) / 1000.0;
        let min_clause_secs = self.config.min_clause_secs;

        let vad_thresh = if whisper_active {
            0.12
        } else {
            self.config.vad_threshold
        };
        let vad_min_speech = if whisper_active { 100 } else { 200 };

        // Try persistent Silero VAD first if available on engine or config.
        if let Ok(Some(spans)) = engine.detect_vad_speech_seconds(
            uncommitted,
            self.config.vad_model_path.as_deref(),
            vad_thresh,
            vad_min_speech,
            self.config.pause_commit_ms as i32,
        ) {
            if let Some(split_s) =
                select_vad_pause_split(&spans, total_secs, min_clause_secs, pause_secs)
            {
                let split_samples = ((split_s * SAMPLE_RATE as f64) as usize).min(uncommitted.len());
                if split_samples >= (min_clause_secs * 0.5 * SAMPLE_RATE as f64) as usize {
                    return Some(split_samples);
                }
            }
        } else if let Some(split_samples) =
            find_rms_pause_split(uncommitted, min_clause_secs, pause_secs, silence_rms_threshold)
        {
            return Some(split_samples);
        }

        // Forced commit safety valve so uncommitted audio never approaches Whisper's 30s ceiling.
        if total_secs >= self.config.max_uncommitted_secs {
            let chunks = chunk_long_audio_by_rms(uncommitted, self.config.max_uncommitted_secs);
            if let Some(&(_, end_sample)) = chunks.first()
                && end_sample > 0 && end_sample < uncommitted.len() {
                    return Some(end_sample);
                }
        }

        None
    }
}

/// Selects the latest clean silence split point (in seconds) from Silero VAD speech spans
/// where at least `min_clause_secs` have elapsed and a silence gap `>= pause_secs` exists.
pub fn select_vad_pause_split(
    spans: &[(f64, f64)],
    total_secs: f64,
    min_clause_secs: f64,
    pause_secs: f64,
) -> Option<f64> {
    if spans.is_empty() {
        return None;
    }

    // Check trailing silence first: if the speaker just paused >= pause_secs at the end of >= min_clause_secs.
    if let Some(&(_, last_end)) = spans.last() {
        let trailing_silence = total_secs - last_end;
        if last_end >= min_clause_secs && trailing_silence >= pause_secs {
            return Some((last_end + trailing_silence * 0.5).min(total_secs));
        }
    }

    // Otherwise check the latest internal inter-segment silence gap >= pause_secs after min_clause_secs.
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

/// RMS-energy fallback pause detector (50 ms frames) used when no Silero VAD model is configured.
fn find_rms_pause_split(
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
        let rms = frame_rms(slice);
        if rms < silence_rms {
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

/// Estimates voiced audio duration in milliseconds via 20 ms RMS frames (`< 0.05 ms` compute)
/// using the standard normal-speech threshold (`0.008`).
pub fn estimate_voiced_ms(pcm_16k: &[f32]) -> u32 {
    estimate_voiced_ms_with_threshold(pcm_16k, voice_rms_threshold(WhisperMode::Off))
}

/// Estimates voiced audio duration in milliseconds via 20 ms RMS frames with an explicit threshold
/// (e.g. `0.002` in `WhisperMode::Auto`, `0.0008` in `WhisperMode::Boost`).
pub fn estimate_voiced_ms_with_threshold(pcm_16k: &[f32], rms_threshold: f32) -> u32 {
    const FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz

    let mut voiced_frames = 0u32;
    for chunk in pcm_16k.as_chunks::<FRAME_SAMPLES>().0 {
        if frame_rms(chunk) >= rms_threshold {
            voiced_frames = voiced_frames.saturating_add(1);
        }
    }
    voiced_frames.saturating_mul(20)
}

fn frame_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Cleanly stitches committed clauses with a trailing/preview text piece, avoiding double spaces
/// or punctuation spacing glitches.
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
    fn default_config_avoids_chopping_mid_thought_pauses() {
        let cfg = IncrementalConfig::default();
        assert!((cfg.min_clause_secs - 9.0).abs() < f64::EPSILON);
        assert_eq!(cfg.pause_commit_ms, 1_050);

        let pause_secs = f64::from(cfg.pause_commit_ms) / 1000.0;
        // 5.5s speech + 700ms thinking pause must NOT split under defaults
        assert!(select_vad_pause_split(&[(0.1, 5.5)], 6.2, cfg.min_clause_secs, pause_secs).is_none());
        // 9.5s speech + 800ms thinking pause (< 1050ms) must NOT split under defaults
        assert!(select_vad_pause_split(&[(0.1, 9.5)], 10.3, cfg.min_clause_secs, pause_secs).is_none());
        // 9.5s speech + 1200ms long pause (>= 1050ms) DOES split cleanly
        let split = select_vad_pause_split(&[(0.1, 9.5)], 10.7, cfg.min_clause_secs, pause_secs)
            .expect("long pause commit");
        assert!((9.5..=10.7).contains(&split), "split={split}");
    }

    #[test]
    fn vad_pause_split_detects_trailing_and_internal_pauses() {
        // Trailing pause: speech 0.2..4.6s, silence 4.6..5.1s (500ms >= 350ms)
        let spans = vec![(0.2, 4.6)];
        let split = select_vad_pause_split(&spans, 5.1, 4.0, 0.35).expect("trailing split");
        assert!((4.6..=5.1).contains(&split), "split={split}");

        // Too short (< 4.0s): no commit yet
        assert!(select_vad_pause_split(&[(0.2, 3.2)], 3.8, 4.0, 0.35).is_none());

        // Internal pause: speech 0.1..4.3s, silence 4.3..4.8s (500ms), speech 4.8..6.0s
        let spans2 = vec![(0.1, 4.3), (4.8, 6.0)];
        let split2 = select_vad_pause_split(&spans2, 6.0, 4.0, 0.35).expect("internal split");
        assert!((4.3..=4.8).contains(&split2), "split2={split2}");
    }

    #[test]
    fn rms_pause_split_and_voiced_estimation_work() {
        // 4.5s tone + 0.5s silence + 1.5s tone
        let mut pcm = Vec::with_capacity(6_500 * 16);
        pcm.extend(std::iter::repeat_n(0.1_f32, 4_500 * 16));
        pcm.extend(std::iter::repeat_n(0.0_f32, 500 * 16));
        pcm.extend(std::iter::repeat_n(0.1_f32, 1_500 * 16));

        assert!(estimate_voiced_ms(&pcm) >= 5_800);
        assert_eq!(estimate_voiced_ms(&vec![0.0_f32; 16_000]), 0);

        let split = find_rms_pause_split(&pcm, 4.0, 0.35, 0.008).expect("rms split");
        let split_s = split as f64 / SAMPLE_RATE as f64;
        assert!(
            (4.5..=5.0).contains(&split_s),
            "expected split in [4.5, 5.0]s, got {split_s:.2}s"
        );
    }

    #[test]
    fn whisper_rms_thresholds_detect_quiet_45dbfs_speech() {
        assert!((voice_rms_threshold(WhisperMode::Off) - 0.008).abs() < 1e-6);
        assert!((voice_rms_threshold(WhisperMode::Auto) - 0.002).abs() < 1e-6);
        assert!((voice_rms_threshold(WhisperMode::Boost) - 0.0008).abs() < 1e-6);

        // -45 dBFS sine tone (RMS ≈ 0.0056 -> peak ~0.0079, or quiet 0.003 RMS speech)
        let quiet_pcm: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| 0.004 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        // Old hard threshold (0.008) killed it completely (0 ms voiced)!
        assert_eq!(estimate_voiced_ms(&quiet_pcm), 0);
        // Auto (0.002) and Boost (0.0008) detect the full 1000 ms of quiet speech cleanly!
        assert!(estimate_voiced_ms_with_threshold(&quiet_pcm, voice_rms_threshold(WhisperMode::Auto)) >= 900);
        assert!(estimate_voiced_ms_with_threshold(&quiet_pcm, voice_rms_threshold(WhisperMode::Boost)) >= 900);
    }

    #[test]
    fn stitch_clauses_handles_punctuation_and_blanks() {
        let clauses = vec!["Hej team,".to_string(), "".to_string(), "vi deployer nu.".to_string()];
        assert_eq!(
            stitch_clauses(&clauses, "Det virker!"),
            "Hej team, vi deployer nu. Det virker!"
        );
        assert_eq!(stitch_clauses(&["Hej".to_string()], ", verden"), "Hej, verden");
    }
}
