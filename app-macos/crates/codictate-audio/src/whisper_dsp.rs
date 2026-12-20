//! Whisper Mode DSP preconditioner for soft/whispered speech on macOS microphones.
//!
//! Solves the classic Whisper mel-spectrogram failure mode on quiet speech:
//! - 90 Hz 4th-order Butterworth high-pass filter removes DC, HVAC rumble, and chassis thumps.
//! - 20–25 ms raised-cosine edge fades eliminate Fn-key press/release transients.
//! - Transient-immune active-frame RMS AGC boosts whispered speech (-30..-55 dBFS) toward
//!   -18 dBFS without being starved by isolated clicks or breath pops.
//! - Noise-floor freeze prevents pure room-tone silence from being amplified into hiss hallucinations.
//! - 5 ms lookahead C1-continuous `tanh` soft-limiter (ceiling -6 dBFS) keeps spikes below
//!   Whisper's `max_mel - 8.0` floor while leaving normal -18 dBFS speech completely linear.

use std::collections::VecDeque;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::resampler::TARGET_SAMPLE_RATE;

/// User-facing Whisper Mode DSP profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WhisperMode {
    /// Complete DSP bypass — raw 16 kHz mono audio passes through unchanged.
    Off,
    /// Adaptive whisper-friendly conditioning (90 Hz HPF, up to +18 dB noise-gated AGC, -6 dBFS limiter).
    #[default]
    Auto,
    /// High-sensitivity whisper boost (90 Hz HPF, up to +30 dB AGC, lower noise gate for -45..-55 dBFS whispers).
    Boost,
}

/// Configuration for [`WhisperPreconditioner`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhisperDspConfig {
    pub mode: WhisperMode,
    pub sample_rate: u32,
    pub hpf_hz: f32,
    pub target_rms_dbfs: f32,
    pub max_gain_db: f32,
    pub limiter_ceiling_dbfs: f32,
    pub lookahead_ms: f32,
    pub edge_fade_ms: f32,
}

impl WhisperDspConfig {
    /// Returns the calibrated preset configuration for `mode` at `sample_rate` Hz.
    pub fn for_mode(mode: WhisperMode, sample_rate: u32) -> Self {
        let sample_rate = sample_rate.max(1);
        match mode {
            WhisperMode::Off => Self {
                mode,
                sample_rate,
                hpf_hz: 0.0,
                target_rms_dbfs: -18.0,
                max_gain_db: 0.0,
                limiter_ceiling_dbfs: -0.5,
                lookahead_ms: 0.0,
                edge_fade_ms: 0.0,
            },
            WhisperMode::Auto => Self {
                mode,
                sample_rate,
                hpf_hz: 90.0,
                target_rms_dbfs: -18.0,
                max_gain_db: 18.0,
                limiter_ceiling_dbfs: -6.0,
                lookahead_ms: 5.0,
                edge_fade_ms: 20.0,
            },
            WhisperMode::Boost => Self {
                mode,
                sample_rate,
                hpf_hz: 90.0,
                target_rms_dbfs: -18.0,
                max_gain_db: 30.0,
                limiter_ceiling_dbfs: -6.0,
                lookahead_ms: 5.0,
                edge_fade_ms: 25.0,
            },
        }
    }
}

impl Default for WhisperDspConfig {
    fn default() -> Self {
        Self::for_mode(WhisperMode::Auto, TARGET_SAMPLE_RATE)
    }
}

/// Telemetry emitted by [`WhisperPreconditioner`] processing passes.
#[derive(Debug, Clone, Copy, Default)]
pub struct PreconditionStats {
    pub input_rms: f32,
    pub output_rms: f32,
    pub applied_gain_db: f32,
    pub noise_floor_rms: f32,
    pub peak_limited_samples: usize,
    pub likely_whisper: bool,
}

/// Second-order IIR biquad high-pass filter using Direct Form II Transposed (`f64` state).
#[derive(Debug, Clone)]
pub(crate) struct BiquadHighPass {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadHighPass {
    pub(crate) fn new(sample_rate: u32, cutoff_hz: f64, q: f64) -> Self {
        let sr = sample_rate.max(1) as f64;
        let fc = cutoff_hz.clamp(5.0, 0.45 * sr);
        let omega = 2.0 * PI * fc / sr;
        let sin_w = omega.sin();
        let cos_w = omega.cos();
        let alpha = sin_w / (2.0 * q);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w) * 0.5) / a0;
        let b1 = (-(1.0 + cos_w)) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub(crate) fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    pub(crate) fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// 4th-order Butterworth high-pass filter (two cascaded biquad sections, -24 dB/oct).
#[derive(Debug, Clone)]
struct Butterworth4HighPass {
    stage1: BiquadHighPass,
    stage2: BiquadHighPass,
}

impl Butterworth4HighPass {
    fn new(sample_rate: u32, cutoff_hz: f64) -> Self {
        // Exact 4th-order Butterworth pole Q values:
        // Q1 = 1 / (2 cos(pi/8)), Q2 = 1 / (2 cos(3*pi/8))
        const Q1: f64 = 0.541_196_100_146_197;
        const Q2: f64 = 1.306_562_964_876_376_6;
        Self {
            stage1: BiquadHighPass::new(sample_rate, cutoff_hz, Q1),
            stage2: BiquadHighPass::new(sample_rate, cutoff_hz, Q2),
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.stage2.process(self.stage1.process(x as f64));
        y as f32
    }

    fn reset(&mut self) {
        self.stage1.reset();
        self.stage2.reset();
    }
}

/// Zero-allocation fixed-capacity lookahead soft-limiter for streaming chunks.
#[derive(Debug, Clone)]
struct StreamingLookaheadLimiter {
    ceiling: f32,
    knee: f32,
    delay_buf: Vec<f32>,
    delay_pos: usize,
    /// Circular monotonic max deque storing `(sample_index, abs_value)`.
    deque_idx: Vec<u64>,
    deque_val: Vec<f32>,
    deque_head: usize,
    deque_len: usize,
    sample_index: u64,
    gain_env: f32,
    atk_alpha: f32,
    rel_alpha: f32,
}

impl StreamingLookaheadLimiter {
    fn new(sample_rate: u32, ceiling_dbfs: f32, lookahead_ms: f32) -> Self {
        let sr = sample_rate.max(1) as f32;
        let ceiling = db_to_linear(ceiling_dbfs).clamp(0.05, 0.99);
        // Linear passband up to 78% of ceiling (~-8.16 dBFS for -6 dBFS ceiling) so normal
        // -18 dBFS speech passes with exact unity gain and 0% harmonic distortion.
        let knee = ceiling * 0.78;
        let delay_len = ((lookahead_ms.max(0.0) / 1000.0) * sr).round() as usize;
        let deque_cap = delay_len.saturating_add(2);

        let atk_alpha = if delay_len > 0 {
            1.0 - (-4.5 / (delay_len as f32)).exp()
        } else {
            1.0
        };
        let rel_samples = (0.035 * sr).max(1.0);
        let rel_alpha = 1.0 - (-1.0 / rel_samples).exp();

        Self {
            ceiling,
            knee,
            delay_buf: vec![0.0; delay_len],
            delay_pos: 0,
            deque_idx: vec![0; deque_cap],
            deque_val: vec![0.0; deque_cap],
            deque_head: 0,
            deque_len: 0,
            sample_index: 0,
            gain_env: 1.0,
            atk_alpha,
            rel_alpha,
        }
    }

    fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.delay_pos = 0;
        self.deque_head = 0;
        self.deque_len = 0;
        self.sample_index = 0;
        self.gain_env = 1.0;
    }

    #[inline]
    fn process_sample(&mut self, input: f32) -> (f32, bool) {
        let x = sanitize(input);
        let delay_len = self.delay_buf.len();

        let (delayed, lookahead_peak) = if delay_len == 0 {
            (x, x.abs())
        } else {
            let cap = self.deque_idx.len();
            let cur_idx = self.sample_index;
            let mag = x.abs();

            // Pop smaller values from back of monotonic deque.
            while self.deque_len > 0 {
                let back_pos = (self.deque_head + self.deque_len - 1) % cap;
                if self.deque_val[back_pos] <= mag {
                    self.deque_len -= 1;
                } else {
                    break;
                }
            }
            // Push current sample at back.
            let push_pos = (self.deque_head + self.deque_len) % cap;
            self.deque_idx[push_pos] = cur_idx;
            self.deque_val[push_pos] = mag;
            self.deque_len += 1;

            // Expire entries older than `delay_len` samples.
            let min_valid_idx = cur_idx.saturating_sub(delay_len as u64);
            while self.deque_len > 0 && self.deque_idx[self.deque_head] < min_valid_idx {
                self.deque_head = (self.deque_head + 1) % cap;
                self.deque_len -= 1;
            }

            let peak = self.deque_val[self.deque_head];
            let out_delayed = self.delay_buf[self.delay_pos];
            self.delay_buf[self.delay_pos] = x;
            self.delay_pos += 1;
            if self.delay_pos >= delay_len {
                self.delay_pos = 0;
            }
            self.sample_index = cur_idx.wrapping_add(1);
            (out_delayed, peak)
        };

        let target_gain = if lookahead_peak > self.knee {
            soft_limit_magnitude(lookahead_peak, self.knee, self.ceiling) / lookahead_peak
        } else {
            1.0
        };

        if target_gain < self.gain_env {
            self.gain_env += (target_gain - self.gain_env) * self.atk_alpha;
        } else {
            self.gain_env += (target_gain - self.gain_env) * self.rel_alpha;
        }

        let scaled = delayed * self.gain_env;
        let out = soft_limit_sample(scaled, self.knee, self.ceiling);
        let limited = self.gain_env < 0.999 || scaled.abs() > self.knee;
        (out, limited)
    }
}

/// Streaming and utterance-level Whisper DSP preconditioner.
#[derive(Debug, Clone)]
pub struct WhisperPreconditioner {
    config: WhisperDspConfig,
    hpf: Option<Butterworth4HighPass>,
    limiter: StreamingLookaheadLimiter,
    noise_floor_rms: f32,
    current_gain_db: f32,
    hangover_samples: usize,
    abs_speech_floor: f32,
    gate_margin: f32,
}

impl WhisperPreconditioner {
    /// Creates a new preconditioner from an explicit [`WhisperDspConfig`].
    pub fn new(config: WhisperDspConfig) -> Self {
        let sr = config.sample_rate.max(1);
        let hpf = if config.mode != WhisperMode::Off && config.hpf_hz > 1.0 {
            Some(Butterworth4HighPass::new(sr, config.hpf_hz as f64))
        } else {
            None
        };
        let limiter =
            StreamingLookaheadLimiter::new(sr, config.limiter_ceiling_dbfs, config.lookahead_ms);
        let (abs_speech_floor, gate_margin, initial_noise_floor) = mode_gate_params(config.mode);

        Self {
            config: WhisperDspConfig {
                sample_rate: sr,
                ..config
            },
            hpf,
            limiter,
            noise_floor_rms: initial_noise_floor,
            current_gain_db: 0.0,
            hangover_samples: 0,
            abs_speech_floor,
            gate_margin,
        }
    }

    /// Creates a preconditioner with calibrated defaults for `mode` at `sample_rate` Hz.
    pub fn for_mode(mode: WhisperMode, sample_rate: u32) -> Self {
        Self::new(WhisperDspConfig::for_mode(mode, sample_rate))
    }

    /// Returns the active [`WhisperMode`].
    pub fn mode(&self) -> WhisperMode {
        self.config.mode
    }

    /// Resets all filter, AGC, noise-floor, and lookahead limiter state for a fresh utterance.
    pub fn reset(&mut self) {
        if let Some(hpf) = &mut self.hpf {
            hpf.reset();
        }
        self.limiter.reset();
        let (_, _, initial_noise_floor) = mode_gate_params(self.config.mode);
        self.noise_floor_rms = initial_noise_floor;
        self.current_gain_db = 0.0;
        self.hangover_samples = 0;
    }

    /// Zero-allocation streaming block processor for live capture, HUD metering, and interim ASR.
    pub fn process_chunk_in_place(&mut self, samples: &mut [f32]) -> PreconditionStats {
        if samples.is_empty() {
            return PreconditionStats {
                noise_floor_rms: self.noise_floor_rms,
                ..Default::default()
            };
        }

        let input_rms = compute_rms(samples);
        if self.config.mode == WhisperMode::Off {
            return PreconditionStats {
                input_rms,
                output_rms: input_rms,
                applied_gain_db: 0.0,
                noise_floor_rms: self.noise_floor_rms,
                peak_limited_samples: 0,
                likely_whisper: false,
            };
        }

        // 1. Run 90 Hz 4th-order Butterworth HPF in place.
        if let Some(hpf) = &mut self.hpf {
            for s in samples.iter_mut() {
                *s = hpf.process(sanitize(*s));
            }
        } else {
            for s in samples.iter_mut() {
                *s = sanitize(*s);
            }
        }

        // 2. Compute transient-resistant block RMS using sub-frames (zero heap allocations).
        let hpf_rms = compute_streaming_robust_rms(samples, self.config.sample_rate);
        let gate_thresh = (self.noise_floor_rms * self.gate_margin).max(self.abs_speech_floor);
        let is_active = hpf_rms >= gate_thresh;

        let sr = self.config.sample_rate as f32;
        let block_sec = (samples.len() as f32) / sr;
        let prev_gain_db = self.current_gain_db;

        if is_active {
            // Freeze noise floor while active speech/whisper is present (never adapt upward into whisper).
            self.hangover_samples = (0.25 * sr).round() as usize;
            let level_dbfs = linear_to_dbfs(hpf_rms);
            let desired_db =
                (self.config.target_rms_dbfs - level_dbfs).clamp(0.0, self.config.max_gain_db);
            let tau = if desired_db > self.current_gain_db {
                0.08
            } else {
                0.25
            };
            let alpha = 1.0 - (-block_sec / tau).exp();
            self.current_gain_db += (desired_db - self.current_gain_db) * alpha;
        } else if self.hangover_samples > 0 {
            self.hangover_samples = self.hangover_samples.saturating_sub(samples.len());
            // Hold gain steady through brief inter-word micro-pauses; allow noise floor to dip only.
            if hpf_rms < self.noise_floor_rms {
                let alpha = 1.0 - (-block_sec / 0.15).exp();
                self.noise_floor_rms =
                    (self.noise_floor_rms + (hpf_rms - self.noise_floor_rms) * alpha)
                        .clamp(1e-5, self.abs_speech_floor);
            }
        } else {
            // Sustained silence: track ambient noise floor slowly and smoothly relax gain to 0 dB
            // so room tone is never amplified into hiss.
            let nf_tau = if hpf_rms < self.noise_floor_rms {
                0.10
            } else {
                0.80
            };
            let nf_alpha = 1.0 - (-block_sec / nf_tau).exp();
            self.noise_floor_rms =
                (self.noise_floor_rms + (hpf_rms - self.noise_floor_rms) * nf_alpha)
                    .clamp(1e-5, self.abs_speech_floor);

            let rel_alpha = 1.0 - (-block_sec / 0.12).exp();
            self.current_gain_db *= 1.0 - rel_alpha;
            if self.current_gain_db < 0.05 {
                self.current_gain_db = 0.0;
            }
        }

        // 3. Apply smoothly slewed block gain + zero-alloc 5 ms lookahead soft-limiter.
        let start_gain = db_to_linear(prev_gain_db);
        let end_gain = db_to_linear(self.current_gain_db);
        let n_inv = 1.0 / (samples.len().max(1) as f32);

        let mut peak_limited_samples = 0usize;
        let mut out_sum_sq = 0.0f64;

        for (i, s) in samples.iter_mut().enumerate() {
            let t = (i as f32) * n_inv;
            let g = start_gain + (end_gain - start_gain) * t;
            let (out, limited) = self.limiter.process_sample(*s * g);
            *s = out;
            if limited {
                peak_limited_samples += 1;
            }
            out_sum_sq += (out as f64) * (out as f64);
        }

        let output_rms = (out_sum_sq / (samples.len() as f64)).sqrt() as f32;
        let likely_whisper = is_active && hpf_rms < db_to_linear(-30.0);

        PreconditionStats {
            input_rms,
            output_rms,
            applied_gain_db: self.current_gain_db,
            noise_floor_rms: self.noise_floor_rms,
            peak_limited_samples,
            likely_whisper,
        }
    }

    /// Utterance-level Whisper preconditioning pass (offline / end-of-utterance ASR pipeline).
    ///
    /// - `WhisperMode::Off`: returns cloned raw PCM and basic RMS stats (zero modification).
    /// - `Auto` / `Boost`:
    ///   1. 90 Hz 4th-order Butterworth HPF.
    ///   2. 20–25 ms raised-cosine edge fade-in/out to eliminate Fn press/release thumps.
    ///   3. Transient-immune active-frame RMS estimation + noise-floor freeze gate.
    ///   4. Zero-latency 5 ms lookahead `tanh` soft-limiter (ceiling -6 dBFS).
    pub fn precondition_utterance(
        mode: WhisperMode,
        sample_rate: u32,
        pcm: &[f32],
    ) -> (Vec<f32>, PreconditionStats) {
        if pcm.is_empty() || sample_rate == 0 {
            return (Vec::new(), PreconditionStats::default());
        }

        let input_rms = compute_rms(pcm);
        if mode == WhisperMode::Off {
            let out: Vec<f32> = pcm.to_vec();
            return (
                out,
                PreconditionStats {
                    input_rms,
                    output_rms: input_rms,
                    applied_gain_db: 0.0,
                    noise_floor_rms: 0.0,
                    peak_limited_samples: 0,
                    likely_whisper: false,
                },
            );
        }

        let cfg = WhisperDspConfig::for_mode(mode, sample_rate);
        let (abs_speech_floor, gate_margin, _) = mode_gate_params(mode);

        // 1. Apply 90 Hz 4th-order Butterworth HPF.
        let mut buf = Vec::with_capacity(pcm.len());
        let mut hpf = Butterworth4HighPass::new(cfg.sample_rate, cfg.hpf_hz as f64);
        for &s in pcm {
            buf.push(hpf.process(sanitize(s)));
        }

        // 2. Apply raised-cosine edge fade-in/out (20–25 ms) to suppress Fn press/release thumps.
        let fade_samples = ((cfg.edge_fade_ms / 1000.0) * (cfg.sample_rate as f32)).round() as usize;
        apply_cosine_edge_fades(&mut buf, fade_samples);

        // 3. Transient-immune frame analysis (20 ms frames).
        let frame_len = ((cfg.sample_rate as usize) * 20 / 1000).max(1);
        let frame_rms = compute_frame_rms(&buf, frame_len);

        // Estimate ambient noise floor robustly (handling both paused and continuous speech).
        let noise_floor_rms = estimate_utterance_noise_floor(&frame_rms, abs_speech_floor);
        let gate_thresh = (noise_floor_rms * gate_margin).max(abs_speech_floor);

        // Reject isolated 1–2 frame transient clicks/pops so they NEVER inflate speech RMS
        // or fool the silence gate into amplifying room hiss.
        let transient_mask = detect_isolated_transients(&frame_rms);

        let mut active_speech_frames: Vec<f32> = Vec::with_capacity(frame_rms.len());
        for (i, &r) in frame_rms.iter().enumerate() {
            if !transient_mask[i] && r >= gate_thresh {
                active_speech_frames.push(r);
            }
        }

        // Require sustained speech (>= 2 frames = 40 ms, or >= 1 frame for ultra-short <60 ms clips).
        let min_active_frames = if frame_rms.len() <= 3 { 1 } else { 2 };
        let has_sustained_speech = active_speech_frames.len() >= min_active_frames;

        let (applied_gain_db, likely_whisper) = if !has_sustained_speech {
            // Pure room-tone silence (or isolated Fn click in silence) -> freeze gain at 0 dB!
            (0.0f32, false)
        } else {
            active_speech_frames.sort_by(|a, b| a.total_cmp(b));

            // Exclude top outlier tail (above 2.5x median) if any residual breath-pop frame survived,
            // then compute true quadratic-mean RMS across sustained speech frames (immune to spikes,
            // exact on both flat tones and syllable-modulated speech!).
            let median_active = percentile_sorted(&active_speech_frames, 0.50);
            let outlier_cap = median_active * 2.5;
            let mut sum_sq = 0.0f64;
            let mut count = 0usize;
            for &r in &active_speech_frames {
                if r <= outlier_cap {
                    sum_sq += (r as f64) * (r as f64);
                    count += 1;
                }
            }
            let speech_rms = if count > 0 {
                (sum_sq / (count as f64)).sqrt() as f32
            } else {
                percentile_sorted(&active_speech_frames, 0.85)
            };

            let speech_dbfs = linear_to_dbfs(speech_rms);
            let gain_db = (cfg.target_rms_dbfs - speech_dbfs).clamp(0.0, cfg.max_gain_db);
            let whisper = speech_dbfs < -30.0;
            (gain_db, whisper)
        };

        // 4. Apply AGC gain.
        if applied_gain_db > 1e-3 {
            let gain_lin = db_to_linear(applied_gain_db);
            for s in &mut buf {
                *s *= gain_lin;
            }
        }

        // 5. Apply zero-latency 5 ms lookahead C1-continuous `tanh` soft-limiter (ceiling -6 dBFS).
        let peak_limited_samples = apply_utterance_lookahead_limiter(
            &mut buf,
            cfg.sample_rate,
            cfg.limiter_ceiling_dbfs,
            cfg.lookahead_ms,
        );

        let output_rms = compute_rms(&buf);

        (
            buf,
            PreconditionStats {
                input_rms,
                output_rms,
                applied_gain_db,
                noise_floor_rms,
                peak_limited_samples,
                likely_whisper,
            },
        )
    }
}

/// Returns `(abs_speech_floor_linear, gate_margin, initial_streaming_noise_floor)`.
fn mode_gate_params(mode: WhisperMode) -> (f32, f32, f32) {
    match mode {
        WhisperMode::Off => (db_to_linear(-50.0), 2.0, db_to_linear(-60.0)),
        WhisperMode::Auto => (db_to_linear(-52.0), 1.6, db_to_linear(-62.0)),
        // Lower floor (-57 dBFS) & tighter 1.4x margin so -45..-55 dBFS whispers pass cleanly
        // while -60 dBFS room tone stays strictly gated.
        WhisperMode::Boost => (db_to_linear(-57.0), 1.4, db_to_linear(-66.0)),
    }
}

fn apply_cosine_edge_fades(buf: &mut [f32], fade_samples: usize) {
    let n = buf.len();
    let fade = fade_samples.min(n / 2);
    if fade == 0 {
        return;
    }
    let inv = std::f32::consts::PI / (fade as f32);
    for i in 0..fade {
        let w = 0.5 * (1.0 - (inv * (i as f32)).cos());
        buf[i] *= w;
        buf[n - 1 - i] *= w;
    }
}

fn compute_frame_rms(pcm: &[f32], frame_len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(pcm.len().div_ceil(frame_len));
    for chunk in pcm.chunks(frame_len) {
        out.push(compute_rms(chunk));
    }
    out
}

/// Computes a robust noise floor estimate across frames, avoiding upward bias on continuous speech.
fn estimate_utterance_noise_floor(frame_rms: &[f32], abs_speech_floor: f32) -> f32 {
    if frame_rms.is_empty() {
        return 0.0;
    }
    let mut sorted = frame_rms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    let p10 = percentile_sorted(&sorted, 0.10);
    let p15 = percentile_sorted(&sorted, 0.15);
    let p50 = percentile_sorted(&sorted, 0.50);
    let p85 = percentile_sorted(&sorted, 0.85);

    // Low dynamic contrast -> either uniform room-tone silence or continuous nonstop speech.
    if p85 < p15 * 1.6 + 1e-7 {
        if p50 >= abs_speech_floor {
            // Continuous speech (including continuous -45..-55 dBFS whisper) with no pauses.
            (abs_speech_floor * 0.5).min(p10)
        } else {
            // Uniform quiet room-tone silence.
            p50
        }
    } else {
        // Normal utterance with pauses: 15th percentile tracks ambient floor accurately.
        p15.min(p85 * 0.35)
    }
}

/// Identifies isolated 1–2 frame transient clicks/pops whose RMS spikes dramatically above
/// their immediate 5-frame neighborhood median.
fn detect_isolated_transients(frame_rms: &[f32]) -> Vec<bool> {
    let n = frame_rms.len();
    let mut transient = vec![false; n];
    if n < 5 {
        return transient;
    }

    let mut neigh = [0.0f32; 5];
    for i in 0..n {
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(n - 1);
        let mut len = 0usize;
        for &val in &frame_rms[lo..=hi] {
            neigh[len] = val;
            len += 1;
        }
        neigh[..len].sort_by(|a, b| a.total_cmp(b));
        let local_med = neigh[len / 2];

        // A single- or double-frame spike > 3.5x the local 100 ms neighborhood median
        // is an isolated click / pop transient, not sustained speech.
        if frame_rms[i] > local_med * 3.5 + 1e-5 {
            transient[i] = true;
        }
    }
    transient
}

/// Zero-latency O(N) lookahead soft-limiter for complete utterances.
///
/// Linear below `0.78 * ceiling` (0% distortion on normal -18 dBFS speech), smoothly ramps gain
/// down across the `lookahead_ms` window ahead of spikes, and guarantees `|sample| <= ceiling`.
fn apply_utterance_lookahead_limiter(
    buf: &mut [f32],
    sample_rate: u32,
    ceiling_dbfs: f32,
    lookahead_ms: f32,
) -> usize {
    let n = buf.len();
    if n == 0 {
        return 0;
    }

    let sr = sample_rate.max(1) as f32;
    let ceiling = db_to_linear(ceiling_dbfs).clamp(0.05, 0.99);
    let knee = ceiling * 0.78;
    let lookahead = ((lookahead_ms.max(0.0) / 1000.0) * sr).round() as usize;

    let atk_alpha = if lookahead > 0 {
        1.0 - (-4.5 / (lookahead as f32)).exp()
    } else {
        1.0
    };
    let rel_samples = (0.035 * sr).max(1.0);
    let rel_alpha = 1.0 - (-1.0 / rel_samples).exp();

    // Pre-populate monotonic max deque for the first `lookahead` samples `[0..=lookahead]`.
    let mut deque: VecDeque<(usize, f32)> = VecDeque::with_capacity(lookahead + 2);
    let init_end = lookahead.min(n - 1);
    for (j, &s) in buf.iter().enumerate().take(init_end + 1) {
        let m = s.abs();
        while deque.back().is_some_and(|&(_, v)| v <= m) {
            deque.pop_back();
        }
        deque.push_back((j, m));
    }

    let mut gain_env = 1.0f32;
    let mut limited_count = 0usize;

    for i in 0..n {
        // Slide lookahead right edge forward to `i + lookahead`.
        let add_idx = i + lookahead;
        if add_idx > init_end && add_idx < n {
            let m = buf[add_idx].abs();
            while deque.back().is_some_and(|&(_, v)| v <= m) {
                deque.pop_back();
            }
            deque.push_back((add_idx, m));
        }
        // Expire elements left of `i`.
        while deque.front().is_some_and(|&(idx, _)| idx < i) {
            deque.pop_front();
        }

        let win_peak = deque.front().map_or(0.0, |&(_, v)| v);
        let target_gain = if win_peak > knee {
            soft_limit_magnitude(win_peak, knee, ceiling) / win_peak
        } else {
            1.0
        };

        if target_gain < gain_env {
            gain_env += (target_gain - gain_env) * atk_alpha;
        } else {
            gain_env += (target_gain - gain_env) * rel_alpha;
        }

        let scaled = buf[i] * gain_env;
        let out = soft_limit_sample(scaled, knee, ceiling);
        if gain_env < 0.999 || scaled.abs() > knee {
            limited_count += 1;
        }
        buf[i] = out;
    }

    limited_count
}

/// Zero-allocation transient-resistant RMS estimator for streaming blocks.
fn compute_streaming_robust_rms(samples: &[f32], sample_rate: u32) -> f32 {
    let sub_len = ((sample_rate as usize) * 10 / 1000).max(16);
    if samples.len() < sub_len * 3 {
        return compute_rms(samples);
    }

    // Stack-allocated median-of-subframes (up to 16 subframes) to stay 100% zero-alloc.
    let mut sub_rms = [0.0f32; 16];
    let mut count = 0usize;
    let step = (samples.len() / 16).max(sub_len);
    for chunk in samples.chunks(step) {
        if count >= sub_rms.len() {
            break;
        }
        sub_rms[count] = compute_rms(chunk);
        count += 1;
    }
    if count == 0 {
        return 0.0;
    }
    sub_rms[..count].sort_by(|a, b| a.total_cmp(b));
    // Pick 75th percentile sub-frame so an isolated single-subframe click doesn't dominate.
    let idx = ((count - 1) * 3) / 4;
    sub_rms[idx]
}

/// C1-continuous soft-knee `tanh` magnitude transfer function:
/// - Exact identity for `mag <= knee` (0% distortion below knee).
/// - Smooth `tanh` saturation approaching `ceiling` asymptotically for `mag > knee`.
#[inline]
fn soft_limit_magnitude(mag: f32, knee: f32, ceiling: f32) -> f32 {
    if mag <= knee {
        mag
    } else {
        let headroom = (ceiling - knee).max(1e-5);
        knee + headroom * ((mag - knee) / headroom).tanh()
    }
}

#[inline]
fn soft_limit_sample(x: f32, knee: f32, ceiling: f32) -> f32 {
    let mag = x.abs();
    if mag <= knee {
        x
    } else {
        x.signum() * soft_limit_magnitude(mag, knee, ceiling)
    }
}

#[inline]
fn sanitize(s: f32) -> f32 {
    if s.is_finite() { s } else { 0.0 }
}

#[inline]
pub(crate) fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let v = sanitize(s) as f64;
        sum_sq += v * v;
    }
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

#[inline]
pub(crate) fn db_to_linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

#[inline]
pub(crate) fn linear_to_dbfs(linear: f32) -> f32 {
    20.0 * linear.max(1e-7).log10()
}

fn percentile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;
    use crate::capture::LevelAnalyzer;

    /// Generates a deterministic voice-like multi-harmonic waveform scaled to exact `target_dbfs` RMS.
    fn synth_speech_at_dbfs(num_samples: usize, sample_rate: u32, target_dbfs: f32) -> Vec<f32> {
        let sr = sample_rate as f32;
        let mut pcm: Vec<f32> = (0..num_samples)
            .map(|i| {
                let t = i as f32 / sr;
                let env = 0.72 + 0.28 * (2.0 * PI * 3.8 * t).sin();
                let sig = 0.50 * (2.0 * PI * 210.0 * t).sin()
                    + 0.30 * (2.0 * PI * 520.0 * t).sin()
                    + 0.15 * (2.0 * PI * 1250.0 * t).sin()
                    + 0.05 * (2.0 * PI * 2600.0 * t).sin();
                sig * env
            })
            .collect();

        let cur_rms = compute_rms(&pcm).max(1e-9);
        let scale = db_to_linear(target_dbfs) / cur_rms;
        for s in &mut pcm {
            *s *= scale;
        }
        pcm
    }

    /// Generates deterministic pseudo-random broadband room noise scaled to exact `target_dbfs` RMS.
    fn synth_room_tone_at_dbfs(num_samples: usize, target_dbfs: f32) -> Vec<f32> {
        let mut rng: u32 = 0xCAFE_BABE;
        let mut pcm = Vec::with_capacity(num_samples);
        for _ in 0..num_samples {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((rng >> 16) as f32 / 32768.0) - 1.0;
            pcm.push(u);
        }
        let cur_rms = compute_rms(&pcm).max(1e-9);
        let scale = db_to_linear(target_dbfs) / cur_rms;
        for s in &mut pcm {
            *s *= scale;
        }
        pcm
    }

    #[test]
    fn whisper_minus45_dbfs_with_minus5_dbfs_fn_click_boosts_to_minus18_and_limits_click() {
        let sr = TARGET_SAMPLE_RATE;
        // 2.0s whispered speech at -45 dBFS + subtle -68 dBFS room floor.
        let mut pcm = synth_speech_at_dbfs(sr as usize * 2, sr, -45.0);
        let room = synth_room_tone_at_dbfs(pcm.len(), -68.0);
        for (dst, n) in pcm.iter_mut().zip(room.iter()) {
            *dst += *n;
        }

        // Inject a sharp -5 dBFS (~0.562 linear) Fn-key click burst at t = 0.50s (10 ms wide).
        let click_start = (sr as usize) / 2;
        let click_len = (sr as usize) / 100; // 10 ms = 160 samples
        let click_amp = db_to_linear(-5.0);
        for i in 0..click_len {
            let env = (-6.0 * (i as f32) / (click_len as f32)).exp();
            let ring = (2.0 * PI * 900.0 * (i as f32) / (sr as f32)).sin();
            pcm[click_start + i] += click_amp * env * ring;
        }

        // 1. Boost mode: -45 dBFS whisper must be boosted cleanly to ~-18 dBFS RMS (+27 dB),
        //    NOT starved to 1.2x by the -5 dBFS click, and the click must be soft-limited < -5 dBFS!
        let (out_boost, stats_boost) =
            WhisperPreconditioner::precondition_utterance(WhisperMode::Boost, sr, &pcm);

        assert!(stats_boost.likely_whisper, "must classify -45 dBFS speech as whisper");
        assert!(
            stats_boost.applied_gain_db > 24.0 && stats_boost.applied_gain_db <= 30.0,
            "expected ~+27 dB boost on -45 dBFS whisper (not click-starved!), got {:.2} dB",
            stats_boost.applied_gain_db
        );
        assert!(
            stats_boost.peak_limited_samples > 0,
            "Fn click spike should trigger lookahead soft-limiter"
        );

        // Measure speech-only RMS away from the click (t = 1.0s..1.8s).
        let speech_rms_out = compute_rms(&out_boost[sr as usize..(sr as usize * 9 / 5)]);
        let speech_dbfs_out = linear_to_dbfs(speech_rms_out);
        assert!(
            (speech_dbfs_out - (-18.0)).abs() < 1.5,
            "expected boosted whisper speech near -18 dBFS, got {speech_dbfs_out:.2} dBFS"
        );

        // Peak across the entire utterance (including the +27 dB boosted Fn click!) must stay < -5 dBFS.
        let peak_out = out_boost.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        let peak_dbfs = linear_to_dbfs(peak_out);
        assert!(
            peak_dbfs < -5.0,
            "click peak must be softly limited below -5 dBFS, got {peak_dbfs:.2} dBFS ({peak_out:.4})"
        );

        // 2. Auto mode: must hit full +18 dB cap (NOT starved to 1.2x by the click!) and limit click < -5 dBFS.
        let (out_auto, stats_auto) =
            WhisperPreconditioner::precondition_utterance(WhisperMode::Auto, sr, &pcm);
        assert!(stats_auto.likely_whisper);
        assert!(
            stats_auto.applied_gain_db > 17.0 && stats_auto.applied_gain_db <= 18.01,
            "expected full ~+18 dB gain in Auto mode, got {:.2} dB",
            stats_auto.applied_gain_db
        );
        let peak_auto_dbfs = linear_to_dbfs(out_auto.iter().map(|s| s.abs()).fold(0.0f32, f32::max));
        assert!(
            peak_auto_dbfs < -5.0,
            "Auto mode click peak must stay < -5 dBFS, got {peak_auto_dbfs:.2} dBFS"
        );
    }

    #[test]
    fn pure_minus60_dbfs_room_tone_silence_stays_gated_and_not_amplified() {
        let sr = TARGET_SAMPLE_RATE;
        let room = synth_room_tone_at_dbfs(sr as usize * 2, -60.0);

        for mode in [WhisperMode::Auto, WhisperMode::Boost] {
            let (out, stats) = WhisperPreconditioner::precondition_utterance(mode, sr, &room);
            assert!(
                !stats.likely_whisper,
                "{mode:?}: pure -60 dBFS room tone must not be classified as whisper"
            );
            assert!(
                stats.applied_gain_db < 0.1,
                "{mode:?}: pure -60 dBFS room tone must remain gated (0 dB), got {:.2} dB",
                stats.applied_gain_db
            );
            let out_dbfs = linear_to_dbfs(compute_rms(&out));
            assert!(
                out_dbfs <= -59.5,
                "{mode:?}: pure -60 dBFS room tone must NOT be amplified into loud hiss (got {out_dbfs:.2} dBFS)"
            );
        }

        // Also verify streaming block processor keeps pure -60 dBFS room tone gated!
        for mode in [WhisperMode::Auto, WhisperMode::Boost] {
            let mut proc = WhisperPreconditioner::for_mode(mode, sr);
            let mut streaming = room.clone();
            for chunk in streaming.chunks_mut(400) {
                let st = proc.process_chunk_in_place(chunk);
                assert!(
                    st.applied_gain_db < 0.1,
                    "streaming {mode:?}: -60 dBFS room tone must stay gated (got {:.2} dB)",
                    st.applied_gain_db
                );
            }
        }
    }

    #[test]
    fn normal_minus18_dbfs_speech_passes_with_sub_half_db_delta_and_zero_distortion() {
        let sr = TARGET_SAMPLE_RATE;
        let normal = synth_speech_at_dbfs(sr as usize * 2, sr, -18.0);
        let in_mid_rms = compute_rms(&normal[1600..normal.len() - 1600]);
        let in_mid_dbfs = linear_to_dbfs(in_mid_rms);

        for mode in [WhisperMode::Off, WhisperMode::Auto, WhisperMode::Boost] {
            let (out, stats) = WhisperPreconditioner::precondition_utterance(mode, sr, &normal);
            assert_eq!(out.len(), normal.len());
            assert!(
                stats.applied_gain_db.abs() < 0.5,
                "{mode:?}: normal -18 dBFS speech gain delta must be < 0.5 dB, got {:.3} dB",
                stats.applied_gain_db
            );
            assert_eq!(
                stats.peak_limited_samples, 0,
                "{mode:?}: normal -18 dBFS speech must pass below soft-limiter knee with 0 limited samples"
            );
            assert!(!stats.likely_whisper);

            let out_mid_rms = compute_rms(&out[1600..out.len() - 1600]);
            let out_mid_dbfs = linear_to_dbfs(out_mid_rms);
            assert!(
                (out_mid_dbfs - in_mid_dbfs).abs() < 0.5,
                "{mode:?}: output RMS delta must be < 0.5 dB (in={in_mid_dbfs:.2}, out={out_mid_dbfs:.2})"
            );
        }
    }

    #[test]
    fn ultra_soft_minus55_dbfs_whisper_gets_full_boost_in_boost_mode() {
        let sr = TARGET_SAMPLE_RATE;
        let soft = synth_speech_at_dbfs(sr as usize * 2, sr, -55.0);
        let (out, stats) = WhisperPreconditioner::precondition_utterance(WhisperMode::Boost, sr, &soft);
        assert!(stats.likely_whisper);
        assert!(
            stats.applied_gain_db >= 29.0 && stats.applied_gain_db <= 30.01,
            "expected full +30 dB boost on -55 dBFS whisper in Boost mode, got {:.2} dB",
            stats.applied_gain_db
        );
        let out_dbfs = linear_to_dbfs(compute_rms(&out[1600..out.len() - 1600]));
        assert!(
            out_dbfs > -27.0 && out_dbfs < -23.0,
            "expected -55 dBFS + 30 dB ≈ -25 dBFS output, got {out_dbfs:.2} dBFS"
        );
    }

    #[test]
    fn streaming_processor_boosts_minus45_dbfs_whisper_and_resets_cleanly() {
        let sr = TARGET_SAMPLE_RATE;
        let whisper = synth_speech_at_dbfs(sr as usize * 2, sr, -45.0);
        let mut proc = WhisperPreconditioner::for_mode(WhisperMode::Boost, sr);
        assert_eq!(proc.mode(), WhisperMode::Boost);

        let mut buf = whisper.clone();
        let mut last_stats = PreconditionStats::default();
        for chunk in buf.chunks_mut(400) {
            last_stats = proc.process_chunk_in_place(chunk);
        }

        assert!(last_stats.likely_whisper);
        assert!(
            last_stats.applied_gain_db > 20.0,
            "streaming Boost should lift -45 dBFS whisper by >20 dB, got {:.2} dB",
            last_stats.applied_gain_db
        );
        let settled_dbfs = linear_to_dbfs(compute_rms(&buf[sr as usize..]));
        assert!(
            (settled_dbfs - (-18.0)).abs() < 3.0,
            "settled streaming whisper should approach -18 dBFS, got {settled_dbfs:.2} dBFS"
        );

        proc.reset();
        let mut quiet = synth_room_tone_at_dbfs(400, -60.0);
        let reset_stats = proc.process_chunk_in_place(&mut quiet);
        assert!(reset_stats.applied_gain_db < 0.1);
    }

    #[test]
    fn level_analyzer_auto_and_boost_animate_hud_and_detect_minus45_dbfs_whisper() {
        let sr = TARGET_SAMPLE_RATE;
        // 0.5s of -64 dBFS room tone followed by 1.5s of -45 dBFS whisper.
        let mut clip = synth_room_tone_at_dbfs(sr as usize / 2, -64.0);
        clip.extend(synth_speech_at_dbfs(sr as usize * 3 / 2, sr, -45.0));

        for mode in [WhisperMode::Auto, WhisperMode::Boost] {
            let mut analyzer = LevelAnalyzer::with_whisper_mode(sr, mode);
            let mut frames = Vec::new();
            analyzer.push_samples(&clip, |f| frames.push(f));

            // Check frames during the whisper portion (last 1.0s = last 40 frames).
            let whisper_frames = &frames[frames.len() - 40..];
            let speech_count = whisper_frames.iter().filter(|f| f.is_speech).count();
            assert!(
                speech_count >= 35,
                "{mode:?}: expected is_speech == true across -45 dBFS whisper ({speech_count}/40 frames)"
            );

            let peak_band = whisper_frames
                .iter()
                .flat_map(|f| f.bands.iter().copied())
                .fold(0.0f32, f32::max);
            assert!(
                peak_band > 0.12,
                "{mode:?}: expected lively non-zero HUD bands on -45 dBFS whisper (max band={peak_band:.3})"
            );
        }
    }
}
