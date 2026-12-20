//! Server-side Float32 Whisper Mode DSP preconditioner (`whisper_dsp.rs`).
//!
//! Processing chain for 16 kHz mono f32 PCM (skipped only when client sends `preconditioned: true`):
//! 1. **90 Hz 4th-order Butterworth HPF** (2 cascaded Direct-Form-II-Transposed biquads, f64 state)
//!    to strip DC offset, breath rumble, desk thumps, and 50/60 Hz hum before gain estimation.
//! 2. **Transient-immune P85 / active-frame noise-gated RMS AGC** targeting `-18 dBFS`:
//!    - `Auto` (`whisper_mode = false`): up to `+18 dB` boost; freezes at `0 dB` below noise floor.
//!    - `Boost` (`whisper_mode = true`): up to `+30 dB` boost; freezes at `0 dB` on true silence /
//!      stationary flat noise floor so silence is never amplified into hallucinations.
//! 3. **5 ms lookahead `tanh` transient soft-limiter** with ceiling `-6 dBFS` (`0.5012` linear),
//!    preserving `-18 dBFS` speech linearly while smoothly catching amplified clicks/pops.
//! 4. **20 ms cosine edge de-clicker** (fade-in / fade-out) eliminating PTT boundary clicks.

use std::collections::VecDeque;
use std::f64::consts::PI;

pub const DSP_SAMPLE_RATE: f64 = 16_000.0;
const HPF_CUTOFF_HZ: f64 = 90.0;

/// Target active-speech RMS level (`-18 dBFS`).
const TARGET_RMS_DB: f64 = -18.0;

/// Soft-limiter ceiling (`-6 dBFS` = `10^(-6/20)`).
pub const LIMITER_CEILING_LINEAR: f32 = 0.501_187_2;
/// Soft-limiter knee start (`70%` of ceiling ≈ `-9.1 dBFS`, well above `-18 dBFS` speech).
const LIMITER_KNEE_LINEAR: f32 = LIMITER_CEILING_LINEAR * 0.70;
/// Lookahead window for transient soft-limiter (`5 ms` at 16 kHz = 80 samples).
const LIMITER_LOOKAHEAD_SAMPLES: usize = 80;
/// Limiter release time constant (`35 ms`).
const LIMITER_RELEASE_SECS: f64 = 0.035;

/// Edge de-clicker cosine fade length (`20 ms` at 16 kHz = 320 samples).
const DECLICK_FADE_SAMPLES: usize = 320;

/// Frame size for AGC analysis (`20 ms` at 16 kHz = 320 samples).
const AGC_FRAME_SAMPLES: usize = 320;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhisperDspMode {
    /// Normal dictation mode: up to `+18 dB` AGC headroom.
    Auto,
    /// Whisper boost mode: up to `+30 dB` AGC headroom for `-45..-58 dBFS` whispers.
    Boost,
}

#[derive(Debug, Clone, Copy)]
pub struct PreconditionStats {
    pub applied_gain_db: f32,
    pub input_p85_db: f32,
    pub output_rms_db: f32,
    pub output_peak_linear: f32,
    pub frozen_silence: bool,
}

impl WhisperDspMode {
    pub fn max_gain_db(self) -> f64 {
        match self {
            Self::Auto => 18.0,
            Self::Boost => 30.0,
        }
    }

    /// Absolute P85 speech-level floor below which AGC freezes at `0 dB` (true digital/room silence).
    fn silence_freeze_db(self) -> f64 {
        match self {
            Self::Auto => -52.0,
            Self::Boost => -66.0,
        }
    }

    /// Stationary flat-noise freeze ceiling: if a signal is below this level AND has virtually
    /// no syllable envelope modulation (`P85 - P15 < 2.5 dB`), freeze AGC so steady room hiss
    /// isn't boosted into hallucinations.
    fn stationary_noise_ceiling_db(self) -> f64 {
        match self {
            Self::Auto => -42.0,
            Self::Boost => -50.0,
        }
    }
}

/// Runs the full 4-stage Float32 Whisper Preconditioner and returns `(processed_pcm, stats)`.
pub fn precondition_audio_with_stats(
    pcm_16k: &[f32],
    mode: WhisperDspMode,
) -> (Vec<f32>, PreconditionStats) {
    if pcm_16k.is_empty() {
        return (
            Vec::new(),
            PreconditionStats {
                applied_gain_db: 0.0,
                input_p85_db: -120.0,
                output_rms_db: -120.0,
                output_peak_linear: 0.0,
                frozen_silence: true,
            },
        );
    }

    // Stage 1: 90 Hz 4th-order Butterworth HPF (2 cascaded biquads).
    let mut buf = apply_butterworth_hpf_4th(pcm_16k, HPF_CUTOFF_HZ, DSP_SAMPLE_RATE);

    // Stage 2: Transient-immune P85 active-frame noise-gated RMS AGC targeting -18 dBFS.
    let (gain_db, p85_db, frozen_silence) = estimate_agc_gain_db(&buf, mode);
    if gain_db > 0.05 {
        let gain_lin = db_to_linear(gain_db) as f32;
        for s in &mut buf {
            *s *= gain_lin;
        }
    }

    // Stage 3: 5 ms lookahead tanh transient soft-limiter (ceiling -6 dBFS).
    apply_lookahead_tanh_limiter(&mut buf);

    // Stage 4: 20 ms cosine edge de-clicker.
    apply_cosine_edge_declicker(&mut buf, DECLICK_FADE_SAMPLES);

    let output_rms = compute_rms_f64(&buf);
    let output_peak = buf.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));

    (
        buf,
        PreconditionStats {
            applied_gain_db: gain_db as f32,
            input_p85_db: p85_db as f32,
            output_rms_db: linear_to_db(output_rms) as f32,
            output_peak_linear: output_peak,
            frozen_silence,
        },
    )
}

/// Convenience wrapper returning only the preconditioned 16 kHz mono f32 PCM.
pub fn precondition_audio(pcm_16k: &[f32], mode: WhisperDspMode) -> Vec<f32> {
    precondition_audio_with_stats(pcm_16k, mode).0
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn hpf(fc: f64, fs: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// 4th-order Butterworth HPF via 2 cascaded biquad sections:
/// Q1 = 1 / (2*cos(pi/8)) = 0.541196100146197, Q2 = 1 / (2*cos(3*pi/8)) = 1.3065629648763766.
fn apply_butterworth_hpf_4th(input: &[f32], fc: f64, fs: f64) -> Vec<f32> {
    const Q1: f64 = 0.541_196_100_146_197;
    const Q2: f64 = 1.306_562_964_876_376_6;

    let mut s1 = Biquad::hpf(fc, fs, Q1);
    let mut s2 = Biquad::hpf(fc, fs, Q2);
    let mut out = Vec::with_capacity(input.len());

    for &sample in input {
        let x = if sample.is_finite() {
            f64::from(sample)
        } else {
            0.0
        };
        let y = s2.process(s1.process(x));
        out.push(y as f32);
    }
    out
}

/// Computes transient-immune, noise-gated AGC gain in dB targeting `-18 dBFS`.
/// Returns `(applied_gain_db, p85_speech_db, frozen_silence)`.
fn estimate_agc_gain_db(pcm: &[f32], mode: WhisperDspMode) -> (f64, f64, bool) {
    struct FrameStat {
        rms: f64,
        crest: f64,
    }

    let mut frames: Vec<FrameStat> = Vec::with_capacity(pcm.len() / AGC_FRAME_SAMPLES + 1);
    for chunk in pcm.chunks(AGC_FRAME_SAMPLES) {
        if chunk.len() < AGC_FRAME_SAMPLES / 4 {
            continue;
        }
        let rms = compute_rms_f64(chunk);
        let peak = chunk
            .iter()
            .fold(0.0_f64, |acc, &s| acc.max(f64::from(s.abs())));
        let crest = if rms > 1e-9 { peak / rms } else { 1.0 };
        frames.push(FrameStat { rms, crest });
    }

    if frames.is_empty() {
        let rms = compute_rms_f64(pcm);
        let db = linear_to_db(rms);
        if db < mode.silence_freeze_db() {
            return (0.0, db, true);
        }
        let gain = (TARGET_RMS_DB - db).clamp(0.0, mode.max_gain_db());
        return (gain, db, false);
    }

    let mut all_rms: Vec<f64> = frames.iter().map(|f| f.rms).collect();
    all_rms.sort_by(|a, b| a.total_cmp(b));

    let p15_all = percentile_sorted(&all_rms, 0.15);
    let p50_all = percentile_sorted(&all_rms, 0.50);
    let p85_all = percentile_sorted(&all_rms, 0.85);
    let p15_db = linear_to_db(p15_all);
    let p85_all_db = linear_to_db(p85_all);

    // 1. Absolute silence freeze: no real speech energy anywhere in the buffer.
    if p85_all_db < mode.silence_freeze_db() {
        return (0.0, p85_all_db, true);
    }

    // 2. Stationary flat noise-floor freeze: steady room hiss has very low dynamic range
    //    (P85 - P15 < 2.5 dB) unlike syllabic speech (even whispered speech modulates > 5 dB).
    if frames.len() >= 10
        && p85_all_db < mode.stationary_noise_ceiling_db()
        && (p85_all_db - p15_db) < 2.5
    {
        return (0.0, p85_all_db, true);
    }

    // 3. Gate out dead-silence frames below noise floor, then reject impulsive click/pop outlier
    //    frames (> +14 dB above median active speech or sharp high-crest outliers) so P85 tracks
    //    true active speech RMS even with a -6 dBFS click inside a -45 dBFS whisper.
    let abs_active_floor = db_to_linear(mode.silence_freeze_db() - 2.0);
    let noise_gate = if p15_db < -54.0 {
        (p15_all * 1.6).max(abs_active_floor)
    } else {
        abs_active_floor
    };

    let cand_frames: Vec<&FrameStat> = frames.iter().filter(|f| f.rms >= noise_gate).collect();
    if cand_frames.is_empty() {
        return (0.0, p85_all_db, true);
    }

    let mut cand_rms: Vec<f64> = cand_frames.iter().map(|f| f.rms).collect();
    cand_rms.sort_by(|a, b| a.total_cmp(b));
    let med_active = percentile_sorted(&cand_rms, 0.50).max(abs_active_floor);
    let click_rms_cap = med_active * 5.0; // +14 dB above active speech median

    let mut active_speech_rms: Vec<f64> = cand_frames
        .iter()
        .filter(|f| {
            if f.rms > click_rms_cap {
                return false;
            }
            if f.crest > 5.5 && f.rms > med_active * 3.0 {
                return false;
            }
            true
        })
        .map(|f| f.rms)
        .collect();

    if active_speech_rms.len() < 2 {
        active_speech_rms = cand_rms;
    }

    let _ = p50_all;

    if active_speech_rms.is_empty() {
        return (0.0, p85_all_db, true);
    }

    active_speech_rms.sort_by(|a, b| a.total_cmp(b));
    let speech_p85 = percentile_sorted(&active_speech_rms, 0.85);
    let speech_p85_db = linear_to_db(speech_p85);

    if speech_p85_db < mode.silence_freeze_db() {
        return (0.0, speech_p85_db, true);
    }

    // Never attenuate already-loud audio; only boost quietly captured audio up to mode cap.
    let desired_gain_db = (TARGET_RMS_DB - speech_p85_db).clamp(0.0, mode.max_gain_db());
    (desired_gain_db, speech_p85_db, false)
}

/// 5 ms lookahead `tanh` transient soft-limiter with ceiling `-6 dBFS` (`0.5012` linear).
/// Uses an O(N) sliding-window maximum deque so peaks up to 5 ms ahead smoothly ramp gain
/// down without hard clipping or distorting `-18 dBFS` whispered speech.
fn apply_lookahead_tanh_limiter(pcm: &mut [f32]) {
    let n = pcm.len();
    if n == 0 {
        return;
    }

    let look = LIMITER_LOOKAHEAD_SAMPLES.min(n);
    let ceiling = f64::from(LIMITER_CEILING_LINEAR);
    let knee = f64::from(LIMITER_KNEE_LINEAR);
    let headroom = (ceiling - knee).max(1e-6);

    // Precompute O(N) forward sliding-window max over `[i .. min(i + look, n)]`.
    let mut lookahead_peak = vec![0.0_f32; n];
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(look + 1);

    // Initialize window `[0 .. look)`
    for idx in 0..look {
        let v = pcm[idx].abs();
        while let Some(&back) = dq.back() {
            if pcm[back].abs() <= v {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back(idx);
    }

    for i in 0..n {
        if let Some(&front) = dq.front()
            && front < i
        {
            dq.pop_front();
        }
        let enter = i + look;
        if enter < n {
            let v = pcm[enter].abs();
            while let Some(&back) = dq.back() {
                if pcm[back].abs() <= v {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(enter);
        }
        lookahead_peak[i] = dq.front().map_or(0.0, |&idx| pcm[idx].abs());
    }

    // Attack ramps smoothly across the 5 ms lookahead; release recovers over 35 ms.
    let attack_coeff = (-1.0 / (0.0012 * DSP_SAMPLE_RATE)).exp();
    let release_coeff = (-1.0 / (LIMITER_RELEASE_SECS * DSP_SAMPLE_RATE)).exp();
    let mut env = 0.0_f64;

    for i in 0..n {
        let target_peak = f64::from(lookahead_peak[i]);
        if target_peak > env {
            env = attack_coeff * env + (1.0 - attack_coeff) * target_peak;
        } else {
            env = release_coeff * env + (1.0 - release_coeff) * target_peak;
        }

        // Also respect instantaneous peak so a sudden first-sample impulse never overshoots.
        let eff_env = env.max(f64::from(pcm[i].abs()));

        let gain = if eff_env > knee {
            let shaped = knee + headroom * ((eff_env - knee) / headroom).tanh();
            shaped / eff_env
        } else {
            1.0
        };

        let mut y = f64::from(pcm[i]) * gain;
        // Mathematical guarantee: strict `-6 dBFS` ceiling via soft tanh safety catch.
        if y.abs() > ceiling {
            y = ceiling * (y / ceiling).tanh();
        }
        pcm[i] = y as f32;
    }
}

/// 20 ms half-cosine fade-in / fade-out eliminating PTT mic-open/close boundary clicks.
fn apply_cosine_edge_declicker(pcm: &mut [f32], fade_samples: usize) {
    let n = pcm.len();
    if n < 4 || fade_samples == 0 {
        return;
    }
    let len = fade_samples.min(n / 4).max(1);
    for i in 0..len {
        let phase = PI * (i as f64) / (len as f64);
        let w = (0.5 * (1.0 - phase.cos())) as f32;
        pcm[i] *= w;
        pcm[n - 1 - i] *= w;
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn compute_rms_f64(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            v * v
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt()
}

fn linear_to_db(v: f64) -> f64 {
    if v <= 1e-12 {
        -120.0
    } else {
        20.0 * v.log10()
    }
}

fn db_to_linear(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_speech_like_signal(secs: f64, rms_db: f64) -> Vec<f32> {
        let n = (secs * DSP_SAMPLE_RATE) as usize;
        let mut raw = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / DSP_SAMPLE_RATE;
            // Speech-like modulated 450 Hz + 1250 Hz formant carriers with 4 Hz syllabic envelope
            let env = 0.25 + 0.75 * (2.0 * PI * 4.0 * t).sin().abs();
            let carrier = (2.0 * PI * 450.0 * t).sin() + 0.5 * (2.0 * PI * 1250.0 * t).sin();
            raw.push((env * carrier) as f32);
        }
        let cur_rms = compute_rms_f64(&raw);
        let scale = (db_to_linear(rms_db) / cur_rms) as f32;
        for s in &mut raw {
            *s *= scale;
        }
        raw
    }

    #[test]
    fn whisper_boost_lifts_minus45dbfs_with_minus6dbfs_click_without_clipping() {
        let mut pcm = synth_speech_like_signal(2.5, -45.0);
        // Inject a sharp 3 ms `-6 dBFS` click transient right in the middle of the whisper!
        let click_amp = db_to_linear(-6.0) as f32;
        let mid = pcm.len() / 2;
        for k in 0..48 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            pcm[mid + k] = sign * click_amp;
        }

        let (out, stats) = precondition_audio_with_stats(&pcm, WhisperDspMode::Boost);
        assert!(!stats.frozen_silence, "whisper speech must not freeze AGC");
        assert!(
            stats.applied_gain_db >= 20.0 && stats.applied_gain_db <= 30.0,
            "expected +20..+30 dB boost on -45 dBFS whisper, got {:.2} dB",
            stats.applied_gain_db
        );
        assert!(
            stats.output_rms_db >= -24.0 && stats.output_rms_db <= -14.0,
            "expected boosted speech near -18 dBFS, got {:.2} dBFS",
            stats.output_rms_db
        );
        assert!(
            stats.output_peak_linear <= LIMITER_CEILING_LINEAR + 1e-4,
            "limiter ceiling violated: peak={:.4} > {:.4}",
            stats.output_peak_linear,
            LIMITER_CEILING_LINEAR
        );
        // Edge de-clicker smoothly starts/ends at 0.0
        assert!(out[0].abs() < 1e-6 && out[out.len() - 1].abs() < 1e-6);
    }

    #[test]
    fn silence_and_stationary_room_noise_freeze_agc_with_zero_boost() {
        // Pure digital silence
        let zeros = vec![0.0_f32; 16_000 * 2];
        let (out_z, stats_z) = precondition_audio_with_stats(&zeros, WhisperDspMode::Boost);
        assert!(stats_z.frozen_silence);
        assert_eq!(stats_z.applied_gain_db, 0.0);
        assert!(out_z.iter().all(|&s| s == 0.0));

        // Stationary -58 dBFS steady room hiss (no speech modulation)
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let hiss_amp = db_to_linear(-58.0) * 1.732;
        let hiss: Vec<f32> = (0..(16_000 * 2))
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((seed >> 33) as f64 / (u32::MAX as f64)) * 2.0 - 1.0;
                (u * hiss_amp) as f32
            })
            .collect();

        let (_out_h, stats_h) = precondition_audio_with_stats(&hiss, WhisperDspMode::Boost);
        assert!(
            stats_h.frozen_silence,
            "stationary -58 dBFS hiss should freeze AGC, stats={stats_h:?}"
        );
        assert_eq!(stats_h.applied_gain_db, 0.0);
    }

    #[test]
    fn normal_speech_and_hpf_preserve_voice_and_reject_50hz_hum() {
        // Normal -18 dBFS speech stays clean with minimal/zero boost and no distortion
        let normal = synth_speech_like_signal(2.0, -18.0);
        let (_out_n, stats_n) = precondition_audio_with_stats(&normal, WhisperDspMode::Auto);
        assert!(!stats_n.frozen_silence);
        assert!(
            stats_n.applied_gain_db <= 3.0,
            "normal -18 dBFS speech should not be over-boosted, got {:.2} dB",
            stats_n.applied_gain_db
        );
        assert!(
            stats_n.output_rms_db >= -21.0 && stats_n.output_rms_db <= -15.0,
            "normal speech RMS drifted: {:.2} dBFS",
            stats_n.output_rms_db
        );

        // 50 Hz mains hum is heavily attenuated (>18 dB) by 90 Hz 4th-order Butterworth HPF
        let hum: Vec<f32> = (0..16_000)
            .map(|i| 0.2 * (2.0 * PI * 50.0 * (i as f64) / DSP_SAMPLE_RATE).sin() as f32)
            .collect();
        let filtered = apply_butterworth_hpf_4th(&hum, HPF_CUTOFF_HZ, DSP_SAMPLE_RATE);
        let in_rms = compute_rms_f64(&hum[3200..]);
        let out_rms = compute_rms_f64(&filtered[3200..]);
        let atten_db = linear_to_db(in_rms) - linear_to_db(out_rms);
        assert!(
            atten_db >= 18.0,
            "expected >= 18 dB attenuation at 50 Hz, got {atten_db:.2} dB"
        );
    }
}
