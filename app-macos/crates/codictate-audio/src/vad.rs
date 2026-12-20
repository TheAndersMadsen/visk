//! Fast adaptive speech/silence detection, normalization, and long-audio pause slicing.

use serde::{Deserialize, Serialize};

use crate::resampler::TARGET_SAMPLE_RATE;

/// Signal quality summary produced by [`trim_and_normalize`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioQualityStats {
    /// Original clip duration in milliseconds.
    pub duration_ms: u64,
    /// Duration in milliseconds after leading/trailing silence trimming.
    pub trimmed_duration_ms: u64,
    /// Overall root-mean-square amplitude of the input clip.
    pub rms: f32,
    /// Peak absolute amplitude of the input clip (after DC removal).
    pub peak: f32,
    /// Estimated ambient background noise floor RMS.
    pub noise_floor_rms: f32,
    /// Estimated speech-to-noise ratio in dB (`0.0..=60.0`).
    pub snr_db: f32,
    /// Fraction of frames classified as speech (`0.0..=1.0`).
    pub speech_ratio: f32,
    /// Linear normalization gain applied to the returned PCM (`1.0` when unchanged).
    pub gain_applied: f32,
    /// `true` when the clip contains no usable speech (e.g. accidental Fn tap or muted mic).
    pub is_effectively_silent: bool,
}

/// A half-open sample slice `[start_sample, end_sample)` planned for ASR decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioSlice {
    pub start_sample: usize,
    pub end_sample: usize,
    pub start_ms: u64,
    pub end_ms: u64,
}

impl AudioSlice {
    /// Length of the slice in samples.
    pub fn len_samples(&self) -> usize {
        self.end_sample.saturating_sub(self.start_sample)
    }

    /// Length of the slice in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }

    /// Borrows the corresponding sample subslice from `pcm`, safely clamped to bounds.
    pub fn slice_of<'a>(&self, pcm: &'a [f32]) -> &'a [f32] {
        let start = self.start_sample.min(pcm.len());
        let end = self.end_sample.min(pcm.len());
        if start >= end {
            &[]
        } else {
            &pcm[start..end]
        }
    }
}

/// Configuration parameters for [`plan_speech_slices`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VadSliceConfig {
    /// Audio sample rate in Hz (default `16_000`).
    pub sample_rate: u32,
    /// Analysis frame length in milliseconds (default `20`).
    pub frame_ms: u32,
    /// Padding kept before and after each detected speech span in ms (default `200`).
    pub pad_ms: u32,
    /// Minimum speech duration in ms to keep (default `200`).
    pub min_speech_ms: u32,
    /// Minimum non-speech pause duration in ms required to split regions (default `160`).
    pub min_pause_ms: u32,
    /// Hard maximum slice length in seconds (default `26.0`, safely below Whisper's 30s window).
    pub max_slice_s: f32,
    /// Maximum silence gap in ms across which adjacent speech segments may be merged (default `4000`).
    pub max_merge_gap_ms: u32,
    /// Absolute RMS speech threshold floor (default `0.008`).
    pub energy_floor: f32,
    /// Adaptive noise floor multiplier for speech onset detection (default `2.5`).
    pub noise_multiplier: f32,
}

impl Default for VadSliceConfig {
    fn default() -> Self {
        Self {
            sample_rate: TARGET_SAMPLE_RATE,
            frame_ms: 20,
            pad_ms: 200,
            min_speech_ms: 200,
            min_pause_ms: 160,
            max_slice_s: 26.0,
            max_merge_gap_ms: 4_000,
            energy_floor: 0.008,
            noise_multiplier: 2.5,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameMetrics {
    rms: f32,
    zcr: f32,
}

/// Computes quality metrics, filters effectively silent clips, trims leading/trailing silence
/// with speech-safe padding, and applies gentle peak-safe RMS normalization.
///
/// When `stats.is_effectively_silent` is `true`, the returned `Vec<f32>` is empty so downstream
/// ASR pipelines can return immediately with zero hallucinations.
pub fn trim_and_normalize(pcm: &[f32], sample_rate: u32) -> (Vec<f32>, AudioQualityStats) {
    if pcm.is_empty() || sample_rate == 0 {
        return (
            Vec::new(),
            AudioQualityStats {
                duration_ms: 0,
                trimmed_duration_ms: 0,
                rms: 0.0,
                peak: 0.0,
                noise_floor_rms: 0.0,
                snr_db: 0.0,
                speech_ratio: 0.0,
                gain_applied: 1.0,
                is_effectively_silent: true,
            },
        );
    }

    let duration_ms = samples_to_ms(pcm.len(), sample_rate);

    // Sanitize and compute global DC offset.
    let mut sum = 0.0f64;
    for &s in pcm {
        if s.is_finite() {
            sum += s as f64;
        }
    }
    let dc = (sum / pcm.len() as f64) as f32;

    let mut clean = Vec::with_capacity(pcm.len());
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in pcm {
        let v = if s.is_finite() { s - dc } else { 0.0 };
        clean.push(v);
        sum_sq += (v as f64) * (v as f64);
        let a = v.abs();
        if a > peak {
            peak = a;
        }
    }
    let rms = (sum_sq / clean.len() as f64).sqrt() as f32;

    let frame_len = ((sample_rate as usize) * 20 / 1000).max(1);
    let frames = analyze_frames(&clean, frame_len);
    let max_frame_rms = frames
        .iter()
        .map(|f| f.rms)
        .fold(0.0f32, f32::max);

    let energy_floor = 0.004f32;
    let noise_floor = estimate_noise_floor(&frames, energy_floor);
    let raw_speech_mask = classify_speech_frames(&frames, noise_floor, energy_floor, 2.4);

    // Filter out isolated 1-2 frame (< 60 ms) transient clicks so a single Fn key tap
    // cannot collapse trim bounds or defeat the silence gate.
    let min_sustained_frames = if frames.len() <= 3 { 1 } else { 3 };
    let speech_mask = filter_short_active_runs(&raw_speech_mask, min_sustained_frames);
    let transient_spikes = detect_transient_spike_frames(&frames);

    let speech_frame_count = speech_mask.iter().filter(|&&b| b).count();
    let speech_ratio = if frames.is_empty() {
        0.0
    } else {
        speech_frame_count as f32 / frames.len() as f32
    };

    // Compute robust active speech RMS excluding isolated click/pop spike frames so
    // transients never inflate `active_rms` or starve quiet/whispered speech gain.
    let active_rms = if speech_frame_count > 0 {
        let mut sum_sq = 0.0f64;
        let mut count = 0usize;
        for (i, (f, &is_sp)) in frames.iter().zip(speech_mask.iter()).enumerate() {
            if is_sp && !transient_spikes[i] {
                sum_sq += (f.rms as f64) * (f.rms as f64);
                count += 1;
            }
        }
        if count > 0 {
            (sum_sq / (count as f64)).sqrt() as f32
        } else {
            let sum_active: f32 = frames
                .iter()
                .zip(speech_mask.iter())
                .filter_map(|(f, &is_sp)| is_sp.then_some(f.rms))
                .sum();
            sum_active / (speech_frame_count as f32)
        }
    } else {
        max_frame_rms
    };

    let snr_db = if active_rms > 1e-7 {
        (20.0 * ((active_rms + 1e-7) / (noise_floor + 1e-7)).log10()).clamp(0.0, 60.0)
    } else {
        0.0
    };

    // Silence gate: catch accidental Fn taps (including isolated clicks in silence),
    // muted microphones, and quiet ambient hiss.
    let is_effectively_silent = peak < 0.0035
        || (rms < 0.0018 && max_frame_rms < 0.0045)
        || (speech_frame_count == 0 && (rms < 0.005 || max_frame_rms < 0.015 || frames.len() > 3));

    if is_effectively_silent {
        return (
            Vec::new(),
            AudioQualityStats {
                duration_ms,
                trimmed_duration_ms: 0,
                rms,
                peak,
                noise_floor_rms: noise_floor,
                snr_db,
                speech_ratio,
                gain_applied: 1.0,
                is_effectively_silent: true,
            },
        );
    }

    // Determine trim boundaries from sustained speech only (immune to isolated clicks)
    // with generous speech-safe padding (200 ms lead, 250 ms tail).
    let lead_pad = (sample_rate as usize) * 200 / 1000;
    let tail_pad = (sample_rate as usize) * 250 / 1000;

    let (trim_start, trim_end) = match (
        speech_mask.iter().position(|&b| b),
        speech_mask.iter().rposition(|&b| b),
    ) {
        (Some(first_f), Some(last_f)) => {
            let s = (first_f * frame_len).saturating_sub(lead_pad);
            let e = ((last_f + 1) * frame_len + tail_pad).min(clean.len());
            (s, e)
        }
        _ => (0, clean.len()),
    };

    let mut trimmed = clean[trim_start..trim_end].to_vec();

    // Transient-immune RMS normalization targeting -20 dBFS (0.10 RMS):
    // Do NOT throttle gain via `0.95 / trimmed_peak` (an isolated Fn click must never starve
    // quiet speech gain); instead use a smooth C1-continuous soft-knee tanh ceiling at 0.95.
    let target_rms = 0.10f32;
    let max_gain = 10.0f32;
    let gain = if active_rms > 1e-5 {
        (target_rms / active_rms).clamp(0.5, max_gain)
    } else {
        1.0
    };

    let applied_gain = if (gain - 1.0).abs() > 0.02 { gain } else { 1.0 };
    if (applied_gain - 1.0).abs() > 0.02 {
        const KNEE: f32 = 0.82;
        const CEILING: f32 = 0.95;
        const HEADROOM: f32 = CEILING - KNEE;
        for s in &mut trimmed {
            let scaled = *s * applied_gain;
            let mag = scaled.abs();
            *s = if mag <= KNEE {
                scaled
            } else {
                scaled.signum() * (KNEE + HEADROOM * ((mag - KNEE) / HEADROOM).tanh())
            };
        }
    }

    let trimmed_duration_ms = samples_to_ms(trimmed.len(), sample_rate);

    (
        trimmed,
        AudioQualityStats {
            duration_ms,
            trimmed_duration_ms,
            rms,
            peak,
            noise_floor_rms: noise_floor,
            snr_db,
            speech_ratio,
            gain_applied: applied_gain,
            is_effectively_silent: false,
        },
    )
}

fn filter_short_active_runs(mask: &[bool], min_run_len: usize) -> Vec<bool> {
    if min_run_len <= 1 {
        return mask.to_vec();
    }
    let mut out = vec![false; mask.len()];
    let mut i = 0;
    while i < mask.len() {
        if !mask[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < mask.len() && mask[i] {
            i += 1;
        }
        if i - start >= min_run_len {
            for slot in &mut out[start..i] {
                *slot = true;
            }
        }
    }
    out
}

fn detect_transient_spike_frames(frames: &[FrameMetrics]) -> Vec<bool> {
    let n = frames.len();
    let mut spikes = vec![false; n];
    if n < 5 {
        return spikes;
    }
    let mut neigh = [0.0f32; 5];
    for i in 0..n {
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(n - 1);
        let mut len = 0usize;
        for f in &frames[lo..=hi] {
            neigh[len] = f.rms;
            len += 1;
        }
        neigh[..len].sort_by(|a, b| a.total_cmp(b));
        let local_med = neigh[len / 2];
        if frames[i].rms > local_med * 3.5 + 1e-5 {
            spikes[i] = true;
        }
    }
    spikes
}

/// Plans speech-aligned slices from 16 kHz mono PCM for Whisper / ASR decoding.
///
/// Uses energy + adaptive noise-floor + ZCR VAD with hysteresis, speech padding, short-pause
/// bridging, quietest-dip splitting for >`max_slice_s` continuous monologues, and greedy
/// merging of adjacent speech chunks up to `max_slice_s` (default `26.0` seconds).
pub fn plan_speech_slices(pcm_16k: &[f32], cfg: &VadSliceConfig) -> Vec<AudioSlice> {
    if pcm_16k.is_empty() || cfg.sample_rate == 0 || cfg.max_slice_s <= 0.1 {
        return Vec::new();
    }

    let sample_rate = cfg.sample_rate;
    let frame_ms = cfg.frame_ms.max(5);
    let frame_len = ((sample_rate as usize) * (frame_ms as usize) / 1000).max(1);
    let max_slice_samples = ((cfg.max_slice_s as f64) * (sample_rate as f64))
        .floor()
        .max(frame_len as f64) as usize;

    let frames = analyze_frames(pcm_16k, frame_len);
    if frames.is_empty() {
        return Vec::new();
    }

    let noise_floor = estimate_noise_floor(&frames, cfg.energy_floor);
    let mut mask =
        classify_speech_frames(&frames, noise_floor, cfg.energy_floor, cfg.noise_multiplier);

    // Bridge short internal pauses (< min_pause_ms) so stop-consonants and natural phrasing
    // don't fragment utterances.
    let min_pause_frames = div_ceil_u32(cfg.min_pause_ms, frame_ms) as usize;
    if min_pause_frames > 1 {
        bridge_short_gaps(&mut mask, min_pause_frames);
    }

    // Extract contiguous speech spans and filter out very short transient clicks (< min_speech_ms).
    let min_speech_frames = div_ceil_u32(cfg.min_speech_ms, frame_ms).max(1) as usize;
    let mut raw_segments: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < mask.len() {
        if !mask[i] {
            i += 1;
            continue;
        }
        let start_f = i;
        while i < mask.len() && mask[i] {
            i += 1;
        }
        let end_f = i;
        if end_f - start_f >= min_speech_frames {
            raw_segments.push((start_f, end_f));
        }
    }

    if raw_segments.is_empty() {
        return Vec::new();
    }

    // Apply speech padding on both ends and merge overlapping/touching spans.
    let pad_samples = (sample_rate as usize) * (cfg.pad_ms as usize) / 1000;
    let total_samples = pcm_16k.len();
    let mut padded: Vec<(usize, usize)> = Vec::with_capacity(raw_segments.len());

    for (start_f, end_f) in raw_segments {
        let s = (start_f * frame_len).saturating_sub(pad_samples);
        let e = (end_f * frame_len + pad_samples).min(total_samples);
        if let Some(last) = padded.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
            continue;
        }
        padded.push((s, e));
    }

    // Split any continuous monologue segment exceeding `max_slice_samples` at its quietest dip.
    let mut bounded: Vec<(usize, usize)> = Vec::with_capacity(padded.len());
    for (seg_start, seg_end) in padded {
        split_long_segment(
            seg_start,
            seg_end,
            max_slice_samples,
            frame_len,
            &frames,
            &mut bounded,
        );
    }

    // Greedily merge adjacent speech slices up to `max_slice_samples` (and within merge gap).
    let max_merge_gap_samples = (sample_rate as usize) * (cfg.max_merge_gap_ms as usize) / 1000;
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(bounded.len());
    for (s, e) in bounded {
        if let Some(last) = merged.last_mut() {
            let gap = s.saturating_sub(last.1);
            let combined_len = e.saturating_sub(last.0);
            if combined_len <= max_slice_samples && gap <= max_merge_gap_samples {
                last.1 = e;
                continue;
            }
        }
        merged.push((s, e));
    }

    merged
        .into_iter()
        .filter(|&(s, e)| s < e)
        .map(|(start_sample, end_sample)| AudioSlice {
            start_sample,
            end_sample,
            start_ms: samples_to_ms(start_sample, sample_rate),
            end_ms: samples_to_ms(end_sample, sample_rate),
        })
        .collect()
}

fn analyze_frames(pcm: &[f32], frame_len: usize) -> Vec<FrameMetrics> {
    let num_frames = pcm.len().div_ceil(frame_len);
    let mut frames = Vec::with_capacity(num_frames);

    for chunk in pcm.chunks(frame_len) {
        let len = chunk.len();
        if len == 0 {
            continue;
        }

        // Subtract per-frame mean to stay immune to low-frequency DC drift.
        let mut mean = 0.0f32;
        for &s in chunk {
            if s.is_finite() {
                mean += s;
            }
        }
        mean /= len as f32;

        let mut sum_sq = 0.0f32;
        let mut zc = 0usize;
        let mut prev = 0.0f32;
        for (idx, &s) in chunk.iter().enumerate() {
            let v = if s.is_finite() { s - mean } else { 0.0 };
            sum_sq += v * v;
            if idx > 0 && ((prev >= 0.0 && v < 0.0) || (prev < 0.0 && v >= 0.0)) {
                zc += 1;
            }
            prev = v;
        }

        let rms = (sum_sq / (len as f32)).sqrt();
        let zcr = if len > 1 {
            (zc as f32) / ((len - 1) as f32)
        } else {
            0.0
        };
        frames.push(FrameMetrics { rms, zcr });
    }

    frames
}

/// Estimates ambient background noise floor robustly across both sparse speech and continuous monologues.
fn estimate_noise_floor(frames: &[FrameMetrics], energy_floor: f32) -> f32 {
    if frames.is_empty() {
        return 0.0;
    }

    let mut energies: Vec<f32> = frames.iter().map(|f| f.rms).collect();
    energies.sort_by(|a, b| a.total_cmp(b));

    let p10 = percentile(&energies, 0.10);
    let p50 = percentile(&energies, 0.50);
    let p90 = percentile(&energies, 0.90);

    // Low dynamic contrast means either nonstop loud speech or uniform steady background noise.
    if p90 < p10 * 2.0 + 1e-6 {
        if p50 > energy_floor * 2.0 {
            // Nonstop loud speech with almost no silence -> keep floor low so speech stays detected.
            (energy_floor * 0.5).min(p10)
        } else {
            // Uniform quiet room noise or silence.
            p50
        }
    } else {
        // Normal speech + pauses: 10th percentile tracks quiet pauses reliably.
        p10.min(p90 * 0.25)
    }
}

fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Classifies speech frames using energy + adaptive noise floor + ZCR with bidirectional hysteresis.
fn classify_speech_frames(
    frames: &[FrameMetrics],
    noise_floor: f32,
    energy_floor: f32,
    noise_multiplier: f32,
) -> Vec<bool> {
    let high_thresh = (noise_floor * noise_multiplier).max(energy_floor);
    let low_thresh = (noise_floor * (noise_multiplier * 0.62)).max(energy_floor * 0.55);

    let mut strong = vec![false; frames.len()];
    let mut weak = vec![false; frames.len()];

    for (i, f) in frames.iter().enumerate() {
        // Voiced speech has low-to-mid ZCR; unvoiced sibilants up to ~0.62;
        // pure ultrasonic/white-noise hiss has higher ZCR with weak RMS.
        let is_voice_zcr = (0.002..=0.65).contains(&f.zcr);
        strong[i] = (f.rms >= high_thresh && is_voice_zcr) || f.rms >= high_thresh * 2.2;
        weak[i] = f.rms >= low_thresh && (0.002..=0.62).contains(&f.zcr);
    }

    // Bidirectional hysteresis: grow strong speech frames into contiguous weak speech tails/onsets.
    let mut active = strong;
    for i in 1..active.len() {
        if active[i - 1] && weak[i] {
            active[i] = true;
        }
    }
    for i in (0..active.len().saturating_sub(1)).rev() {
        if active[i + 1] && weak[i] {
            active[i] = true;
        }
    }
    active
}

fn bridge_short_gaps(mask: &mut [bool], min_pause_frames: usize) {
    let len = mask.len();
    let mut i = 0;
    while i < len {
        if mask[i] {
            i += 1;
            continue;
        }
        let gap_start = i;
        while i < len && !mask[i] {
            i += 1;
        }
        let gap_end = i;
        let has_left_speech = gap_start > 0 && mask[gap_start - 1];
        let has_right_speech = gap_end < len && mask[gap_end];
        if has_left_speech && has_right_speech && (gap_end - gap_start) < min_pause_frames {
            for slot in &mut mask[gap_start..gap_end] {
                *slot = true;
            }
        }
    }
}

/// Splits a segment `[seg_start, seg_end)` longer than `max_slice_samples` into contiguous
/// sub-slices `<= max_slice_samples` by cutting at the lowest-energy pause/breath dip.
fn split_long_segment(
    seg_start: usize,
    seg_end: usize,
    max_slice_samples: usize,
    frame_len: usize,
    frames: &[FrameMetrics],
    out: &mut Vec<(usize, usize)>,
) {
    let mut cur = seg_start;
    while seg_end.saturating_sub(cur) > max_slice_samples {
        let remaining = seg_end - cur;

        // Choose a search window inside `[cur, cur + max_slice_samples]` that keeps pieces balanced
        // and strictly `<= max_slice_samples`.
        let (search_lo, search_hi) = if remaining <= max_slice_samples * 2 {
            // One split suffices: constrain search so BOTH halves are <= max_slice_samples.
            let lo = seg_end.saturating_sub(max_slice_samples).max(cur + frame_len);
            let hi = (cur + max_slice_samples).min(seg_end.saturating_sub(frame_len));
            if lo < hi {
                (lo, hi)
            } else {
                (cur + remaining / 2, cur + remaining / 2)
            }
        } else {
            let lo = cur + (max_slice_samples * 55 / 100);
            let hi = cur + max_slice_samples;
            (lo, hi)
        };

        let split_at = find_quietest_split(search_lo, search_hi, frame_len, frames)
            .clamp(cur + 1, cur + max_slice_samples)
            .min(seg_end - 1);

        out.push((cur, split_at));
        cur = split_at;
    }

    if cur < seg_end {
        out.push((cur, seg_end));
    }
}

/// Finds the sample boundary inside `[search_lo, search_hi]` with minimal smoothed local energy
/// (4-frame ~80 ms window) so splits occur at natural breath pauses rather than mid-phoneme.
fn find_quietest_split(
    search_lo: usize,
    search_hi: usize,
    frame_len: usize,
    frames: &[FrameMetrics],
) -> usize {
    if search_lo >= search_hi || frames.is_empty() {
        return search_lo;
    }

    let f_lo = (search_lo / frame_len).min(frames.len() - 1);
    let f_hi = (search_hi / frame_len).min(frames.len() - 1);

    let mut best_frame = f_hi;
    let mut best_energy = f32::INFINITY;

    for f in f_lo..=f_hi {
        // Smoothed 3-frame (~60 ms) local RMS energy centered at `f`.
        let w_start = f.saturating_sub(1);
        let w_end = (f + 1).min(frames.len() - 1);
        let count = (w_end - w_start + 1) as f32;
        let local_energy: f32 = frames[w_start..=w_end].iter().map(|m| m.rms).sum::<f32>() / count;

        if local_energy < best_energy {
            best_energy = local_energy;
            best_frame = f;
        }
    }

    let candidate = best_frame * frame_len + frame_len / 2;
    candidate.clamp(search_lo, search_hi)
}

#[inline]
fn samples_to_ms(samples: usize, sample_rate: u32) -> u64 {
    if sample_rate == 0 {
        return 0;
    }
    ((samples as u128 * 1000) / (sample_rate as u128)) as u64
}

#[inline]
fn div_ceil_u32(a: u32, b: u32) -> u32 {
    if b == 0 {
        return 0;
    }
    a.div_ceil(b)
}
