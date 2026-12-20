//! Stateful anti-aliased mono mixer and Catmull-Rom resampler targeting 16 kHz.

use std::f64::consts::PI;

/// Target sample rate expected by Whisper / ASR pipelines (16 kHz mono).
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Second-order IIR biquad section using Direct Form II Transposed (`f64` state).
#[derive(Debug, Clone)]
struct BiquadLowPass {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadLowPass {
    fn new(sample_rate: u32, cutoff_hz: f64, q: f64) -> Self {
        let omega = 2.0 * PI * cutoff_hz / (sample_rate as f64);
        let sin_w = omega.sin();
        let cos_w = omega.cos();
        let alpha = sin_w / (2.0 * q);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 - cos_w) * 0.5) / a0;
        let b1 = (1.0 - cos_w) / a0;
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
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// 4th-order Butterworth low-pass anti-aliasing filter (two cascaded biquads).
#[derive(Debug, Clone)]
struct Butterworth4LowPass {
    stage1: BiquadLowPass,
    stage2: BiquadLowPass,
}

impl Butterworth4LowPass {
    fn new(sample_rate: u32, cutoff_hz: f64) -> Self {
        // Exact 4th-order Butterworth pole Q values:
        // Q1 = 1 / (2 cos(pi/8)), Q2 = 1 / (2 cos(3*pi/8))
        const Q1: f64 = 0.541_196_100_146_197;
        const Q2: f64 = 1.306_562_964_876_376_6;
        let clamped_cutoff = cutoff_hz.clamp(20.0, 0.48 * sample_rate as f64);
        Self {
            stage1: BiquadLowPass::new(sample_rate, clamped_cutoff, Q1),
            stage2: BiquadLowPass::new(sample_rate, clamped_cutoff, Q2),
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

/// Stateful streaming anti-aliased Catmull-Rom resampler.
///
/// Handles arbitrary sample rate conversions (e.g. 44.1 kHz, 48 kHz, 96 kHz, 8 kHz -> 16 kHz)
/// with zero phase drift, 4th-order Butterworth anti-aliasing on downsampling, and exact
/// rational sample count tracking.
#[derive(Debug, Clone)]
pub struct Resampler {
    src_rate: u32,
    dst_rate: u32,
    lpf: Option<Butterworth4LowPass>,
    /// Sliding 4-sample window `[s[center-1], s[center], s[center+1], s[center+2]]`.
    window: [f32; 4],
    /// Number of real input samples pushed via `process_mono`.
    real_in: u64,
    /// Input index corresponding to `window[1]` once `real_in >= 3`.
    center_idx: u64,
    /// Next output sample index to emit.
    out_index: u64,
    /// Last filtered input sample (used for tail clamping on `flush`).
    last_sample: f32,
    /// Reusable mono mix scratch buffer for interleaved input.
    mono_scratch: Vec<f32>,
    /// Smoothed per-channel energy tracker to detect dead/unplugged channels on stereo/USB interfaces.
    channel_energy: Vec<f64>,
}

impl Resampler {
    /// Creates a new stateful resampler converting `src_rate` Hz -> `dst_rate` Hz.
    ///
    /// Invalid zero sample rates are safely clamped to `TARGET_SAMPLE_RATE`.
    pub fn new(src_rate: u32, dst_rate: u32) -> Self {
        let src_rate = src_rate.max(1);
        let dst_rate = dst_rate.max(1);

        // Engage 4th-order Butterworth anti-aliasing LPF whenever downsampling.
        // Cutoff at 0.44 * dst_rate (7.04 kHz for 16 kHz) keeps voice passband flat
        // while strongly suppressing aliasing above the 8 kHz target Nyquist.
        let lpf = if src_rate > dst_rate {
            Some(Butterworth4LowPass::new(src_rate, 0.44 * dst_rate as f64))
        } else {
            None
        };

        Self {
            src_rate,
            dst_rate,
            lpf,
            window: [0.0; 4],
            real_in: 0,
            center_idx: 0,
            out_index: 0,
            last_sample: 0.0,
            mono_scratch: Vec::new(),
            channel_energy: Vec::new(),
        }
    }

    /// Creates a resampler targeting 16,000 Hz.
    pub fn to_16k(src_rate: u32) -> Self {
        Self::new(src_rate, TARGET_SAMPLE_RATE)
    }

    /// Source sample rate in Hz.
    pub fn src_rate(&self) -> u32 {
        self.src_rate
    }

    /// Destination sample rate in Hz.
    pub fn dst_rate(&self) -> u32 {
        self.dst_rate
    }

    /// Resets internal filter and phase state so the resampler can be reused.
    pub fn reset(&mut self) {
        if let Some(lpf) = &mut self.lpf {
            lpf.reset();
        }
        self.window = [0.0; 4];
        self.real_in = 0;
        self.center_idx = 0;
        self.out_index = 0;
        self.last_sample = 0.0;
        self.channel_energy.clear();
    }

    /// Mixes interleaved multi-channel `f32` samples to mono and resamples into `out`.
    ///
    /// Automatically detects dead/silent unused channels on stereo/multi-channel USB audio
    /// interfaces (channels with `< 1%` of the strongest channel's energy) so active mono
    /// microphones never suffer a `-6 dB` averaging loss.
    pub fn process_interleaved(&mut self, interleaved: &[f32], channels: usize, out: &mut Vec<f32>) {
        if interleaved.is_empty() || channels == 0 {
            return;
        }
        if channels == 1 {
            self.process_mono(interleaved, out);
            return;
        }

        let frames = interleaved.len() / channels;
        if frames == 0 {
            return;
        }

        if self.channel_energy.len() != channels {
            self.channel_energy.clear();
            self.channel_energy.resize(channels, 0.0);
        }

        // Accumulate chunk energy per channel and blend with slow decay so dead channels
        // are detected immediately on chunk 1 while staying stable across brief pauses.
        let mut chunk_energy = [0.0f64; 16];
        let use_stack = channels <= chunk_energy.len();
        let mut heap_energy = if use_stack {
            Vec::new()
        } else {
            vec![0.0f64; channels]
        };
        let energies: &mut [f64] = if use_stack {
            &mut chunk_energy[..channels]
        } else {
            &mut heap_energy
        };

        for frame in interleaved.chunks_exact(channels) {
            for (c, &s) in frame.iter().enumerate() {
                let v = sanitize_sample(s) as f64;
                energies[c] += v * v;
            }
        }
        let inv_frames = 1.0 / (frames as f64);
        for (tracked, &chunk_e) in self.channel_energy.iter_mut().zip(energies.iter()) {
            let mean_sq = chunk_e * inv_frames;
            *tracked = *tracked * 0.985 + mean_sq;
        }

        let max_energy = self
            .channel_energy
            .iter()
            .copied()
            .fold(0.0f64, f64::max);

        self.mono_scratch.clear();
        self.mono_scratch.reserve(frames);

        if channels == 2 && max_energy > 1e-12 {
            let e0 = self.channel_energy[0];
            let e1 = self.channel_energy[1];
            let (pairs, _) = interleaved.as_chunks::<2>();
            if e1 < 0.01 * e0 {
                for &[l, _] in pairs {
                    self.mono_scratch.push(sanitize_sample(l));
                }
            } else if e0 < 0.01 * e1 {
                for &[_, r] in pairs {
                    self.mono_scratch.push(sanitize_sample(r));
                }
            } else {
                for &[l, r] in pairs {
                    self.mono_scratch
                        .push((sanitize_sample(l) + sanitize_sample(r)) * 0.5);
                }
            }
        } else if max_energy > 1e-12 {
            let active_thresh = 0.01 * max_energy;
            let active_count = self
                .channel_energy
                .iter()
                .filter(|&&e| e >= active_thresh)
                .count();
            if active_count > 0 && active_count < channels {
                let inv_active = 1.0 / (active_count as f32);
                for frame in interleaved.chunks_exact(channels) {
                    let mut sum = 0.0f32;
                    for (c, &s) in frame.iter().enumerate() {
                        if self.channel_energy[c] >= active_thresh {
                            sum += sanitize_sample(s);
                        }
                    }
                    self.mono_scratch.push(sum * inv_active);
                }
            } else {
                let inv_ch = 1.0 / (channels as f32);
                for frame in interleaved.chunks_exact(channels) {
                    let mut sum = 0.0f32;
                    for &s in frame {
                        sum += sanitize_sample(s);
                    }
                    self.mono_scratch.push(sum * inv_ch);
                }
            }
        } else {
            let inv_ch = 1.0 / (channels as f32);
            for frame in interleaved.chunks_exact(channels) {
                let mut sum = 0.0f32;
                for &s in frame {
                    sum += sanitize_sample(s);
                }
                self.mono_scratch.push(sum * inv_ch);
            }
        }

        // Borrow split: temporarily take mono_scratch to satisfy borrow checker with zero reallocs.
        let mono = std::mem::take(&mut self.mono_scratch);
        self.process_mono(&mono, out);
        self.mono_scratch = mono;
    }

    /// Processes a chunk of mono `f32` samples, appending resampled output into `out`.
    pub fn process_mono(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }

        // Exact passthrough fast path when sample rates already match.
        if self.src_rate == self.dst_rate {
            out.reserve(input.len());
            for &s in input {
                let clean = sanitize_sample(s);
                out.push(clean);
                self.last_sample = clean;
            }
            self.real_in += input.len() as u64;
            self.out_index += input.len() as u64;
            return;
        }

        let estimated = ((input.len() as u128 * self.dst_rate as u128) / self.src_rate as u128)
            .saturating_add(4) as usize;
        out.reserve(estimated);

        for &raw in input {
            let clean = sanitize_sample(raw);
            let filtered = match &mut self.lpf {
                Some(lpf) => lpf.process(clean),
                None => clean,
            };
            self.last_sample = filtered;
            self.push_filtered(filtered, out);
        }
    }

    /// Flushes the final 2-sample Catmull-Rom lookahead tail after the last input chunk.
    ///
    /// Safe to call once at the end of a recording or file; returns any final tail samples
    /// so the total emitted length matches `ceil(real_in * dst_rate / src_rate)` exactly.
    pub fn flush(&mut self, out: &mut Vec<f32>) {
        if self.src_rate == self.dst_rate || self.real_in == 0 {
            return;
        }

        let total_in = self.real_in;
        let pad = self.last_sample;

        // If fewer than 3 samples arrived in total, complete the initial 4-sample window.
        if total_in == 1 {
            self.window[2] = pad;
            self.window[3] = pad;
            self.center_idx = 0;
            self.emit_up_to(total_in, out);
            return;
        }
        if total_in == 2 {
            self.window[3] = pad;
            self.center_idx = 0;
            self.emit_up_to(1, out);
            self.window = [self.window[1], self.window[2], self.window[3], pad];
            self.center_idx = 1;
            self.emit_up_to(total_in, out);
            return;
        }

        // Normal case (`total_in >= 3`): `center_idx` is currently `total_in - 3`.
        // Push 2 tail-clamped samples so `center_idx` reaches `total_in - 2` and `total_in - 1`.
        for _ in 0..2 {
            self.window = [self.window[1], self.window[2], self.window[3], pad];
            self.center_idx += 1;
            let limit = (self.center_idx + 1).min(total_in);
            self.emit_up_to(limit, out);
        }
    }

    #[inline]
    fn push_filtered(&mut self, x: f32, out: &mut Vec<f32>) {
        match self.real_in {
            0 => {
                // Clamp s[-1] = s[0] = x
                self.window = [x, x, x, x];
                self.real_in = 1;
            }
            1 => {
                self.window[2] = x;
                self.real_in = 2;
            }
            2 => {
                self.window[3] = x;
                self.real_in = 3;
                self.center_idx = 0;
                self.emit_up_to(1, out);
            }
            _ => {
                self.window = [self.window[1], self.window[2], self.window[3], x];
                self.real_in += 1;
                self.center_idx += 1;
                self.emit_up_to(self.center_idx + 1, out);
            }
        }
    }

    /// Emits all output samples whose continuous input position `t = out_index * src / dst`
    /// lies strictly below `upper_input_idx`.
    #[inline]
    fn emit_up_to(&mut self, upper_input_idx: u64, out: &mut Vec<f32>) {
        let src = self.src_rate as u128;
        let dst = self.dst_rate as u128;
        let limit_num = (upper_input_idx as u128) * dst;

        while (self.out_index as u128) * src < limit_num {
            let t = (self.out_index as f64 * self.src_rate as f64) / (self.dst_rate as f64);
            let frac = (t - self.center_idx as f64).clamp(0.0, 1.0) as f32;
            let sample = catmull_rom(
                self.window[0],
                self.window[1],
                self.window[2],
                self.window[3],
                frac,
            );
            out.push(sample);
            self.out_index += 1;
        }
    }
}

/// Mixes interleaved multi-channel `f32` audio into mono, automatically skipping dead/silent
/// channels (`< 1%` of the active channel's energy) so stereo USB interfaces with one active mic
/// do not suffer a `-6 dB` drop.
pub fn mix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if interleaved.is_empty() || channels == 0 {
        return Vec::new();
    }
    if channels == 1 {
        return interleaved.iter().map(|&s| sanitize_sample(s)).collect();
    }
    let frames = interleaved.len() / channels;
    if frames == 0 {
        return Vec::new();
    }

    let mut energies = vec![0.0f64; channels];
    for frame in interleaved.chunks_exact(channels) {
        for (c, &s) in frame.iter().enumerate() {
            let v = sanitize_sample(s) as f64;
            energies[c] += v * v;
        }
    }
    let max_energy = energies.iter().copied().fold(0.0f64, f64::max);

    let mut mono = Vec::with_capacity(frames);
    if channels == 2 && max_energy > 1e-12 {
        let (pairs, _) = interleaved.as_chunks::<2>();
        if energies[1] < 0.01 * energies[0] {
            for &[l, _] in pairs {
                mono.push(sanitize_sample(l));
            }
            return mono;
        } else if energies[0] < 0.01 * energies[1] {
            for &[_, r] in pairs {
                mono.push(sanitize_sample(r));
            }
            return mono;
        }
    }

    if max_energy > 1e-12 {
        let active_thresh = 0.01 * max_energy;
        let active_count = energies.iter().filter(|&&e| e >= active_thresh).count();
        if active_count > 0 && active_count < channels {
            let inv_active = 1.0 / (active_count as f32);
            for frame in interleaved.chunks_exact(channels) {
                let mut sum = 0.0f32;
                for (c, &s) in frame.iter().enumerate() {
                    if energies[c] >= active_thresh {
                        sum += sanitize_sample(s);
                    }
                }
                mono.push(sum * inv_active);
            }
            return mono;
        }
    }

    let inv_ch = 1.0 / (channels as f32);
    for frame in interleaved.chunks_exact(channels) {
        let mut sum = 0.0f32;
        for &s in frame {
            sum += sanitize_sample(s);
        }
        mono.push(sum * inv_ch);
    }
    mono
}

/// Convenience one-shot helper: mixes interleaved `channels` at `src_rate` to 16 kHz mono `f32`.
pub fn resample_to_16k_mono(interleaved: &[f32], src_rate: u32, channels: usize) -> Vec<f32> {
    let mut resampler = Resampler::to_16k(src_rate);
    let frames = interleaved.len().checked_div(channels).unwrap_or(0);
    let est = ((frames as u128 * TARGET_SAMPLE_RATE as u128) / (src_rate.max(1) as u128))
        .saturating_add(8) as usize;
    let mut out = Vec::with_capacity(est);
    resampler.process_interleaved(interleaved, channels, &mut out);
    resampler.flush(&mut out);
    out
}

#[inline]
fn sanitize_sample(s: f32) -> f32 {
    if s.is_finite() { s } else { 0.0 }
}

/// 4-point Catmull-Rom cubic Hermite interpolation at `t in [0, 1]`.
#[inline]
fn catmull_rom(s0: f32, s1: f32, s2: f32, s3: f32, t: f32) -> f32 {
    let a0 = -0.5 * s0 + 1.5 * s1 - 1.5 * s2 + 0.5 * s3;
    let a1 = s0 - 2.5 * s1 + 2.0 * s2 - 0.5 * s3;
    let a2 = -0.5 * s0 + 0.5 * s2;
    let a3 = s1;
    ((a0 * t + a1) * t + a2) * t + a3
}
