//! Studio-grade Apple-tactile dictation earcons (`Start` / `Stop` / `Cancel`) synthesized in pure
//! Rust at stereo `48 kHz` and played click-free through native macOS `NSSound` (zero cold `cpal`
//! HAL pops, zero subprocess spawning, zero AirPods HFP stalls).
//!
//! Presets ([`CueStyle`]):
//! - `SubtleGlass` (default): soft crystalline C5->F5 / F5->D5 / D4->A3 harmonic bell earcons
//! - `WarmDroplet`: organic pitch-gliding liquid droplets
//! - `SoftTap`: ultra-crisp 60–68 ms tactile tap with filtered air transient
//! - `MacosTink`: native macOS `NSSound("Tink")` / `NSSound("Pop")` + procedural `SoftTap` cancel
//! - `Off`: completely silent

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::debug;

/// Native stereo synthesis sample rate for studio-grade earcons.
pub const CUE_SAMPLE_RATE: u32 = 48_000;

/// Minimum spacing between successive cue triggers (prevents rapid-tap double-firing).
const DEBOUNCE_WINDOW: Duration = Duration::from_millis(30);

/// Tactile dictation cue type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CueKind {
    /// Soft ascending earcon when recording begins.
    Start,
    /// Soft resolving earcon when recording completes.
    Stop,
    /// Subtle muted low descending double-tone when dictation is cancelled.
    Cancel,
}

/// Tactile sound preset selectable in Settings → Audio & Ducking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CueStyle {
    #[default]
    SubtleGlass,
    WarmDroplet,
    SoftTap,
    MacosTink,
    Off,
}

impl CueStyle {
    pub const fn all() -> [Self; 5] {
        [
            Self::SubtleGlass,
            Self::WarmDroplet,
            Self::SoftTap,
            Self::MacosTink,
            Self::Off,
        ]
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SubtleGlass => "subtle_glass",
            Self::WarmDroplet => "warm_droplet",
            Self::SoftTap => "soft_tap",
            Self::MacosTink => "macos_tink",
            Self::Off => "off",
        }
    }

    pub const fn display_label(self) -> &'static str {
        match self {
            Self::SubtleGlass => "Glass",
            Self::WarmDroplet => "Droplet",
            Self::SoftTap => "Tap",
            Self::MacosTink => "Tink",
            Self::Off => "Off",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "warm_droplet" | "droplet" => Self::WarmDroplet,
            "soft_tap" | "tap" => Self::SoftTap,
            "macos_tink" | "tink" => Self::MacosTink,
            "off" | "none" | "silent" => Self::Off,
            _ => Self::SubtleGlass,
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::SubtleGlass => 0,
            Self::WarmDroplet => 1,
            Self::SoftTap => 2,
            Self::MacosTink => 3,
            Self::Off => 4,
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::WarmDroplet,
            2 => Self::SoftTap,
            3 => Self::MacosTink,
            4 => Self::Off,
            _ => Self::SubtleGlass,
        }
    }
}

/// Configuration for tactile audio cue playback.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CueConfig {
    pub enabled: bool,
    #[serde(default)]
    pub style: CueStyle,
    /// User volume scalar in `0.0..=1.0` (mapped via perceptual `vol.powf(1.8)` on top of
    /// each preset's calibrated `-22..-25 dBFS` loudness; default `1.0`).
    pub gain: f32,
}

impl Default for CueConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            style: CueStyle::SubtleGlass,
            gain: 1.0,
        }
    }
}

/// Runtime-toggleable tactile audio cue player (`Send + Sync`).
#[derive(Debug, Clone)]
pub struct CuePlayer {
    enabled: Arc<AtomicBool>,
    style: Arc<AtomicU8>,
    gain: f32,
}

impl Default for CuePlayer {
    fn default() -> Self {
        Self::new(CueConfig::default())
    }
}

impl CuePlayer {
    pub fn new(cfg: CueConfig) -> Self {
        Self {
            enabled: Arc::new(AtomicBool::new(cfg.enabled)),
            style: Arc::new(AtomicU8::new(cfg.style.to_u8())),
            gain: cfg.gain.clamp(0.0, 1.0),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed) && self.style() != CueStyle::Off
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn style(&self) -> CueStyle {
        CueStyle::from_u8(self.style.load(Ordering::Relaxed))
    }

    pub fn set_style(&self, style: CueStyle) {
        self.style.store(style.to_u8(), Ordering::Relaxed);
        self.enabled.store(style != CueStyle::Off, Ordering::Relaxed);
    }

    /// Plays `kind` asynchronously on a fire-and-forget thread if enabled.
    pub fn play(&self, kind: CueKind) {
        let style = self.style();
        if !self.enabled.load(Ordering::Relaxed) || style == CueStyle::Off {
            return;
        }
        play_cue(
            kind,
            CueConfig {
                enabled: true,
                style,
                gain: self.gain,
            },
        );
    }
}

/// Limits concurrent cue playback threads if hotkeys are rapidly tapped.
static ACTIVE_CUE_THREADS: AtomicUsize = AtomicUsize::new(0);
const MAX_CONCURRENT_CUES: usize = 3;

type WavCacheMap = HashMap<(CueStyle, CueKind), Arc<Vec<u8>>>;

static LAST_CUE_INSTANT: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
static WAV_CACHE: OnceLock<Mutex<WavCacheMap>> = OnceLock::new();

fn pass_debounce() -> bool {
    let lock = LAST_CUE_INSTANT.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock();
    let now = Instant::now();
    if let Some(prev) = *guard
        && now.duration_since(prev) < DEBOUNCE_WINDOW
    {
        return false;
    }
    *guard = Some(now);
    true
}

/// Returns cached stereo 48 kHz 16-bit WAV bytes for `(style, kind)` (rendered once at calibrated peak).
pub fn cached_cue_wav(style: CueStyle, kind: CueKind) -> Arc<Vec<u8>> {
    let effective_style = match (style, kind) {
        (CueStyle::MacosTink, CueKind::Cancel) => CueStyle::SoftTap,
        other => other.0,
    };
    let cache = WAV_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().get(&(effective_style, kind)) {
        return Arc::clone(hit);
    }
    let wav = Arc::new(render_cue_wav(effective_style, kind, 1.0));
    cache
        .lock()
        .insert((effective_style, kind), Arc::clone(&wav));
    wav
}

/// Plays a tactile cue asynchronously without blocking.
///
/// On macOS, plays pre-rendered stereo 48 kHz WAV buffers through native `NSSound` (zero cold
/// CoreAudio HAL stream pops, zero external process spawning). Falls back to `cpal` on non-macOS.
pub fn play_cue(kind: CueKind, cfg: CueConfig) {
    let vol_linear = cfg.gain.clamp(0.0, 1.0);
    if !cfg.enabled || cfg.style == CueStyle::Off || vol_linear <= 1e-4 {
        return;
    }
    if !pass_debounce() {
        return;
    }

    let perceptual_vol = vol_linear.powf(1.8).clamp(0.0, 1.0);

    let prev = ACTIVE_CUE_THREADS.fetch_add(1, Ordering::AcqRel);
    if prev >= MAX_CONCURRENT_CUES {
        ACTIVE_CUE_THREADS.fetch_sub(1, Ordering::AcqRel);
        debug!("Skipping overlapping cue {kind:?} (max concurrent cues active)");
        return;
    }

    let spawn_res = thread::Builder::new()
        .name("visk-cue".to_string())
        .spawn(move || {
            struct SlotGuard;
            impl Drop for SlotGuard {
                fn drop(&mut self) {
                    ACTIVE_CUE_THREADS.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let _slot = SlotGuard;

            if let Err(err) = play_cue_platform(cfg.style, kind, perceptual_vol) {
                debug!("Tactile cue {:?}/{:?} skipped: {err}", cfg.style, kind);
            }
        });

    if let Err(err) = spawn_res {
        ACTIVE_CUE_THREADS.fetch_sub(1, Ordering::AcqRel);
        debug!("Failed to spawn cue thread for {kind:?}: {err}");
    }
}

// ============================================================================
// Pure-Rust Studio-Grade Stereo 48 kHz Earcon DSP Engine
// ============================================================================

/// Click-free percussive envelope: raised-cosine attack (`0 -> 1` in `atk_s`) straight into
/// pure exponential decay `exp(-(t - atk_s) / tau_s)` with C¹ continuity and zero discontinuity.
#[inline]
fn percussive_env(t: f32, atk_s: f32, tau_s: f32) -> f32 {
    if t <= 0.0 {
        return 0.0;
    }
    let atk = atk_s.max(1e-4);
    let tau = tau_s.max(1e-4);
    if t < atk {
        0.5 * (1.0 - (PI * t / atk).cos())
    } else {
        (-(t - atk) / tau).exp()
    }
}

/// Partial descriptor: `(freq_multiplier, relative_amp, decay_scale, stereo_detune_hz)`.
#[derive(Clone, Copy)]
struct PartialSpec {
    mult: f32,
    amp: f32,
    decay_scale: f32,
    stereo_detune_hz: f32,
}

#[derive(Clone, Copy)]
enum PitchCurve {
    /// Relative exponential pitch nudge: `f(t) = f_target * (1.0 + delta_p * exp(-t / tau_p))`.
    Relative {
        target_hz: f32,
        delta_p: f32,
        tau_p_s: f32,
    },
    /// Explicit start -> end exponential pitch glide: `f(t) = end_hz + (start_hz - end_hz) * exp(-t / tau_p)`.
    Glide {
        start_hz: f32,
        end_hz: f32,
        tau_p_s: f32,
    },
}

impl PitchCurve {
    #[inline]
    fn freq_at(self, t: f32) -> f32 {
        match self {
            Self::Relative {
                target_hz,
                delta_p,
                tau_p_s,
            } => target_hz * (1.0 + delta_p * (-t / tau_p_s.max(1e-4)).exp()),
            Self::Glide {
                start_hz,
                end_hz,
                tau_p_s,
            } => end_hz + (start_hz - end_hz) * (-t / tau_p_s.max(1e-4)).exp(),
        }
    }
}

struct VoiceSpec<'a> {
    start_ms: f32,
    gain: f32,
    pitch: PitchCurve,
    atk_ms: f32,
    tau_ms: f32,
    partials: &'a [PartialSpec],
}

fn mix_voice(buf_l: &mut [f32], buf_r: &mut [f32], sr: f32, voice: &VoiceSpec<'_>) {
    let start_idx = ((voice.start_ms / 1000.0) * sr).round() as usize;
    if start_idx >= buf_l.len() {
        return;
    }
    let atk_s = voice.atk_ms / 1000.0;
    let tau_s = voice.tau_ms / 1000.0;
    let inv_sr = 1.0 / sr;

    let mut phases_l = vec![0.0f32; voice.partials.len()];
    let mut phases_r = vec![0.0f32; voice.partials.len()];

    for idx in start_idx..buf_l.len() {
        let t = (idx - start_idx) as f32 * inv_sr;
        let base_f = voice.pitch.freq_at(t);
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;

        for (p_idx, p) in voice.partials.iter().enumerate() {
            let f_l = (base_f * p.mult - p.stereo_detune_hz).max(10.0);
            let f_r = (base_f * p.mult + p.stereo_detune_hz).max(10.0);
            let env = percussive_env(t, atk_s, tau_s * p.decay_scale) * p.amp;
            sum_l += phases_l[p_idx].sin() * env;
            sum_r += phases_r[p_idx].sin() * env;
            phases_l[p_idx] = (phases_l[p_idx] + TAU * f_l * inv_sr) % TAU;
            phases_r[p_idx] = (phases_r[p_idx] + TAU * f_r * inv_sr) % TAU;
        }

        buf_l[idx] += sum_l * voice.gain;
        buf_r[idx] += sum_r * voice.gain;
    }
}

/// Mixes a tiny deterministic low-pass-filtered air click transient (`SoftTap`).
fn mix_air_click(buf_l: &mut [f32], buf_r: &mut [f32], sr: f32, dur_ms: f32, gain: f32, lp_hz: f32) {
    let len = (((dur_ms / 1000.0) * sr).round() as usize).min(buf_l.len());
    if len == 0 {
        return;
    }
    let dt = 1.0 / sr;
    let rc = 1.0 / (TAU * lp_hz.max(50.0));
    let alpha = dt / (rc + dt);

    let mut state: u32 = 0x5A17_C0DE;
    let mut lp_y = 0.0f32;

    for i in 0..len {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let white = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        lp_y += alpha * (white - lp_y);
        // Smooth Hann window over the 3 ms click so it never snaps.
        let win = 0.5 * (1.0 - (TAU * (i as f32) / (len.max(1) as f32)).cos());
        let s = lp_y * win * gain;
        buf_l[i] += s;
        buf_r[i] += s;
    }
}

/// Applies a single-pole warmth low-pass filter (`y += alpha * (x - y)`) in place.
fn apply_one_pole_lp(buf: &mut [f32], sr: f32, fc_hz: f32) {
    let dt = 1.0 / sr;
    let rc = 1.0 / (TAU * fc_hz.max(50.0));
    let alpha = dt / (rc + dt);
    let mut y = 0.0f32;
    for s in buf.iter_mut() {
        y += alpha * (*s - y);
        *s = y;
    }
}

/// Applies an `8 ms` final raised-cosine fade-out to exact `0.0` at the end of a buffer.
fn apply_tail_fade(buf: &mut [f32], sr: f32, fade_ms: f32) {
    let fade_len = (((fade_ms / 1000.0) * sr).round() as usize).min(buf.len());
    if fade_len == 0 {
        return;
    }
    let start = buf.len() - fade_len;
    for i in 0..fade_len {
        let r = (i as f32) / (fade_len as f32);
        let win = 0.5 * (1.0 + (PI * r).cos());
        buf[start + i] *= win;
    }
    if let Some(first) = buf.first_mut() {
        *first = 0.0;
    }
    if let Some(last) = buf.last_mut() {
        *last = 0.0;
    }
}

/// Synthesizes a click-free interleaved stereo `f32` earcon for `(style, kind)` at `sample_rate`.
///
/// `volume_scale` (`0.0..=1.0`, default `1.0`) scales each preset's calibrated peak (`0.17–0.19`)
/// through the perceptual curve `volume_scale.powf(1.8)`.
pub fn synthesize_cue_stereo(
    style: CueStyle,
    kind: CueKind,
    sample_rate: u32,
    volume_scale: f32,
) -> Vec<f32> {
    let vol = volume_scale.clamp(0.0, 1.0);
    if style == CueStyle::Off || vol <= 0.0 {
        return Vec::new();
    }
    let effective_style = match (style, kind) {
        (CueStyle::MacosTink, CueKind::Cancel) => CueStyle::SoftTap,
        (CueStyle::MacosTink, _) => CueStyle::SubtleGlass,
        (s, _) => s,
    };

    let sr = sample_rate.max(8_000) as f32;

    let (total_ms, lp_hz, preset_peak) = match (effective_style, kind) {
        (CueStyle::SubtleGlass, CueKind::Start) => (155.0, 3200.0, 0.18),
        (CueStyle::SubtleGlass, CueKind::Stop) => (135.0, 2400.0, 0.17),
        (CueStyle::SubtleGlass, CueKind::Cancel) => (145.0, 1200.0, 0.19),
        (CueStyle::WarmDroplet, CueKind::Start) => (115.0, 2200.0, 0.18),
        (CueStyle::WarmDroplet, CueKind::Stop) => (90.0, 2000.0, 0.17),
        (CueStyle::WarmDroplet, CueKind::Cancel) => (130.0, 1100.0, 0.18),
        (CueStyle::SoftTap, CueKind::Start) => (68.0, 2500.0, 0.18),
        (CueStyle::SoftTap, CueKind::Stop) => (60.0, 2000.0, 0.17),
        (CueStyle::SoftTap, CueKind::Cancel) => (115.0, 1000.0, 0.18),
        _ => return Vec::new(),
    };

    let frames = ((total_ms / 1000.0) * sr).ceil() as usize;
    let mut buf_l = vec![0.0f32; frames];
    let mut buf_r = vec![0.0f32; frames];

    match (effective_style, kind) {
        (CueStyle::SubtleGlass, CueKind::Start) => {
            const P1: &[PartialSpec] = &[
                PartialSpec { mult: 1.0, amp: 1.0, decay_scale: 1.0, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 2.0, amp: 0.09, decay_scale: 0.55, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 4.0, amp: 0.035, decay_scale: 0.35, stereo_detune_hz: 0.0 },
            ];
            const P2: &[PartialSpec] = &[
                PartialSpec { mult: 1.0, amp: 1.0, decay_scale: 1.0, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 2.0, amp: 0.11, decay_scale: 0.55, stereo_detune_hz: 0.5 },
                PartialSpec { mult: 4.0, amp: 0.050, decay_scale: 0.40, stereo_detune_hz: 0.5 },
            ];
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 0.0,
                gain: 0.68,
                pitch: PitchCurve::Relative { target_hz: 523.25, delta_p: 0.025, tau_p_s: 0.012 },
                atk_ms: 5.0,
                tau_ms: 32.0,
                partials: P1,
            });
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 44.0,
                gain: 1.0,
                pitch: PitchCurve::Relative { target_hz: 698.46, delta_p: -0.020, tau_p_s: 0.014 },
                atk_ms: 6.0,
                tau_ms: 38.0,
                partials: P2,
            });
        }
        (CueStyle::SubtleGlass, CueKind::Stop) => {
            const P1: &[PartialSpec] = &[
                PartialSpec { mult: 1.0, amp: 1.0, decay_scale: 1.0, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 2.0, amp: 0.07, decay_scale: 0.55, stereo_detune_hz: 0.0 },
            ];
            const P2: &[PartialSpec] = &[
                PartialSpec { mult: 1.0, amp: 1.0, decay_scale: 1.0, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 2.0, amp: 0.06, decay_scale: 0.50, stereo_detune_hz: 0.4 },
            ];
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 0.0,
                gain: 0.60,
                pitch: PitchCurve::Relative { target_hz: 698.46, delta_p: 0.015, tau_p_s: 0.010 },
                atk_ms: 4.0,
                tau_ms: 24.0,
                partials: P1,
            });
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 34.0,
                gain: 0.95,
                pitch: PitchCurve::Relative { target_hz: 587.33, delta_p: 0.025, tau_p_s: 0.014 },
                atk_ms: 5.0,
                tau_ms: 34.0,
                partials: P2,
            });
        }
        (CueStyle::SubtleGlass, CueKind::Cancel) => {
            const PC: &[PartialSpec] = &[
                PartialSpec { mult: 1.0, amp: 1.0, decay_scale: 1.0, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 1.5, amp: 0.08, decay_scale: 0.45, stereo_detune_hz: 0.0 },
            ];
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 0.0,
                gain: 0.85,
                pitch: PitchCurve::Relative { target_hz: 293.66, delta_p: 0.040, tau_p_s: 0.008 },
                atk_ms: 4.0,
                tau_ms: 22.0,
                partials: PC,
            });
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 58.0,
                gain: 0.95,
                pitch: PitchCurve::Relative { target_hz: 220.00, delta_p: 0.035, tau_p_s: 0.010 },
                atk_ms: 4.0,
                tau_ms: 28.0,
                partials: PC,
            });
        }
        (CueStyle::WarmDroplet, CueKind::Start) => {
            const P: &[PartialSpec] = &[
                PartialSpec { mult: 1.0, amp: 1.0, decay_scale: 1.0, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 2.0, amp: 0.06, decay_scale: 0.45, stereo_detune_hz: 0.4 },
            ];
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 0.0,
                gain: 1.0,
                pitch: PitchCurve::Glide {
                    start_hz: 587.33 - 195.33,
                    end_hz: 587.33,
                    tau_p_s: 0.026,
                },
                atk_ms: 6.0,
                tau_ms: 34.0,
                partials: P,
            });
        }
        (CueStyle::WarmDroplet, CueKind::Stop) => {
            const P: &[PartialSpec] = &[
                PartialSpec { mult: 1.0, amp: 1.0, decay_scale: 1.0, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 2.0, amp: 0.05, decay_scale: 0.40, stereo_detune_hz: 0.4 },
            ];
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 0.0,
                gain: 1.0,
                pitch: PitchCurve::Glide {
                    start_hz: 392.0 + 195.33,
                    end_hz: 392.0,
                    tau_p_s: 0.016,
                },
                atk_ms: 4.0,
                tau_ms: 24.0,
                partials: P,
            });
        }
        (CueStyle::WarmDroplet, CueKind::Cancel) => {
            const PURE: &[PartialSpec] = &[PartialSpec {
                mult: 1.0,
                amp: 1.0,
                decay_scale: 1.0,
                stereo_detune_hz: 0.0,
            }];
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 0.0,
                gain: 0.85,
                pitch: PitchCurve::Glide { start_hz: 311.0, end_hz: 233.0, tau_p_s: 0.014 },
                atk_ms: 4.0,
                tau_ms: 22.0,
                partials: PURE,
            });
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 54.0,
                gain: 0.95,
                pitch: PitchCurve::Glide { start_hz: 262.0, end_hz: 196.0, tau_p_s: 0.016 },
                atk_ms: 4.0,
                tau_ms: 22.0,
                partials: PURE,
            });
        }
        (CueStyle::SoftTap, CueKind::Start) => {
            const P: &[PartialSpec] = &[
                PartialSpec { mult: 1.0, amp: 1.0, decay_scale: 1.0, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 2.0, amp: 0.05, decay_scale: 0.45, stereo_detune_hz: 0.0 },
            ];
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 0.0,
                gain: 1.0,
                pitch: PitchCurve::Relative { target_hz: 659.25, delta_p: 0.08, tau_p_s: 0.005 },
                atk_ms: 2.5,
                tau_ms: 15.0,
                partials: P,
            });
            mix_air_click(&mut buf_l, &mut buf_r, sr, 3.0, 0.08, 1400.0);
        }
        (CueStyle::SoftTap, CueKind::Stop) => {
            const P: &[PartialSpec] = &[
                PartialSpec { mult: 1.0, amp: 1.0, decay_scale: 1.0, stereo_detune_hz: 0.0 },
                PartialSpec { mult: 2.0, amp: 0.04, decay_scale: 0.45, stereo_detune_hz: 0.0 },
            ];
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 0.0,
                gain: 1.0,
                pitch: PitchCurve::Relative { target_hz: 493.88, delta_p: 0.07, tau_p_s: 0.005 },
                atk_ms: 2.5,
                tau_ms: 13.0,
                partials: P,
            });
            mix_air_click(&mut buf_l, &mut buf_r, sr, 3.0, 0.07, 1000.0);
        }
        (CueStyle::SoftTap, CueKind::Cancel) => {
            const P: &[PartialSpec] = &[PartialSpec {
                mult: 1.0,
                amp: 1.0,
                decay_scale: 1.0,
                stereo_detune_hz: 0.0,
            }];
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 0.0,
                gain: 0.85,
                pitch: PitchCurve::Relative { target_hz: 246.94, delta_p: 0.06, tau_p_s: 0.005 },
                atk_ms: 3.0,
                tau_ms: 15.0,
                partials: P,
            });
            mix_voice(&mut buf_l, &mut buf_r, sr, &VoiceSpec {
                start_ms: 48.0,
                gain: 0.95,
                pitch: PitchCurve::Relative { target_hz: 246.94, delta_p: 0.06, tau_p_s: 0.005 },
                atk_ms: 3.0,
                tau_ms: 15.0,
                partials: P,
            });
        }
        _ => {}
    }

    // Apply warmth single-pole LP filter + final 8 ms raised-cosine fade to exact zero.
    apply_one_pole_lp(&mut buf_l, sr, lp_hz);
    apply_one_pole_lp(&mut buf_r, sr, lp_hz);
    apply_tail_fade(&mut buf_l, sr, 8.0);
    apply_tail_fade(&mut buf_r, sr, 8.0);

    // Calibrated peak normalization (`0.17–0.19` * perceptual volume curve).
    let target_peak = preset_peak * vol.powf(1.8);
    let peak = buf_l
        .iter()
        .chain(buf_r.iter())
        .map(|s| s.abs())
        .fold(0.0f32, f32::max);
    if peak > 1e-6 {
        let scale = target_peak / peak;
        for s in &mut buf_l {
            *s = (*s * scale).clamp(-1.0, 1.0);
        }
        for s in &mut buf_r {
            *s = (*s * scale).clamp(-1.0, 1.0);
        }
    }

    // Interleave L/R stereo frames.
    let mut out = Vec::with_capacity(frames * 2);
    for (l, r) in buf_l.into_iter().zip(buf_r) {
        out.push(l);
        out.push(r);
    }
    out
}

/// Mono compatibility wrapper synthesizing the default `SubtleGlass` earcon at `sample_rate`
/// normalized to exact `gain` peak.
pub fn synthesize_cue(kind: CueKind, sample_rate: u32, gain: f32) -> Vec<f32> {
    let gain = gain.clamp(0.0, 1.0);
    if gain <= 0.0 {
        return Vec::new();
    }
    let stereo = synthesize_cue_stereo(CueStyle::SubtleGlass, kind, sample_rate, 1.0);
    let mut mono: Vec<f32> = stereo
        .as_chunks::<2>()
        .0
        .iter()
        .map(|lr| 0.5 * (lr[0] + lr[1]))
        .collect();
    let peak = mono.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if peak > 1e-6 {
        let scale = gain / peak;
        for s in &mut mono {
            *s = (*s * scale).clamp(-1.0, 1.0);
        }
    }
    if let Some(first) = mono.first_mut() {
        *first = 0.0;
    }
    if let Some(last) = mono.last_mut() {
        *last = 0.0;
    }
    mono
}

/// Encodes a stereo `48 kHz` 16-bit PCM RIFF/WAVE buffer in memory (zero disk I/O).
pub fn render_cue_wav(style: CueStyle, kind: CueKind, volume_scale: f32) -> Vec<u8> {
    let stereo = synthesize_cue_stereo(style, kind, CUE_SAMPLE_RATE, volume_scale);
    let num_samples = stereo.len();
    let data_bytes = (num_samples * 2) as u32;
    let file_size = 36u32.saturating_add(data_bytes);

    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&file_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM subchunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&2u16.to_le_bytes()); // Stereo (2 channels)
    wav.extend_from_slice(&CUE_SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(CUE_SAMPLE_RATE * 4).to_le_bytes()); // Byte rate = sr * 2ch * 2bytes
    wav.extend_from_slice(&4u16.to_le_bytes()); // Block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    for s in stereo {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        wav.extend_from_slice(&q.to_le_bytes());
    }
    wav
}

// ============================================================================
// Platform Playback (macOS native `NSSound`; non-macOS `cpal` fallback)
// ============================================================================

#[cfg(target_os = "macos")]
fn play_cue_platform(style: CueStyle, kind: CueKind, perceptual_vol: f32) -> Result<(), String> {
    use objc2::AnyThread;
    use objc2::rc::autoreleasepool;
    use objc2_app_kit::NSSound;
    use objc2_foundation::{NSData, NSString};

    autoreleasepool(|_| {
        let (sound, eff_vol, fallback_wait_ms) = match (style, kind) {
            (CueStyle::MacosTink, CueKind::Start) => {
                let name = NSString::from_str("Tink");
                let snd = NSSound::soundNamed(&name)
                    .ok_or_else(|| "NSSound('Tink') unavailable".to_string())?;
                (snd, (0.55 * perceptual_vol).clamp(0.0, 1.0), 260u64)
            }
            (CueStyle::MacosTink, CueKind::Stop) => {
                let name = NSString::from_str("Pop");
                let snd = NSSound::soundNamed(&name)
                    .ok_or_else(|| "NSSound('Pop') unavailable".to_string())?;
                (snd, (0.60 * perceptual_vol).clamp(0.0, 1.0), 240u64)
            }
            _ => {
                let wav = cached_cue_wav(style, kind);
                if wav.len() <= 44 {
                    return Ok(());
                }
                let data = NSData::with_bytes(&wav);
                let snd = NSSound::initWithData(NSSound::alloc(), &data)
                    .ok_or_else(|| "NSSound::initWithData returned nil".to_string())?;
                (snd, perceptual_vol, 280u64)
            }
        };

        sound.setVolume(eff_vol);
        if !sound.play() {
            return Err("NSSound::play returned false".to_string());
        }

        // Keep Retained<NSSound> alive until playback naturally completes (bounded timeout).
        let deadline = Instant::now() + Duration::from_millis(fallback_wait_ms + 300);
        while sound.isPlaying() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(12));
        }
        // Tiny drain margin before releasing NSSound so CoreAudio never clips the final frame.
        thread::sleep(Duration::from_millis(15));
        drop(sound);
        Ok(())
    })
}

#[cfg(not(target_os = "macos"))]
fn play_cue_platform(style: CueStyle, kind: CueKind, perceptual_vol: f32) -> Result<(), String> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{SampleFormat, StreamConfig};

    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "no default output device".to_string())?;
    let supported_cfg = device
        .default_output_config()
        .map_err(|e| format!("default output config failed: {e}"))?;

    let sample_format = supported_cfg.sample_format();
    let cfg: StreamConfig = supported_cfg.into();
    let sample_rate = cfg.sample_rate.0;
    let channels = (cfg.channels as usize).max(1);

    let stereo = synthesize_cue_stereo(style, kind, sample_rate, perceptual_vol.powf(1.0 / 1.8));
    if stereo.is_empty() {
        return Ok(());
    }
    let frames_total = stereo.len() / 2;
    let duration_ms = ((frames_total as u64) * 1000) / (sample_rate.max(1) as u64);
    let samples = Arc::new(stereo);
    let cursor = Arc::new(AtomicUsize::new(0));
    let finished = Arc::new(AtomicBool::new(false));

    let err_finished = Arc::clone(&finished);
    let err_fn = move |err: cpal::StreamError| {
        debug!("Audio cue output stream error: {err}");
        err_finished.store(true, Ordering::Release);
    };

    let s_ref = Arc::clone(&samples);
    let c_ref = Arc::clone(&cursor);
    let f_ref = Arc::clone(&finished);

    let stream = match sample_format {
        SampleFormat::F32 => device.build_output_stream(
            &cfg,
            move |out: &mut [f32], _| {
                write_stereo_cue_buffer(out, channels, &s_ref, &c_ref, &f_ref, |v| v);
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_output_stream(
            &cfg,
            move |out: &mut [i16], _| {
                write_stereo_cue_buffer(out, channels, &s_ref, &c_ref, &f_ref, |v| {
                    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16
                });
            },
            err_fn,
            None,
        ),
        other => return Err(format!("unsupported cue output format: {other:?}")),
    }
    .map_err(|e| format!("failed to build cue output stream: {e}"))?;

    stream
        .play()
        .map_err(|e| format!("failed to start cue output stream: {e}"))?;

    let deadline = Instant::now() + Duration::from_millis(duration_ms + 200);
    while !finished.load(Ordering::Acquire) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(8));
    }
    thread::sleep(Duration::from_millis(25));
    drop(stream);
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn write_stereo_cue_buffer<T: Copy>(
    out: &mut [T],
    channels: usize,
    stereo_samples: &[f32],
    cursor: &AtomicUsize,
    finished: &AtomicBool,
    convert: impl Fn(f32) -> T,
) {
    let mut frame_pos = cursor.load(Ordering::Relaxed);
    let total_frames = stereo_samples.len() / 2;
    let zero = convert(0.0);

    for frame in out.chunks_mut(channels) {
        if frame_pos < total_frames {
            let l = stereo_samples[frame_pos * 2];
            let r = stereo_samples[frame_pos * 2 + 1];
            if channels == 1 {
                frame[0] = convert(0.5 * (l + r));
            } else {
                frame[0] = convert(l);
                frame[1] = convert(r);
                for extra in &mut frame[2..] {
                    *extra = zero;
                }
            }
            frame_pos += 1;
        } else {
            for ch in frame.iter_mut() {
                *ch = zero;
            }
        }
    }

    cursor.store(frame_pos, Ordering::Relaxed);
    if frame_pos >= total_frames {
        finished.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percussive_envelope_is_strictly_c0_continuous_with_zero_pop() {
        let atk = 0.005f32;
        let tau = 0.032f32;
        assert_eq!(percussive_env(0.0, atk, tau), 0.0);
        // Right before and right at attack peak must meet smoothly at 1.0 (zero jump!)
        let just_before = percussive_env(atk - 1.0 / 48_000.0, atk, tau);
        let at_peak = percussive_env(atk, atk, tau);
        let just_after = percussive_env(atk + 1.0 / 48_000.0, atk, tau);
        assert!((at_peak - 1.0).abs() < 1e-6);
        assert!((at_peak - just_before).abs() < 0.01);
        assert!((at_peak - just_after).abs() < 0.01);
        assert!(just_after < at_peak);
    }

    #[test]
    fn all_presets_render_click_free_calibrated_stereo_and_valid_wav() {
        for style in [CueStyle::SubtleGlass, CueStyle::WarmDroplet, CueStyle::SoftTap] {
            for kind in [CueKind::Start, CueKind::Stop, CueKind::Cancel] {
                let stereo = synthesize_cue_stereo(style, kind, CUE_SAMPLE_RATE, 1.0);
                assert!(!stereo.is_empty());
                assert_eq!(stereo.len() % 2, 0);

                // Zero endpoints on both channels.
                assert_eq!(stereo[0], 0.0);
                assert_eq!(stereo[1], 0.0);
                assert_eq!(stereo[stereo.len() - 2], 0.0);
                assert_eq!(stereo[stereo.len() - 1], 0.0);

                // Calibrated peak loudness in 0.16..=0.20 (subtle Apple earcon ceiling).
                let peak = stereo.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
                assert!(
                    (0.16..=0.20).contains(&peak),
                    "{style:?}/{kind:?} peak {peak} outside calibrated [0.16, 0.20]"
                );

                // Maximum sample-to-sample step on each channel must stay smooth (no digital snap/pop!).
                let max_step_l = stereo
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| c[0])
                    .collect::<Vec<_>>()
                    .windows(2)
                    .map(|w| (w[1] - w[0]).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_step_l < 0.035,
                    "{style:?}/{kind:?} sample jump {max_step_l} too sharp (potential click/pop)"
                );

                // Valid RIFF/WAVE header in memory.
                let wav = render_cue_wav(style, kind, 1.0);
                assert!(wav.len() > 44);
                assert_eq!(&wav[0..4], b"RIFF");
                assert_eq!(&wav[8..12], b"WAVE");
                assert_eq!(&wav[36..40], b"data");
            }
        }

        // Off style produces empty buffer.
        assert!(synthesize_cue_stereo(CueStyle::Off, CueKind::Start, CUE_SAMPLE_RATE, 1.0).is_empty());

        // SubtleGlass Start has subtle stereo air detune on N2 upper partials (L != R).
        let glass_start = synthesize_cue_stereo(CueStyle::SubtleGlass, CueKind::Start, CUE_SAMPLE_RATE, 1.0);
        let max_lr_diff = glass_start
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| (c[0] - c[1]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_lr_diff > 1e-4, "expected subtle stereo air width on SubtleGlass Start");
    }

    #[test]
    fn cue_style_string_roundtrip() {
        for style in CueStyle::all() {
            assert_eq!(CueStyle::from_str_lossy(style.as_str()), style);
        }
        assert_eq!(CueStyle::from_str_lossy("Glass"), CueStyle::SubtleGlass);
        assert_eq!(CueStyle::from_str_lossy("Droplet"), CueStyle::WarmDroplet);
        assert_eq!(CueStyle::from_str_lossy("Tap"), CueStyle::SoftTap);
        assert_eq!(CueStyle::from_str_lossy("Tink"), CueStyle::MacosTink);
        assert_eq!(CueStyle::from_str_lossy("Off"), CueStyle::Off);
    }
}
