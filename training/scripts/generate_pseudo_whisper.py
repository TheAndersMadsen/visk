#!/usr/bin/env python3
"""
CPU-Only Pseudo-Whisper Synthesis & Tier 1 Front-End DSP Pipeline (70% PyWORLD + 30% Randomized-Pole LPC).

Generates:
  1. Training pseudo-whisper dataset (`--mode train`):
     - Stratified ~15% subset (~9.1 hours, ~3,660 clips) from `train_final.jsonl`, balanced across
       Pure Danish, Pure English, and bidirectional Danglish (`da_with_en` & `en_to_da`),
       heavily prioritizing real human speech over synthetic TTS clips.
     - 70% PyWORLD aperiodic whispered synthesis (F0=0, AP=1, F1 upward warp +100..220 Hz below 1.2 kHz,
       300-400 Hz triangular formant bandwidth broadening, +3..6 dB/oct spectral tilt, 10-18 dB voiced
       frame attenuation, 6-25 dB SNR pink+white room noise, 20% occasional low-level click transient).
     - 30% Randomized-Pole LPC synthesis (25 ms Hann, 10 ms hop, pre-emphasis 0.97, order p=16
       Levinson-Durbin, upward shift of <1.2 kHz poles by +100..220 Hz, pole radius contraction
       gamma in [0.85, 0.94], smooth LSF temporal interpolation, RMS-matched noise excitation,
       10-18 dB voiced drop, 6-25 dB SNR room noise, 20% click transient).
     - Exact 1:1 temporal alignment preserved with `orig_audio_path` (no tempo stretching) so paired
       encoder feature distillation aligns frame-for-frame cleanly.
     - Passed through exact Tier 1 Front-End DSP (`90 Hz 4th-order Butterworth HPF -> 5 ms lookahead
       tanh soft-limiter ceiling -6 dBFS -> noise-gated RMS AGC targeting -18 dBFS`).

  2. Held-out zero-leakage pseudo-whisper eval benchmark (`--mode eval`):
     - 300 held-out clips sampled evenly (75 each) from `eval_hard_danglish`, `eval_fleurs_da`,
       `eval_fleurs_en`, and `eval_real_podcast_danglish` (strict zero overlap with `train_final.jsonl`
       and `val_final.jsonl`).
     - Saves BOTH raw `-45 dBFS` un-preconditioned WAVs (`eval_pseudo_whisper_raw.jsonl`) AND
       Tier 1 DSP preconditioned WAVs (`eval_pseudo_whisper.jsonl`, computed directly from the raw
       `-45 dBFS` WAVs so DSP gain and LoRA gain are cleanly separable).

  3. Real human whispered English eval benchmark (`--mode real-eval`):
     - Downloads ungated real human whispered English clips (`Malfaro43/whisperedAudio-benchmark` Task 2:
       Meta Expresso `whisper` + Meta EARS `whisper`, 24 speakers) and saves BOTH raw 16 kHz mono WAVs
       (`eval_real_whisper_en_raw.jsonl`) AND Tier 1 DSP preconditioned WAVs (`eval_real_whisper_en.jsonl`).

STRICTLY CPU-ONLY: Never imports torch/CUDA; caps worker pool (`--workers 8` default).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

try:
    import pyworld as pw
    HAS_PYWORLD = True
except Exception:
    pw = None
    HAS_PYWORLD = False

SAMPLE_RATE = 16_000
MAX_CLIP_SAMPLES = 30 * SAMPLE_RATE
EPS = 1e-12


# ---------------------------------------------------------------------------
# Helpers & Audio I/O
# ---------------------------------------------------------------------------

def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin_to_db(x: float) -> float:
    return float(20.0 * math.log10(max(float(x), 1e-12)))


def stable_seed_int(key: str, base_seed: int = 42) -> int:
    h = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") & 0x7FFFFFFF


def normalize_text_for_overlap(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "").lower().strip()
    return " ".join(s.split())


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_wav_16k_mono(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1, dtype=np.float32)
    else:
        wav = np.asarray(wav, dtype=np.float32)
    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
    if sr != SAMPLE_RATE:
        g = math.gcd(int(sr), SAMPLE_RATE)
        wav = signal.resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    if len(wav) > MAX_CLIP_SAMPLES:
        wav = wav[:MAX_CLIP_SAMPLES]
    return np.ascontiguousarray(wav, dtype=np.float32)


def write_wav_pcm16(path: Path, x: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x_safe = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -0.9999, 0.9999).astype(np.float32)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.wav")
    sf.write(str(tmp), x_safe, sr, subtype="PCM_16", format="WAV")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Exact Tier 1 Inference Front-End DSP Chain
# ---------------------------------------------------------------------------

def _lookahead_tanh_soft_limiter(
    x: np.ndarray,
    sr: int = SAMPLE_RATE,
    ceiling_dbfs: float = -6.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 35.0,
) -> np.ndarray:
    """
    5 ms lookahead tanh soft-limiter with ceiling at `ceiling_dbfs` (-6 dBFS = 0.5012).
    Uses a causal 5 ms lookahead peak envelope + smooth release + tanh soft-knee saturation
    so clicks/plosives are smoothly tamed without hard clipping harmonics.
    """
    y = np.asarray(x, dtype=np.float64)
    if y.size == 0:
        return y.astype(np.float32)

    ceiling = db_to_lin(ceiling_dbfs)  # -6 dBFS -> 0.501187
    la_samples = max(1, int(round(lookahead_ms * 1e-3 * sr)))  # 80 samples @ 16 kHz

    # True 5 ms lookahead peak envelope: max(|y[n : n + la_samples]|)
    abs_y = np.abs(y)
    # origin=-(la_samples // 2) aligns window [i, i + la_samples - 1]
    env = ndimage.maximum_filter1d(abs_y, size=la_samples, origin=-(la_samples // 2), mode="nearest")

    # Smooth release envelope via 1-pole IIR lowpass on max envelope (fast vectorized via lfilter)
    rel_alpha = math.exp(-1.0 / max(1.0, release_ms * 1e-3 * sr))
    # Combine instant lookahead peak with gentle release tail
    env_smooth = signal.lfilter([1.0 - rel_alpha], [1.0, -rel_alpha], env)
    env_eff = np.maximum(env, env_smooth)

    # Soft-knee tanh gain reduction: linear well below ceiling, smoothly asymptotic to ceiling
    # For env_eff > knee, target peak = ceiling * tanh(env_eff / ceiling)
    knee = 0.55 * ceiling
    gain = np.ones_like(env_eff)
    over = env_eff > knee
    if np.any(over):
        e_ov = env_eff[over]
        # Blend smoothly from linear at knee to tanh saturation
        target_peak = ceiling * np.tanh(e_ov / ceiling)
        gain[over] = np.minimum(1.0, target_peak / (e_ov + EPS))

    out = y * gain
    # Final sample-wise soft safety clamp strictly within ceiling via smooth tanh above 0.92 * ceiling
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = ceiling * np.tanh(out / ceiling)
    return out.astype(np.float32)


def _active_speech_rms(x: np.ndarray, sr: int = SAMPLE_RATE) -> Tuple[float, float, np.ndarray]:
    """
    Compute noise-gated active speech RMS, estimated noise floor dBFS, and frame RMS array.
    20 ms frames, 10 ms hop.
    """
    fl = int(0.020 * sr)  # 320
    hop = int(0.010 * sr)  # 160
    if len(x) < fl:
        rms = float(np.sqrt(np.mean(x * x) + EPS))
        return rms, lin_to_db(rms) - 10.0, np.array([rms], dtype=np.float64)

    n_frames = (len(x) - fl) // hop + 1
    strides = (x.strides[0] * hop, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, fl), strides=strides)
    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + EPS)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))

    # Noise floor estimate from 15th percentile (clamped to realistic mic floor)
    nf_db = float(np.clip(np.percentile(frame_db, 15), -80.0, -25.0))
    gate_db = max(-62.0, nf_db + 6.0)
    active_mask = frame_db >= gate_db

    # Ensure at least top 35% frames are treated as active for very steady noisy whisper
    if int(np.sum(active_mask)) < max(3, int(0.12 * n_frames)):
        thresh = float(np.percentile(frame_db, 65))
        active_mask = frame_db >= thresh

    active_rms = float(np.sqrt(np.mean(frame_rms[active_mask] ** 2) + EPS))
    return active_rms, nf_db, frame_rms


def apply_tier1_frontend_dsp(
    x: np.ndarray,
    sr: int = SAMPLE_RATE,
    hpf_hz: float = 90.0,
    hpf_order: int = 4,
    limiter_ceiling_dbfs: float = -6.0,
    limiter_lookahead_ms: float = 5.0,
    agc_target_dbfs: float = -18.0,
    agc_max_gain_db: float = 38.0,
    agc_min_gain_db: float = -18.0,
) -> np.ndarray:
    """
    Exact Codictate Tier 1 Whisper-Mode Front-End DSP Chain:
      1. 90 Hz 4th-order Butterworth HPF (causal SOS filter)
      2. 5 ms lookahead tanh soft-limiter (ceiling -6 dBFS) to catch pre-AGC clicks/plosives
      3. Noise-gated RMS AGC targeting -18 dBFS active speech RMS (with post-AGC soft ceiling
         protection so boosted peaks never clip PCM16 and remain smoothly limited)
    """
    y = np.asarray(x, dtype=np.float64)
    if y.size == 0:
        return y.astype(np.float32)

    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = y - np.mean(y)

    # Stage 1: 90 Hz 4th-order Butterworth HPF
    sos = signal.butter(hpf_order, hpf_hz / (0.5 * sr), btype="highpass", output="sos")
    y = signal.sosfilt(sos, y)

    # Stage 2: 5 ms lookahead tanh soft-limiter ceiling -6 dBFS (pre-AGC click/plosive tamer)
    y = _lookahead_tanh_soft_limiter(
        y, sr=sr, ceiling_dbfs=limiter_ceiling_dbfs, lookahead_ms=limiter_lookahead_ms
    ).astype(np.float64)

    # Stage 3: Noise-gated RMS AGC targeting -18 dBFS
    active_rms, _, _ = _active_speech_rms(y, sr=sr)
    overall_rms = float(np.sqrt(np.mean(y * y) + EPS))

    target_rms = db_to_lin(agc_target_dbfs)  # -18 dBFS -> 0.125893
    if active_rms > 1e-8:
        gain = target_rms / active_rms
        gain = float(np.clip(gain, db_to_lin(agc_min_gain_db), db_to_lin(agc_max_gain_db)))
        y = y * gain

        # Guard edge case: clip with unusually long silence pauses where overall RMS falls below -23.5 dBFS
        post_overall_rms = float(np.sqrt(np.mean(y * y) + EPS))
        if post_overall_rms < db_to_lin(-23.0) and post_overall_rms > 1e-8:
            extra = min(db_to_lin(-21.5) / post_overall_rms, db_to_lin(6.0))
            y = y * extra

        # Post-AGC lookahead soft-limiter ceiling protection (keeps peaks cleanly <= -6 dBFS / zero clip)
        if float(np.max(np.abs(y))) > db_to_lin(limiter_ceiling_dbfs):
            y = _lookahead_tanh_soft_limiter(
                y, sr=sr, ceiling_dbfs=limiter_ceiling_dbfs, lookahead_ms=limiter_lookahead_ms
            ).astype(np.float64)
            # Gentle makeup if limiter pulled RMS slightly low
            post_rms2 = float(np.sqrt(np.mean(y * y) + EPS))
            if post_rms2 < db_to_lin(-22.5) and post_rms2 > 1e-8:
                makeup = min(db_to_lin(-19.0) / post_rms2, 1.8)
                y = y * makeup
                y = _lookahead_tanh_soft_limiter(
                    y, sr=sr, ceiling_dbfs=-3.0, lookahead_ms=limiter_lookahead_ms
                ).astype(np.float64)
    elif overall_rms > 1e-9:
        y = y * (target_rms / overall_rms)

    return np.clip(y, -0.999, 0.999).astype(np.float32)


# ---------------------------------------------------------------------------
# Noise & Transient Helpers
# ---------------------------------------------------------------------------

def generate_pink_white_noise(n_samples: int, rng: np.random.Generator, pink_ratio: float) -> np.ndarray:
    """Generate zero-mean unit-RMS blend of 1/f pink noise and white Gaussian noise."""
    white = rng.standard_normal(n_samples).astype(np.float64)
    # 1/f^0.5 amplitude shaping in FFT domain -> 1/f power (pink noise)
    n_fft = 1 << (n_samples - 1).bit_length()
    spec = np.fft.rfft(rng.standard_normal(n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE)
    # Roll off cleanly above 60 Hz so DC doesn't explode
    pink_filter = 1.0 / np.sqrt(np.maximum(freqs, 60.0) / 1000.0)
    pink_filter[0] = 0.0
    pink = np.fft.irfft(spec * pink_filter, n=n_fft)[:n_samples]

    white = white / (np.sqrt(np.mean(white * white)) + EPS)
    pink = pink / (np.sqrt(np.mean(pink * pink)) + EPS)
    noise = pink_ratio * pink + (1.0 - pink_ratio) * white
    noise = noise / (np.sqrt(np.mean(noise * noise)) + EPS)
    return noise


def apply_airpods_pro3_channel(
    y: np.ndarray,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    AirPods Pro 3 Bluetooth HFP (16 kHz mSBC / 24 kHz AAC-ELD) Acoustic Channel Profile,
    applied BEFORE Tier 1 front-end DSP:
      1. 4th-order Butterworth bandpass 180 Hz – 6.8 kHz (HFP bandwidth roll-off)
      2. Light high-band spectral attenuation above 5.5 kHz (-4 to -8 dB) + mild subband-coding
         roughness (STFT perceptual quantization jitter / gentle quiet-bin bit starvation)
      3. Subtle 30–60 ms soft onset amplitude ramp on initial speech burst (AirPods H2 noise-gate attack)
    """
    x = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 256:
        return x, {"applied": False}

    # 1. 4th-order Butterworth bandpass 180 Hz - 6.8 kHz
    sos_bp = signal.butter(4, [180.0 / (0.5 * sr), 6800.0 / (0.5 * sr)], btype="bandpass", output="sos")
    x = signal.sosfilt(sos_bp, x)

    # 2. High-band >5.5 kHz attenuation (-4 to -8 dB) + mild subband-coding roughness via STFT
    hf_atten_db = float(rng.uniform(4.0, 8.0))
    roughness_sigma = float(rng.uniform(0.05, 0.11))  # mild mSBC/AAC-ELD subband quantization grain

    nperseg = 256  # 16 ms frame (matches mSBC/AAC-ELD subband frame scale)
    noverlap = 128
    freqs, _, Zxx = signal.stft(x, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    # Smooth high-shelf attenuation above 5.0 -> 6.8 kHz (reaching -hf_atten_db above 5.5 kHz)
    shelf_db = np.zeros_like(freqs)
    m_trans = (freqs >= 5000.0) & (freqs <= 6800.0)
    shelf_db[m_trans] = -hf_atten_db * 0.5 * (1.0 - np.cos(np.pi * (freqs[m_trans] - 5000.0) / 1800.0))
    shelf_db[freqs > 6800.0] = -hf_atten_db
    shelf_lin = 10.0 ** (shelf_db / 20.0)

    mag = np.abs(Zxx) * shelf_lin[:, None]
    phase = np.angle(Zxx)

    # Mild subband-coding roughness: multiplicative magnitude quantization noise + subtle weak-bin gating
    jitter = np.clip(1.0 + rng.normal(0.0, roughness_sigma, size=mag.shape), 0.72, 1.28)
    # Soft psychoacoustic dead-zone on very quiet subbands (>38 dB below frame peak)
    frame_peak = np.max(mag, axis=0, keepdims=True) + EPS
    weak_mask = mag < (frame_peak * db_to_lin(-38.0))
    mag_coded = mag * jitter
    mag_coded = np.where(weak_mask, mag_coded * 0.65, mag_coded)

    # Small phase perturbation above 2.5 kHz (simulates subband codec dispersion)
    phase_jit = np.where(freqs[:, None] > 2500.0, rng.normal(0.0, 0.12, size=phase.shape), 0.0)
    Z_out = mag_coded * np.exp(1j * (phase + phase_jit))
    _, x_coded = signal.istft(Z_out, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    if len(x_coded) >= n:
        x = x_coded[:n]
    else:
        x = np.pad(x_coded, (0, n - len(x_coded)), mode="constant")

    # 3. Subtle 30-60 ms soft onset amplitude ramp on initial speech burst (AirPods H2 noise-gate attack)
    attack_ms = float(rng.uniform(30.0, 60.0))
    attack_samples = max(1, int(round(attack_ms * 1e-3 * sr)))
    fl = int(0.010 * sr)  # 10 ms frames
    n_fr = max(1, n // fl)
    fr_rms = np.array(
        [float(np.sqrt(np.mean(x[i * fl : (i + 1) * fl] ** 2) + EPS)) for i in range(n_fr)],
        dtype=np.float64,
    )
    nf = float(np.percentile(fr_rms, 15))
    p80 = float(np.percentile(fr_rms, 80))
    thresh = max(nf * 2.0, p80 * 0.22)
    above = np.nonzero(fr_rms >= thresh)[0]
    onset_sample = int(above[0] * fl) if len(above) > 0 else 0

    env = np.ones(n, dtype=np.float64)
    # Idle H2 noise gate slightly attenuates pre-onset room tone (-10 dB)
    gate_floor = db_to_lin(-14.0)  # ~0.20
    if onset_sample > 0:
        env[:onset_sample] = gate_floor
    ramp_end = min(n, onset_sample + attack_samples)
    ramp_len = ramp_end - onset_sample
    if ramp_len > 1:
        t = np.linspace(0.0, 1.0, ramp_len, dtype=np.float64)
        # Smooth raised-cosine onset attack
        env[onset_sample:ramp_end] = gate_floor + (1.0 - gate_floor) * 0.5 * (1.0 - np.cos(np.pi * t))

    x = x * env
    return x, {
        "applied": True,
        "bp_hz": [180, 6800],
        "hf_atten_5p5k_db": round(hf_atten_db, 2),
        "subband_roughness": round(roughness_sigma, 4),
        "h2_gate_attack_ms": round(attack_ms, 1),
        "onset_ms": round(onset_sample * 1000.0 / sr, 1),
    }


def add_room_noise_and_clicks(
    y: np.ndarray,
    rng: np.random.Generator,
    snr_db: float,
    add_click: bool,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Add pink+white room/mic noise at target SNR and optional low-level lip/mic click transient."""
    y64 = np.asarray(y, dtype=np.float64).copy()
    active_rms, _, _ = _active_speech_rms(y64, sr=sr)
    if active_rms < 1e-8:
        active_rms = float(np.sqrt(np.mean(y64 * y64) + EPS))

    pink_ratio = float(rng.uniform(0.40, 0.80))
    noise = generate_pink_white_noise(len(y64), rng, pink_ratio=pink_ratio)
    noise_rms = active_rms / db_to_lin(snr_db)
    y64 = y64 + noise * noise_rms

    if add_click and len(y64) > int(0.25 * sr):
        n_clicks = int(rng.integers(1, 3))  # 1 or 2 subtle clicks
        margin = int(0.05 * sr)
        for _ in range(n_clicks):
            pos = int(rng.integers(margin, len(y64) - margin))
            click_len = int(rng.integers(int(0.002 * sr), int(0.006 * sr)))  # 2-6 ms
            t = np.arange(click_len, dtype=np.float64)
            decay = np.exp(-t / max(1.0, click_len * 0.22))
            freq = float(rng.uniform(1200.0, 4200.0))
            impulse = decay * np.sin(2.0 * np.pi * freq * t / sr + rng.uniform(0, 2 * np.pi))
            impulse = impulse / (np.max(np.abs(impulse)) + EPS)
            # Low-level subtle click relative to speech active RMS (keeps clicks realistic, never dominates)
            amp = active_rms * float(rng.uniform(0.6, 2.2))
            end = min(len(y64), pos + click_len)
            y64[pos:end] += amp * impulse[: end - pos]

    return y64


def apply_voiced_attenuation(
    y: np.ndarray,
    voiced_mask: np.ndarray,
    voiced_drop_db: float,
    frame_period_ms: float,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Attenuate originally-voiced frames by 10-18 dB relative to unvoiced frames with 25 ms smoothing."""
    if len(voiced_mask) == 0 or len(y) == 0:
        return y
    drop_lin = db_to_lin(-abs(voiced_drop_db))
    g_frames = np.where(voiced_mask, drop_lin, 1.0).astype(np.float64)

    # Smooth transitions over ~25 ms so voiced/unvoiced edges never click
    smooth_frames = max(3, int(round(25.0 / frame_period_ms)))
    if smooth_frames % 2 == 0:
        smooth_frames += 1
    win = np.hanning(smooth_frames + 2)[1:-1]
    win /= win.sum()
    g_frames = ndimage.convolve1d(g_frames, win, mode="nearest")

    # Upsample gain envelope to sample level
    t_frames = np.arange(len(g_frames), dtype=np.float64) * (frame_period_ms * 1e-3 * sr)
    t_samples = np.arange(len(y), dtype=np.float64)
    g_samples = np.interp(t_samples, t_frames, g_frames)
    return y * g_samples


# ---------------------------------------------------------------------------
# Synthesizer 1 (70%): PyWORLD Whispered Vocoder
# ---------------------------------------------------------------------------

def _build_f1_warp_source_freqs(freqs: np.ndarray, delta_f1_hz: float) -> np.ndarray:
    """
    Build strictly monotonic source-frequency lookup `f_src(f_out)` that shifts spectral
    envelope peaks below 1.2 kHz UPWARD by `delta_f1_hz` (in [100, 220] Hz), tapering smoothly
    from 0 at DC up to full shift in [400, 1200] Hz and back to 0 by 2400 Hz.
    """
    # Smooth envelope g(f) in [0, 1] with max |g'(f)| <= pi / (2 * 400) = 0.00393 < 1/220 = 0.00455
    g = np.zeros_like(freqs)
    # Ramp up over [0, 420] Hz
    m1 = (freqs > 0.0) & (freqs < 420.0)
    g[m1] = 0.5 * (1.0 - np.cos(np.pi * freqs[m1] / 420.0))
    # Plateau over [420, 1200] Hz
    m2 = (freqs >= 420.0) & (freqs <= 1200.0)
    g[m2] = 1.0
    # Smooth taper down over (1200, 2400) Hz
    m3 = (freqs > 1200.0) & (freqs < 2400.0)
    g[m3] = 0.5 * (1.0 + np.cos(np.pi * (freqs[m3] - 1200.0) / 1200.0))

    f_src = freqs - delta_f1_hz * g
    # Enforce strict monotonicity & valid range [0, freqs[-1]]
    f_src = np.clip(f_src, 0.0, freqs[-1])
    f_src = np.maximum.accumulate(f_src)
    return f_src


def synthesize_pseudo_whisper_pyworld(
    x: np.ndarray,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    PyWORLD aperiodic whispered speech synthesizer:
      - dio + stonemask + cheaptrick + d4c at 16 kHz
      - f0[:] = 0.0, ap[:] = 1.0
      - Upward F1 spectral warp below 1.2 kHz (+100..+220 Hz)
      - 300-400 Hz triangular moving average bandwidth broadening in log-power domain
      - +3..6 dB/oct high-shelf spectral tilt + sub-250 Hz F0-band rolloff
      - Synthesize via pw.synthesize
      - Attenuate originally-voiced frames by 10-18 dB relative to unvoiced frames
      - Add pink+white room noise (SNR 6-25 dB) + optional click transient (20%)
    """
    if not HAS_PYWORLD:
        raise RuntimeError("pyworld is not installed")

    n_orig = len(x)
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    in_rms = float(np.sqrt(np.mean(x64 * x64) + EPS))
    if in_rms < 1e-7:
        raise ValueError("Input audio is effectively silent")

    # Normalize to nominal RMS (~0.10) for reliable dio/stonemask voicing detection
    x_norm = x64 * (0.10 / in_rms)
    frame_period = 5.0  # ms

    f0_raw, timeaxis = pw.dio(x_norm, sr, frame_period=frame_period)
    f0 = pw.stonemask(x_norm, f0_raw, timeaxis, sr)
    sp = pw.cheaptrick(x_norm, f0, timeaxis, sr)
    ap = pw.d4c(x_norm, f0, timeaxis, sr)

    voiced_mask = f0 > 0.0

    # Pure aperiodic whisper excitation
    f0_w = np.zeros_like(f0)
    ap_w = np.ones_like(ap)

    # Randomized acoustic parameters per clip
    delta_f1_hz = float(rng.uniform(100.0, 220.0))
    bw_hz = float(rng.uniform(300.0, 400.0))
    tilt_db_per_oct = float(rng.uniform(3.0, 6.0))
    voiced_drop_db = float(rng.uniform(10.0, 18.0))
    snr_db = float(rng.uniform(6.0, 25.0))
    add_click = bool(rng.random() < 0.20)

    n_frames, n_bins = sp.shape
    freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)
    log_sp = np.log(np.maximum(sp, 1e-16))

    # 1. Upward F1 warp below 1.2 kHz
    f_src = _build_f1_warp_source_freqs(freqs, delta_f1_hz)
    # Vectorized linear interpolation along frequency axis
    bin_pos = f_src * ((n_bins - 1) / (sr / 2.0))
    idx0 = np.floor(bin_pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n_bins - 1)
    frac = (bin_pos - idx0)[None, :]
    log_sp_warped = (1.0 - frac) * log_sp[:, idx0] + frac * log_sp[:, idx1]

    # 2. Formant bandwidth broadening via 300-400 Hz triangular moving average
    df = (sr / 2.0) / float(n_bins - 1)
    half_bins = max(2, int(round((bw_hz / 2.0) / df)))
    tri = 1.0 - np.abs(np.arange(-half_bins, half_bins + 1, dtype=np.float64)) / float(half_bins + 1)
    tri /= tri.sum()
    log_sp_smooth = ndimage.convolve1d(log_sp_warped, tri, axis=1, mode="nearest")

    # 3. Mild +3..6 dB/oct high-shelf spectral tilt + sub-250 Hz F0-region roll-off
    oct_from_1k = np.log2(np.clip(freqs, 180.0, 6800.0) / 1000.0)
    tilt_db = tilt_db_per_oct * oct_from_1k
    # Extra gentle rolloff below 260 Hz (removes lingering vocal-fold fundamental bump)
    sub_rolloff_db = np.where(freqs < 260.0, -8.0 * (1.0 - freqs / 260.0), 0.0)
    total_db = tilt_db + sub_rolloff_db
    # Remember sp is POWER spectrum -> 10^(dB/10) = exp(dB * ln(10)/10)
    log_sp_final = log_sp_smooth + total_db[None, :] * (math.log(10.0) / 10.0)
    sp_w = np.ascontiguousarray(np.exp(np.clip(log_sp_final, -36.0, 12.0)), dtype=np.float64)

    # 4. Synthesize pure aperiodic whispered waveform
    y = pw.synthesize(f0_w, sp_w, ap_w, sr, frame_period=frame_period)
    if len(y) > n_orig:
        y = y[:n_orig]
    elif len(y) < n_orig:
        y = np.pad(y, (0, n_orig - len(y)), mode="constant")

    # 5. Voicing-aware attenuation (10-18 dB drop on originally-voiced frames relative to unvoiced)
    y = apply_voiced_attenuation(y, voiced_mask, voiced_drop_db, frame_period_ms=frame_period, sr=sr)

    # 6. Add pink+white room noise (SNR 6-25 dB) + 20% occasional low-level click transient
    y = add_room_noise_and_clicks(y, rng, snr_db=snr_db, add_click=add_click, sr=sr)

    params = {
        "method": "pyworld",
        "f1_shift_hz": round(delta_f1_hz, 2),
        "bw_smooth_hz": round(bw_hz, 2),
        "tilt_db_per_oct": round(tilt_db_per_oct, 2),
        "voiced_drop_db": round(voiced_drop_db, 2),
        "snr_db": round(snr_db, 2),
        "has_click": add_click,
    }
    return y.astype(np.float64), params


# ---------------------------------------------------------------------------
# Synthesizer 2 (30%): Pure NumPy/SciPy Randomized-Pole LPC Whisper Synthesizer
# ---------------------------------------------------------------------------

def _levinson_durbin(r: np.ndarray, order: int) -> Tuple[np.ndarray, float]:
    """Levinson-Durbin recursion returning minimum-phase LPC polynomial a[0..order] and residual error."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    err = float(r[0])
    if err <= 1e-14:
        return a, 1e-14

    for m in range(1, order + 1):
        acc = float(r[m])
        if m > 1:
            acc += float(np.dot(a[1:m], r[m - 1 : 0 : -1]))
        k = -acc / (err + EPS)
        # Clamp reflection coefficient strictly inside (-0.995, 0.995) for unconditional stability
        k = float(np.clip(k, -0.995, 0.995))
        if m > 1:
            a_prev = a[1:m].copy()
            a[1:m] = a_prev + k * a_prev[::-1]
        a[m] = k
        err = max(err * (1.0 - k * k), 1e-14)
    return a, err


def _lpc_to_lsf(a: np.ndarray) -> np.ndarray:
    """Convert stable even-order LPC polynomial `a` (len p+1) to sorted LSFs in (0, pi)."""
    p = len(a) - 1
    a_ext = np.empty(p + 2, dtype=np.float64)
    a_ext[:-1] = a
    a_ext[-1] = 0.0
    a_rev = a_ext[::-1]
    P = a_ext + a_rev
    Q = a_ext - a_rev

    rP = np.roots(P)
    rQ = np.roots(Q)

    angP = np.angle(rP[rP.imag > 1e-7])
    angQ = np.angle(rQ[rQ.imag > 1e-7])

    half = p // 2
    if len(angP) != half or len(angQ) != half:
        # Rare numerical fallback: uniform neutral vocal-tract LSFs
        return np.linspace(0.15, np.pi - 0.15, p, dtype=np.float64)

    lsf = np.sort(np.concatenate([angP, angQ]))
    return np.clip(lsf, 0.02, np.pi - 0.02)


def _lsf_to_lpc(lsf: np.ndarray, bw_expand: float = 0.992) -> np.ndarray:
    """Reconstruct strictly stable LPC polynomial `a` (len p+1) from sorted interlacing LSFs."""
    p = len(lsf)
    # Enforce strict ascending order with minimum spacing -> guaranteed interlacing stability
    w = np.clip(np.sort(lsf.astype(np.float64)), 0.02, np.pi - 0.02)
    min_sep = 0.015
    for i in range(1, p):
        if w[i] < w[i - 1] + min_sep:
            w[i] = w[i - 1] + min_sep
    if w[-1] > np.pi - 0.02:
        # Linearly compress back into [0.02, pi - 0.02]
        w = 0.02 + (w - w[0]) * ((np.pi - 0.04) / max(w[-1] - w[0], 1e-6))

    wP = w[0::2]
    wQ = w[1::2]
    roots_P = np.concatenate([np.exp(1j * wP), np.exp(-1j * wP), np.array([-1.0 + 0.0j])])
    roots_Q = np.concatenate([np.exp(1j * wQ), np.exp(-1j * wQ), np.array([1.0 + 0.0j])])

    P = np.poly(roots_P).real
    Q = np.poly(roots_Q).real
    a = 0.5 * (P + Q)
    a = a[: p + 1]
    a[0] = 1.0
    if bw_expand < 1.0:
        a = a * (bw_expand ** np.arange(p + 1, dtype=np.float64))
    return a


def _warp_lpc_poles(a: np.ndarray, delta_f1_hz: float, gamma: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Shift conjugate poles below 1.2 kHz upward by `delta_f1_hz` (clamped cleanly below next pole)
    and contract all pole radii `r' = gamma * r` (gamma in [0.85, 0.94]).
    """
    roots = np.roots(a)
    # Separate upper-half-plane complex roots and real roots
    upper = roots[roots.imag > 1e-7]
    real_r = roots[np.abs(roots.imag) <= 1e-7].real

    # Sort upper conjugate poles by frequency ascending
    if len(upper) > 0:
        freqs = np.angle(upper) * (sr / (2.0 * np.pi))
        radii = np.abs(upper)
        order = np.argsort(freqs)
        freqs = freqs[order]
        radii = radii[order]

        new_freqs = freqs.copy()
        max_f = 0.48 * sr
        for i in range(len(freqs)):
            if freqs[i] < 1200.0:
                target_f = freqs[i] + delta_f1_hz
                if i + 1 < len(freqs):
                    # Clamp cleanly below next pole (which may itself shift if < 1200 Hz)
                    next_f = freqs[i + 1] + (delta_f1_hz if freqs[i + 1] < 1200.0 else 0.0)
                    target_f = min(target_f, max(freqs[i], next_f - 85.0))
                new_freqs[i] = min(target_f, max_f)

        new_radii = np.clip(radii * gamma, 0.05, 0.975)
        new_angles = new_freqs * (2.0 * np.pi / sr)
        new_upper = new_radii * np.exp(1j * new_angles)
        new_conj = np.conj(new_upper)
    else:
        new_upper = np.array([], dtype=np.complex128)
        new_conj = np.array([], dtype=np.complex128)

    # Contract real poles too
    new_real = np.clip(real_r * gamma, -0.95, 0.95).astype(np.complex128)

    all_roots = np.concatenate([new_upper, new_conj, new_real])
    # Ensure exact count matches len(a)-1
    if len(all_roots) != len(a) - 1:
        return a * (gamma ** np.arange(len(a), dtype=np.float64))

    a_mod = np.poly(all_roots).real
    a_mod[0] = 1.0
    return a_mod


def _estimate_frame_voicing_autocorr(frame: np.ndarray, sr: int = SAMPLE_RATE) -> bool:
    """Fast autocorrelation pitch-peak + ZCR voicing detector for LPC frames."""
    energy = float(np.mean(frame * frame))
    if energy < 1e-7:
        return False
    f0_min_lag = int(sr / 400.0)  # 40 samples (2.5 ms)
    f0_max_lag = min(len(frame) - 1, int(sr / 65.0))  # 246 samples (15.4 ms)
    if f0_max_lag <= f0_min_lag:
        return False
    f_zm = frame - np.mean(frame)
    r = np.correlate(f_zm, f_zm, mode="full")[len(f_zm) - 1 :]
    r0 = float(r[0]) + EPS
    peak = float(np.max(r[f0_min_lag : f0_max_lag + 1])) / r0
    zcr = float(np.mean(f_zm[:-1] * f_zm[1:] < 0.0))
    return (peak > 0.32) and (zcr < 0.35)


def synthesize_pseudo_whisper_lpc(
    x: np.ndarray,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
    order: int = 16,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Randomized-Pole LPC whispered speech synthesizer (pure NumPy/SciPy):
      - 25 ms Hann frames, 10 ms hop, pre-emphasis (1 - 0.97 z^-1), order p=16 Levinson-Durbin
      - Shift conjugate poles < 1.2 kHz upward by +100..+220 Hz (clamped below next pole)
      - Contract pole radii r' = gamma * r (gamma in [0.85, 0.94])
      - Smooth LSF interpolation across frames
      - Excite 1/A'(z) with RMS-matched white/pink noise
      - Apply voicing-aware gain drop (10-18 dB) + room noise (SNR 6-25 dB) + 20% click transient
    """
    n_orig = len(x)
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    in_rms = float(np.sqrt(np.mean(x64 * x64) + EPS))
    if in_rms < 1e-7:
        raise ValueError("Input audio is effectively silent")

    x_norm = x64 * (0.10 / in_rms)

    # Randomized acoustic parameters per clip
    delta_f1_hz = float(rng.uniform(100.0, 220.0))
    gamma = float(rng.uniform(0.85, 0.94))
    voiced_drop_db = float(rng.uniform(10.0, 18.0))
    snr_db = float(rng.uniform(6.0, 25.0))
    add_click = bool(rng.random() < 0.20)
    # Partial de-emphasis coeff in [0.55, 0.78] matches real human whisper spectral tilt (~+0.3 to +2.0 dB)
    deemph = float(rng.uniform(0.55, 0.78))

    # Pre-emphasis: 1 - 0.97 z^-1
    x_pre = signal.lfilter([1.0, -0.97], [1.0], x_norm)

    win_len = int(0.025 * sr)  # 400 samples (25 ms)
    hop = int(0.010 * sr)      # 160 samples (10 ms)
    hann = np.hanning(win_len).astype(np.float64)

    # Pad cleanly so all samples are covered
    n_frames = max(1, int(math.ceil(max(0, n_orig - win_len) / float(hop))) + 1)
    pad_len = (n_frames - 1) * hop + win_len - n_orig
    x_pad_raw = np.pad(x_norm, (0, max(0, pad_len)), mode="constant")
    x_pad_pre = np.pad(x_pre, (0, max(0, pad_len)), mode="constant")

    lsf_mat = np.zeros((n_frames, order), dtype=np.float64)
    target_rms = np.zeros(n_frames, dtype=np.float64)
    voiced_mask = np.zeros(n_frames, dtype=bool)
    fft_n = 1 << (2 * win_len - 1).bit_length()

    for fi in range(n_frames):
        s = fi * hop
        raw_fr = x_pad_raw[s : s + win_len]
        pre_fr = x_pad_pre[s : s + win_len] * hann

        target_rms[fi] = float(np.sqrt(np.mean(pre_fr * pre_fr) + EPS))
        voiced_mask[fi] = _estimate_frame_voicing_autocorr(raw_fr, sr=sr)

        if target_rms[fi] < 1e-6:
            # Near-silent frame: neutral well-damped LSFs
            lsf_mat[fi] = np.linspace(0.18, np.pi - 0.18, order)
            continue

        # Fast autocorrelation via FFT (r[0..order])
        X = np.fft.rfft(pre_fr, n=fft_n)
        acf = np.fft.irfft(X * np.conj(X), n=fft_n)[: order + 1]
        # Tiny diagonal loading prevents ill-conditioned silent/tonal frames
        acf[0] = acf[0] * 1.0002 + 1e-9

        a, _ = _levinson_durbin(acf, order)
        a_mod = _warp_lpc_poles(a, delta_f1_hz=delta_f1_hz, gamma=gamma, sr=sr)
        lsf_mat[fi] = _lpc_to_lsf(a_mod)

    # Smooth LSFs across adjacent frames for click-free formant trajectories
    if n_frames >= 3:
        lsf_smooth = ndimage.convolve1d(lsf_mat, np.array([0.2, 0.6, 0.2]), axis=0, mode="nearest")
    else:
        lsf_smooth = lsf_mat

    # Continuous noise excitation (white + mild pink blend) filtered by time-varying 1/A'(z)
    exc_pink_ratio = float(rng.uniform(0.15, 0.40))
    exc_full = generate_pink_white_noise(n_frames * hop + win_len, rng, pink_ratio=exc_pink_ratio)

    # Synthesize with continuous IIR filter state across 10 ms hop sub-frames (zero OLA phasing!)
    y_syn = np.zeros(n_frames * hop, dtype=np.float64)
    zi = np.zeros(order, dtype=np.float64)

    for fi in range(n_frames):
        a_sm = _lsf_to_lpc(lsf_smooth[fi], bw_expand=0.990)
        s = fi * hop
        exc_seg = exc_full[s : s + hop]
        seg, zi = signal.lfilter([1.0], a_sm, exc_seg, zi=zi)
        # Guard filter state against any numerical drift
        if not np.all(np.isfinite(seg)) or float(np.max(np.abs(seg))) > 1e4:
            zi = np.zeros(order, dtype=np.float64)
            seg = exc_seg * target_rms[fi]
        else:
            seg_rms = float(np.sqrt(np.mean(seg * seg) + EPS))
            gain = target_rms[fi] / (seg_rms + 1e-6)
            gain = min(gain, 50.0)
            seg = seg * gain
        y_syn[s : s + hop] = seg

    # Trim to exact original length
    y = y_syn[:n_orig]
    if len(y) < n_orig:
        y = np.pad(y, (0, n_orig - len(y)), mode="constant")

    # Partial de-emphasis (leaves mild whispered high-frequency tilt + flattens low-end)
    y = signal.lfilter([1.0], [1.0, -deemph], y)

    # Sub-240 Hz gentle attenuation to mimic missing glottal fundamental energy
    sos_lo = signal.butter(2, 220.0 / (0.5 * sr), btype="highpass", output="sos")
    y = 0.75 * signal.sosfilt(sos_lo, y) + 0.25 * y

    # Voicing-aware gain drop (10-18 dB relative to unvoiced frames)
    y = apply_voiced_attenuation(y, voiced_mask, voiced_drop_db, frame_period_ms=10.0, sr=sr)

    # Add pink+white room noise (SNR 6-25 dB) + 20% occasional click transient
    y = add_room_noise_and_clicks(y, rng, snr_db=snr_db, add_click=add_click, sr=sr)

    params = {
        "method": "lpc",
        "f1_shift_hz": round(delta_f1_hz, 2),
        "pole_gamma": round(gamma, 4),
        "deemph": round(deemph, 3),
        "voiced_drop_db": round(voiced_drop_db, 2),
        "snr_db": round(snr_db, 2),
        "has_click": add_click,
    }
    return y.astype(np.float64), params


# ---------------------------------------------------------------------------
# Strict Audio QA Metrics
# ---------------------------------------------------------------------------

def compute_audio_qa(orig: np.ndarray, pw_wav: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, Any]:
    """
    Compute strict QA diagnostics comparing original normal speech vs synthesized pseudo-whisper:
      - finite check, silence check, RMS dBFS, Peak dBFS
      - Spectral tilt ratio: 10*log10(E[1.5..6.0 kHz] / E[0.1..1.0 kHz]) for orig & pw + delta
      - Autocorrelation pitch periodicity score (mean top lag peak in 65-350 Hz across active frames)
      - Optional PyWORLD dio voiced-frame fraction (checks F0 energy near zero!)
    """
    is_finite = bool(np.all(np.isfinite(pw_wav)))
    if not is_finite or pw_wav.size == 0:
        return {"finite": False, "rms_dbfs": -120.0, "peak_dbfs": -120.0, "silent": True}

    rms = float(np.sqrt(np.mean(pw_wav.astype(np.float64) ** 2) + EPS))
    peak = float(np.max(np.abs(pw_wav)))
    rms_dbfs = lin_to_db(rms)
    peak_dbfs = lin_to_db(peak)

    def _hf_tilt_db(sig: np.ndarray) -> float:
        f, pxx = signal.welch(sig.astype(np.float64), fs=sr, nperseg=min(1024, max(64, len(sig))))
        lo = float(np.sum(pxx[(f >= 100.0) & (f <= 1000.0)])) + 1e-18
        hi = float(np.sum(pxx[(f >= 1500.0) & (f <= 6000.0)])) + 1e-18
        return float(10.0 * math.log10(hi / lo))

    def _acf_periodicity(sig: np.ndarray) -> float:
        fl = int(0.030 * sr)  # 480
        hop = int(0.020 * sr)  # 320
        if len(sig) < fl:
            return 0.0
        n_fr = min(150, (len(sig) - fl) // hop + 1)
        lag_lo = int(sr / 350.0)  # 45
        lag_hi = min(fl - 1, int(sr / 65.0))  # 246
        peaks: List[float] = []
        # Subsample evenly if long
        indices = np.linspace(0, max(0, (len(sig) - fl) // hop), n_fr, dtype=int)
        for fi in indices:
            fr = sig[fi * hop : fi * hop + fl].astype(np.float64)
            e = float(np.mean(fr * fr))
            if e < 1e-6:
                continue
            fr = fr - np.mean(fr)
            r = np.correlate(fr, fr, mode="full")[fl - 1 :]
            r0 = float(r[0]) + EPS
            peaks.append(float(np.max(r[lag_lo : lag_hi + 1])) / r0)
        return float(np.mean(peaks)) if peaks else 0.0

    def _f0_voicing_ratio(sig: np.ndarray) -> Optional[float]:
        if not HAS_PYWORLD:
            return None
        s64 = np.ascontiguousarray(sig, dtype=np.float64)
        s_rms = float(np.sqrt(np.mean(s64 * s64) + EPS))
        if s_rms < 1e-7:
            return 0.0
        f0_est, _ = pw.dio(s64 * (0.10 / s_rms), sr, frame_period=10.0)
        return float(np.mean(f0_est > 0.0)) if len(f0_est) > 0 else 0.0

    tilt_orig = _hf_tilt_db(orig)
    tilt_pw = _hf_tilt_db(pw_wav)
    acf_orig = _acf_periodicity(orig)
    acf_pw = _acf_periodicity(pw_wav)
    v_orig = _f0_voicing_ratio(orig)
    v_pw = _f0_voicing_ratio(pw_wav)

    return {
        "finite": True,
        "silent": bool(rms < 1e-5),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "hf_tilt_orig_db": round(tilt_orig, 2),
        "hf_tilt_pw_db": round(tilt_pw, 2),
        "hf_tilt_delta_db": round(tilt_pw - tilt_orig, 2),
        "acf_periodicity_orig": round(acf_orig, 4),
        "acf_periodicity_pw": round(acf_pw, 4),
        "f0_voicing_orig": round(v_orig, 4) if v_orig is not None else None,
        "f0_voicing_pw": round(v_pw, 4) if v_pw is not None else None,
    }


# ---------------------------------------------------------------------------
# Worker Entry Points (Process-Pool Safe, Memory-Lean)
# ---------------------------------------------------------------------------

def _process_train_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Synthesize a single training pseudo-whisper clip and save Tier 1 DSP WAV."""
    row = job["row"]
    out_wav = Path(job["out_wav"])
    method = job["method"]
    use_airpods = bool(job.get("airpods_profile", False))
    seed = int(job["seed"])
    overwrite = bool(job.get("overwrite", False))

    rng = np.random.default_rng(seed)
    orig_path = str(row["audio_path"])
    orig_wav = load_wav_16k_mono(orig_path)

    if out_wav.exists() and not overwrite:
        # Re-read existing WAV for QA consistency
        pw_dsp = load_wav_16k_mono(str(out_wav))
        qa = compute_audio_qa(orig_wav, pw_dsp, sr=SAMPLE_RATE)
        params = {"method": method, "airpods_profile": use_airpods, "reused": True}
    else:
        actual_method = method
        try:
            if method == "pyworld" and HAS_PYWORLD:
                pw_raw, params = synthesize_pseudo_whisper_pyworld(orig_wav, rng, sr=SAMPLE_RATE)
            else:
                actual_method = "lpc"
                pw_raw, params = synthesize_pseudo_whisper_lpc(orig_wav, rng, sr=SAMPLE_RATE)
        except Exception as e:
            # Graceful fallback to LPC if PyWORLD fails on a weird/ultra-short clip
            actual_method = "lpc"
            pw_raw, params = synthesize_pseudo_whisper_lpc(orig_wav, rng, sr=SAMPLE_RATE)
            params["fallback_from"] = f"{method}:{type(e).__name__}"

        # Optional AirPods Pro 3 Bluetooth HFP channel profile (~35% of clips) BEFORE Tier 1 DSP
        airpods_meta: Dict[str, Any] = {"applied": False}
        if use_airpods:
            pw_raw, airpods_meta = apply_airpods_pro3_channel(pw_raw, rng, sr=SAMPLE_RATE)

        # Scale raw whisper to realistic quiet close-mic whisper range (-45 to -32 dBFS) before Tier 1 DSP
        # so the Tier 1 DSP chain exercises its exact real-world AGC + limiter dynamics!
        raw_target_dbfs = float(rng.uniform(-45.0, -32.0))
        raw_active_rms, _, _ = _active_speech_rms(pw_raw, sr=SAMPLE_RATE)
        if raw_active_rms > 1e-8:
            pw_raw_mic = pw_raw * (db_to_lin(raw_target_dbfs) / raw_active_rms)
        else:
            pw_raw_mic = pw_raw

        pw_dsp = apply_tier1_frontend_dsp(pw_raw_mic, sr=SAMPLE_RATE)
        params["method"] = actual_method
        params["pre_dsp_dbfs"] = round(raw_target_dbfs, 2)
        params["airpods_profile"] = bool(airpods_meta.get("applied", False))
        if airpods_meta.get("applied"):
            params["airpods_params"] = airpods_meta
        write_wav_pcm16(out_wav, pw_dsp, sr=SAMPLE_RATE)
        qa = compute_audio_qa(orig_wav, pw_dsp, sr=SAMPLE_RATE)

    out_row = dict(row)
    out_row["orig_audio_path"] = orig_path
    out_row["audio_path"] = str(out_wav.resolve())
    out_row["duration_s"] = round(len(orig_wav) / float(SAMPLE_RATE), 4)
    out_row["sample_id"] = f"{row.get('sample_id', row.get('clip_id', 'pw'))}__pw"
    out_row["is_pseudo_whisper"] = True
    out_row["pw_method"] = params["method"]
    out_row["airpods_profile"] = bool(params.get("airpods_profile", use_airpods))
    out_row["pw_params"] = params
    out_row["pw_qa"] = qa
    return out_row


def _process_eval_job(job: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Synthesize a single held-out eval clip producing BOTH:
      - raw -45 dBFS un-preconditioned WAV (measures raw model difficulty without front-end DSP)
      - Tier 1 DSP preconditioned WAV (exact `apply_tier1_frontend_dsp(raw_wav)`)
    """
    row = job["row"]
    out_raw_wav = Path(job["out_raw_wav"])
    out_dsp_wav = Path(job["out_dsp_wav"])
    method = job["method"]
    use_airpods = bool(job.get("airpods_profile", False))
    seed = int(job["seed"])
    eval_source = job["eval_source"]

    rng = np.random.default_rng(seed)
    orig_path = str(row["audio_path"])
    orig_wav = load_wav_16k_mono(orig_path)

    actual_method = method
    try:
        if method == "pyworld" and HAS_PYWORLD:
            pw_syn, params = synthesize_pseudo_whisper_pyworld(orig_wav, rng, sr=SAMPLE_RATE)
        else:
            actual_method = "lpc"
            pw_syn, params = synthesize_pseudo_whisper_lpc(orig_wav, rng, sr=SAMPLE_RATE)
    except Exception as e:
        actual_method = "lpc"
        pw_syn, params = synthesize_pseudo_whisper_lpc(orig_wav, rng, sr=SAMPLE_RATE)
        params["fallback_from"] = f"{method}:{type(e).__name__}"

    # Optional AirPods Pro 3 Bluetooth HFP profile BEFORE Tier 1 DSP
    airpods_meta: Dict[str, Any] = {"applied": False}
    if use_airpods:
        pw_syn, airpods_meta = apply_airpods_pro3_channel(pw_syn, rng, sr=SAMPLE_RATE)

    # Raw un-preconditioned whisper at -45 dBFS (±1.5 dB jitter)
    raw_target_dbfs = float(rng.uniform(-46.5, -43.5))
    raw_active_rms, _, _ = _active_speech_rms(pw_syn, sr=SAMPLE_RATE)
    if raw_active_rms > 1e-8:
        pw_raw_45 = (pw_syn * (db_to_lin(raw_target_dbfs) / raw_active_rms)).astype(np.float32)
    else:
        pw_raw_45 = pw_syn.astype(np.float32)

    # Tier 1 DSP preconditioned directly from the EXACT raw -45 dBFS waveform!
    pw_dsp = apply_tier1_frontend_dsp(pw_raw_45, sr=SAMPLE_RATE)

    write_wav_pcm16(out_raw_wav, pw_raw_45, sr=SAMPLE_RATE)
    write_wav_pcm16(out_dsp_wav, pw_dsp, sr=SAMPLE_RATE)

    qa_dsp = compute_audio_qa(orig_wav, pw_dsp, sr=SAMPLE_RATE)
    qa_raw = {
        "rms_dbfs": round(lin_to_db(float(np.sqrt(np.mean(pw_raw_45.astype(np.float64) ** 2) + EPS))), 2),
        "peak_dbfs": round(lin_to_db(float(np.max(np.abs(pw_raw_45)))), 2),
    }

    params["method"] = actual_method
    params["raw_target_dbfs"] = round(raw_target_dbfs, 2)
    params["airpods_profile"] = bool(airpods_meta.get("applied", False))
    if airpods_meta.get("applied"):
        params["airpods_params"] = airpods_meta

    # Normalize expected_lang / whisper_lang / is_danglish cleanly for downstream eval loops
    lang = str(row.get("expected_lang") or row.get("dominant_lang") or row.get("language") or "da").lower().strip()
    if lang not in ("da", "en"):
        lang = "da"
    is_dg = bool(
        row.get("is_danglish")
        or eval_source in ("hard_danglish", "real_podcast_danglish")
        or "danglish" in str(row.get("bucket") or "").lower()
    )

    base_out = dict(row)
    base_out["orig_audio_path"] = orig_path
    base_out["raw_audio_path"] = str(out_raw_wav.resolve())
    base_out["dsp_audio_path"] = str(out_dsp_wav.resolve())
    base_out["duration_s"] = round(len(orig_wav) / float(SAMPLE_RATE), 4)
    base_out["eval_source"] = eval_source
    base_out["whisper_lang"] = lang
    base_out["expected_lang"] = lang
    base_out["is_danglish"] = is_dg
    base_out["is_pseudo_whisper"] = True
    base_out["pw_method"] = actual_method
    base_out["airpods_profile"] = bool(airpods_meta.get("applied", False))
    base_out["pw_params"] = params
    base_out["pw_qa_dsp"] = qa_dsp
    base_out["pw_qa_raw"] = qa_raw

    dsp_row = dict(base_out)
    dsp_row["audio_path"] = str(out_dsp_wav.resolve())
    dsp_row["dsp_variant"] = "tier1_dsp"

    raw_row = dict(base_out)
    raw_row["audio_path"] = str(out_raw_wav.resolve())
    raw_row["dsp_variant"] = "raw_minus45_dbfs"
    return dsp_row, raw_row


# ---------------------------------------------------------------------------
# Stratified Training Selection (15% ~ 9.1h, Real-Speech Prioritized)
# ---------------------------------------------------------------------------

def select_stratified_train_subset(
    train_rows: List[Dict[str, Any]],
    *,
    target_hours: float = 9.10,
    seed: int = 42,
    limit: int = 0,
) -> List[Dict[str, Any]]:
    """
    Select a stratified ~15% subset (~9.1 hours, ~3,600-3,700 clips) from `train_final.jsonl`:
      - Excludes `silence_grounding` / `is_silence` rows.
      - Deduplicates by unique `audio_path` so each synthesized WAV is unique, while preserving
        bidirectional `<|da|>` / `<|en|>` conditioning ratios on Danglish clips!
      - Balanced across Pure Danish (~2.70h), Pure English (~2.30h), Danglish da_with_en (~2.50h),
        and Danglish en_to_da (~1.60h).
      - Heavily prioritizes real human speech (>90% real speech hours, <10% synthetic TTS).
    """
    rng = random.Random(seed)

    # Group non-silence rows by unique audio_path
    by_path: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        if r.get("is_silence") or str(r.get("bucket") or "") == "silence_grounding":
            continue
        ap = str(r.get("audio_path") or "")
        if not ap or not os.path.exists(ap):
            continue
        dur = float(r.get("duration_s") or 0.0)
        if dur < 0.5 or dur > 29.5:
            continue
        by_path[ap].append(r)

    # Represent each unique clip with one representative row (preserving dual-conditioning diversity)
    strata: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ap, group in sorted(by_path.items()):
        # If dual-conditioned (both da and en rows exist), pick en with 30% prob (da_to_en) or 50% prob (en_to_da)
        is_en2da = any(bool(x.get("is_en_to_da")) for x in group)
        if len(group) > 1:
            en_rows = [x for x in group if x.get("whisper_lang") == "en"]
            da_rows = [x for x in group if x.get("whisper_lang") == "da"]
            p_en = 0.50 if is_en2da else 0.30
            if en_rows and da_rows:
                chosen = rng.choice(en_rows) if rng.random() < p_en else rng.choice(da_rows)
            else:
                chosen = group[0]
        else:
            chosen = group[0]

        b = str(chosen.get("bucket") or "unknown")
        sub = str(chosen.get("sub_source") or b)
        if b in ("pure_da", "podcast_da"):
            strata[f"da::{sub}"].append(chosen)
        elif b == "pure_en":
            strata[f"en::{sub}"].append(chosen)
        elif b == "podcast_danglish":
            strata["dg_en2da::podcast" if is_en2da else "dg_da2en::podcast"].append(chosen)
        elif b == "stitched_real_danglish":
            strata["dg_en2da::stitched" if is_en2da else "dg_da2en::stitched"].append(chosen)
        elif b == "synth_danglish":
            strata["dg_en2da::synth" if is_en2da else "dg_da2en::synth"].append(chosen)

    # Target hours per high-level stratum (scaled proportionally if target_hours != 9.10)
    scale = target_hours / 9.10
    group_targets = {
        "da": 2.70 * scale,              # 100% real Danish (pure_da + podcast_da)
        "en": 2.30 * scale,              # 100% real English (pure_en)
        "dg_da2en::podcast": 1.75 * scale,   # real podcast Danglish (da_with_en)
        "dg_da2en::stitched": 0.45 * scale,  # real stitched Danglish (da_with_en)
        "dg_da2en::synth": 0.30 * scale,     # small synth supplement (da_with_en)
        "dg_en2da::podcast": 0.45 * scale,   # ALL real podcast en_to_da (~0.42h)
        "dg_en2da::stitched": 0.78 * scale,  # real stitched en_to_da
        "dg_en2da::synth": 0.37 * scale,     # small synth supplement (en_to_da)
    }

    def sample_by_hours(pool: List[Dict[str, Any]], hrs_goal: float) -> List[Dict[str, Any]]:
        pool_copy = list(pool)
        rng.shuffle(pool_copy)
        out: List[Dict[str, Any]] = []
        acc_s = 0.0
        goal_s = hrs_goal * 3600.0
        for item in pool_copy:
            if acc_s >= goal_s:
                break
            out.append(item)
            acc_s += float(item["duration_s"])
        return out

    selected: List[Dict[str, Any]] = []

    # 1. Pure DA (proportional across real DA sub-sources)
    da_keys = sorted(k for k in strata if k.startswith("da::"))
    da_avail_hrs = {k: sum(r["duration_s"] for r in strata[k]) / 3600.0 for k in da_keys}
    da_tot = sum(da_avail_hrs.values()) or 1.0
    for k in da_keys:
        selected.extend(sample_by_hours(strata[k], group_targets["da"] * (da_avail_hrs[k] / da_tot)))

    # 2. Pure EN (proportional across real EN sub-sources)
    en_keys = sorted(k for k in strata if k.startswith("en::"))
    en_avail_hrs = {k: sum(r["duration_s"] for r in strata[k]) / 3600.0 for k in en_keys}
    en_tot = sum(en_avail_hrs.values()) or 1.0
    for k in en_keys:
        selected.extend(sample_by_hours(strata[k], group_targets["en"] * (en_avail_hrs[k] / en_tot)))

    # 3. Bidirectional Danglish strata (real prioritized!)
    for k in [
        "dg_da2en::podcast",
        "dg_da2en::stitched",
        "dg_da2en::synth",
        "dg_en2da::podcast",
        "dg_en2da::stitched",
        "dg_en2da::synth",
    ]:
        if k in strata:
            selected.extend(sample_by_hours(strata[k], group_targets[k]))

    rng.shuffle(selected)
    if limit > 0 and len(selected) > limit:
        selected = selected[:limit]
    return selected


# ---------------------------------------------------------------------------
# Mode 1: Train Pseudo-Whisper Generation
# ---------------------------------------------------------------------------

def run_train_mode(args: argparse.Namespace) -> None:
    t0 = time.time()
    train_manifest = Path(args.train_manifest).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    wav_dir = out_dir / "wavs"
    out_manifest = out_dir / "train_pseudo_whisper.jsonl"
    qa_report_path = out_dir / "qa_report.json"

    print(f"[Train-PW] Loading {train_manifest}...", flush=True)
    train_rows = load_jsonl(train_manifest)
    selected = select_stratified_train_subset(
        train_rows, target_hours=args.target_hours, seed=args.seed, limit=args.limit
    )

    total_sel_hrs = sum(float(r["duration_s"]) for r in selected) / 3600.0
    print(
        f"[Train-PW] Selected {len(selected)} unique clips ({total_sel_hrs:.2f}h) | "
        f"PyWORLD={HAS_PYWORLD} (ratio={args.pyworld_ratio:.2f}) | workers={args.workers}",
        flush=True,
    )

    # Assign 70% PyWORLD / 30% LPC and 35% AirPods Pro 3 channel deterministically
    n_pw = int(round(len(selected) * args.pyworld_ratio)) if HAS_PYWORLD else 0
    methods = ["pyworld"] * n_pw + ["lpc"] * (len(selected) - n_pw)
    rng_m = random.Random(args.seed + 101)
    rng_m.shuffle(methods)

    n_ap = int(round(len(selected) * args.airpods_ratio))
    ap_flags = [True] * n_ap + [False] * (len(selected) - n_ap)
    rng_ap = random.Random(args.seed + 202)
    rng_ap.shuffle(ap_flags)

    jobs: List[Dict[str, Any]] = []
    for idx, (row, method, use_ap) in enumerate(zip(selected, methods, ap_flags)):
        cid = str(row.get("clip_id") or f"clip_{idx:06d}")
        safe_cid = "".join(c if c.isalnum() or c in "-_" else "_" for c in cid)[:85]
        h8 = hashlib.sha1(str(row["audio_path"]).encode("utf-8")).hexdigest()[:8]
        shard = f"{idx // 500:02d}"
        ap_tag = "_airpods" if use_ap else ""
        out_wav = wav_dir / shard / f"{safe_cid}_{h8}_{method}{ap_tag}.wav"
        jobs.append({
            "row": row,
            "out_wav": str(out_wav),
            "method": method,
            "airpods_profile": use_ap,
            "seed": stable_seed_int(f"train:{row['audio_path']}", args.seed),
            "overwrite": args.overwrite,
        })

    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process_train_job, j): j for j in jobs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                res = fut.result()
                results.append(res)
            except Exception as e:
                j = futs[fut]
                failures.append({"audio_path": str(j["row"].get("audio_path")), "error": repr(e)})
            if done % 200 == 0 or done == len(jobs):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-3)
                eta = (len(jobs) - done) / max(rate, 1e-3)
                print(
                    f"[Train-PW] {done}/{len(jobs)} ({100.0 * done / len(jobs):.1f}%) | "
                    f"rate={rate:.1f} clips/s | eta={eta:.0f}s | failures={len(failures)}",
                    flush=True,
                )

    # Sort deterministically by sample_id
    results.sort(key=lambda r: str(r.get("sample_id", "")))
    write_jsonl(out_manifest, results)

    report = summarize_qa_report(results, failures, elapsed_s=time.time() - t0, kind="train")
    qa_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n[Train-PW] Saved manifest -> {out_manifest} ({len(results)} rows, {report['total_hours']}h)", flush=True)
    print(f"[Train-PW] QA Summary:\n{json.dumps(report, indent=2)}", flush=True)

    # Hard QA assertions
    assert report["nan_or_inf_clips"] == 0, f"Found NaN/Inf clips: {report['nan_or_inf_clips']}"
    assert report["silent_clips"] == 0, f"Found silent clips: {report['silent_clips']}"
    assert report["failures_count"] == 0, f"Found failed clips: {report['failures_count']}"


# ---------------------------------------------------------------------------
# Mode 2: Held-Out Zero-Leakage Pseudo-Whisper Eval Generation
# ---------------------------------------------------------------------------

def run_eval_mode(args: argparse.Namespace) -> None:
    t0 = time.time()
    eval_dir = Path(args.eval_dir).expanduser().resolve()
    train_manifest = Path(args.train_manifest).expanduser().resolve()
    val_manifest = Path(args.val_manifest).expanduser().resolve()

    # Load train + val sets for strict zero-leakage assertions
    leak_paths: Set[str] = set()
    leak_clips: Set[str] = set()
    leak_texts: Set[str] = set()
    for mp in [train_manifest, val_manifest]:
        if mp.exists():
            for r in load_jsonl(mp):
                if r.get("audio_path"):
                    leak_paths.add(str(Path(r["audio_path"]).resolve()))
                if r.get("clip_id"):
                    leak_clips.add(str(r["clip_id"]))
                t = normalize_text_for_overlap(r.get("text") or "")
                if t:
                    leak_texts.add(t)

    sources = [
        ("hard_danglish", eval_dir / "eval_hard_danglish.jsonl"),
        ("fleurs_da", eval_dir / "eval_fleurs_da.jsonl"),
        ("fleurs_en", eval_dir / "eval_fleurs_en.jsonl"),
        ("real_podcast_danglish", eval_dir / "eval_real_podcast_danglish.jsonl"),
    ]

    rng = random.Random(args.seed + 777)
    per_source = args.eval_per_source
    selected_pairs: List[Tuple[str, Dict[str, Any]]] = []

    for src_name, src_path in sources:
        rows = load_jsonl(src_path)
        clean_rows: List[Dict[str, Any]] = []
        for r in rows:
            ap = str(Path(r["audio_path"]).resolve())
            cid = str(r.get("clip_id") or "")
            nt = normalize_text_for_overlap(r.get("text") or "")
            dur = float(r.get("duration_s") or 0.0)
            if not os.path.exists(ap) or dur < 0.5 or dur > 29.5:
                continue
            # Strict zero-leakage gate
            if ap in leak_paths or cid in leak_clips or (nt and nt in leak_texts):
                continue
            clean_rows.append(r)

        rng.shuffle(clean_rows)
        chosen = clean_rows[:per_source]
        print(f"[Eval-PW] {src_name:24s}: sampled {len(chosen)} / {len(clean_rows)} clean zero-leakage clips", flush=True)
        for r in chosen:
            selected_pairs.append((src_name, r))

    if args.limit > 0 and len(selected_pairs) > args.limit:
        selected_pairs = selected_pairs[: args.limit]

    # Exact 70% PyWORLD / 30% LPC and 35% AirPods Pro 3 profile stratified evenly per eval source!
    n_pw = int(round(len(selected_pairs) * args.pyworld_ratio)) if HAS_PYWORLD else 0
    methods = ["pyworld"] * n_pw + ["lpc"] * (len(selected_pairs) - n_pw)
    rng.shuffle(methods)

    # Stratify AirPods Pro 3 profile evenly within each eval source
    ap_flags_by_idx: Dict[int, bool] = {}
    by_src_idx: Dict[str, List[int]] = defaultdict(list)
    for idx, (src_name, _) in enumerate(selected_pairs):
        by_src_idx[src_name].append(idx)
    for src_name, idxs in by_src_idx.items():
        n_ap_src = int(round(len(idxs) * args.airpods_ratio))
        flags_src = [True] * n_ap_src + [False] * (len(idxs) - n_ap_src)
        rng.shuffle(flags_src)
        for i_pos, fl in zip(idxs, flags_src):
            ap_flags_by_idx[i_pos] = fl

    raw_wav_dir = eval_dir / "pseudo_whisper_raw"
    dsp_wav_dir = eval_dir / "pseudo_whisper_dsp"

    jobs: List[Dict[str, Any]] = []
    for idx, ((src_name, row), method) in enumerate(zip(selected_pairs, methods)):
        cid = str(row.get("clip_id") or f"ev_{idx:04d}")
        safe_cid = "".join(c if c.isalnum() or c in "-_" else "_" for c in cid)[:85]
        use_ap = ap_flags_by_idx[idx]
        ap_tag = "__airpods" if use_ap else ""
        fname = f"{src_name}__{safe_cid}__{method}{ap_tag}.wav"
        jobs.append({
            "row": row,
            "eval_source": src_name,
            "out_raw_wav": str(raw_wav_dir / fname),
            "out_dsp_wav": str(dsp_wav_dir / fname),
            "method": method,
            "airpods_profile": use_ap,
            "seed": stable_seed_int(f"eval:{src_name}:{row['audio_path']}", args.seed),
        })

    dsp_rows: List[Dict[str, Any]] = []
    raw_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process_eval_job, j): j for j in jobs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                dr, rr = fut.result()
                dsp_rows.append(dr)
                raw_rows.append(rr)
            except Exception as e:
                j = futs[fut]
                failures.append({"audio_path": str(j["row"].get("audio_path")), "error": repr(e)})
            if done % 50 == 0 or done == len(jobs):
                print(f"[Eval-PW] {done}/{len(jobs)} done | failures={len(failures)}", flush=True)

    dsp_rows.sort(key=lambda r: (r["eval_source"], str(r.get("clip_id", ""))))
    raw_rows.sort(key=lambda r: (r["eval_source"], str(r.get("clip_id", ""))))

    out_dsp_jsonl = eval_dir / "eval_pseudo_whisper.jsonl"
    out_raw_jsonl = eval_dir / "eval_pseudo_whisper_raw.jsonl"
    write_jsonl(out_dsp_jsonl, dsp_rows)
    write_jsonl(out_raw_jsonl, raw_rows)

    # Normalize qa key name for shared summarizer
    for r in dsp_rows:
        r["pw_qa"] = r["pw_qa_dsp"]
    report = summarize_qa_report(dsp_rows, failures, elapsed_s=time.time() - t0, kind="eval_pseudo_whisper")
    report["raw_rms_dbfs_mean"] = round(float(np.mean([r["pw_qa_raw"]["rms_dbfs"] for r in raw_rows])), 2) if raw_rows else None
    report["raw_rms_dbfs_min"] = round(float(np.min([r["pw_qa_raw"]["rms_dbfs"] for r in raw_rows])), 2) if raw_rows else None
    report["raw_rms_dbfs_max"] = round(float(np.max([r["pw_qa_raw"]["rms_dbfs"] for r in raw_rows])), 2) if raw_rows else None
    report["eval_source_counts"] = dict(Counter(r["eval_source"] for r in dsp_rows))
    report["zero_leakage_verified"] = True

    qa_path = eval_dir / "eval_pseudo_whisper.qa_report.json"
    qa_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n[Eval-PW] Saved DSP manifest -> {out_dsp_jsonl} ({len(dsp_rows)} rows)", flush=True)
    print(f"[Eval-PW] Saved RAW manifest -> {out_raw_jsonl} ({len(raw_rows)} rows)", flush=True)
    print(f"[Eval-PW] QA Summary:\n{json.dumps(report, indent=2)}", flush=True)
    assert report["nan_or_inf_clips"] == 0
    assert report["silent_clips"] == 0
    assert report["failures_count"] == 0


# ---------------------------------------------------------------------------
# Mode 3: Real Human Whispered English Eval Benchmark (Expresso + EARS Whisper)
# ---------------------------------------------------------------------------

def run_real_eval_mode(args: argparse.Namespace) -> None:
    """
    Download real human whispered English clips from Hugging Face (`Malfaro43/whisperedAudio-benchmark`,
    Task 2: Meta Expresso `whisper` + Meta EARS `whisper`, 24 distinct human speakers), resample to
    16 kHz mono PCM16, and export BOTH raw (`eval_real_whisper_en_raw.jsonl`) and Tier 1 DSP
    preconditioned (`eval_real_whisper_en.jsonl`) variants!
    """
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    eval_dir = Path(args.eval_dir).expanduser().resolve()
    raw_dir = eval_dir / "real_whisper_en_raw"
    dsp_dir = eval_dir / "real_whisper_en_dsp"
    token = os.environ.get("HF_TOKEN") or args.hf_token or None

    repo_id = "Malfaro43/whisperedAudio-benchmark"
    print(f"[Real-Whisper-EN] Downloading benchmark.csv from {repo_id}...", flush=True)
    csv_path = hf_hub_download(repo_id, "benchmark.csv", repo_type="dataset", token=token)

    all_rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    t2_rows = [r for r in all_rows if str(r.get("task", "")).strip() == "2"]
    print(f"[Real-Whisper-EN] Found {len(t2_rows)} Task-2 real human whispered English clips", flush=True)

    dsp_records: List[Dict[str, Any]] = []
    raw_records: List[Dict[str, Any]] = []
    skipped: Counter = Counter()

    for idx, r in enumerate(t2_rows):
        rel_audio = r["audio"].strip()
        src = r["source"].strip()
        text = r["text"].replace("*", "").strip()
        if not text:
            skipped["empty_text"] += 1
            continue

        local_src = hf_hub_download(repo_id, rel_audio, repo_type="dataset", token=token)
        wav = load_wav_16k_mono(local_src)
        dur = len(wav) / float(SAMPLE_RATE)
        if dur < 0.5 or dur > 29.8:
            skipped["duration_out_of_range"] += 1
            continue

        # Parse speaker_id cleanly
        if "expresso" in src.lower():
            spk = Path(rel_audio).stem.split("_")[0]
            corpus = "expresso_whisper"
        elif "ears_dataset" in src.lower():
            parts = src.split(":")
            spk = f"ears_{parts[1]}" if len(parts) > 1 else "ears_unknown"
            corpus = "ears_whisper"
        else:
            spk = "unknown"
            corpus = "real_whisper"

        clip_id = f"{corpus}_{idx:04d}_{Path(rel_audio).stem}"[:95]
        raw_wav_path = raw_dir / f"{clip_id}.wav"
        dsp_wav_path = dsp_dir / f"{clip_id}.wav"

        dsp_wav = apply_tier1_frontend_dsp(wav, sr=SAMPLE_RATE)
        write_wav_pcm16(raw_wav_path, wav, sr=SAMPLE_RATE)
        write_wav_pcm16(dsp_wav_path, dsp_wav, sr=SAMPLE_RATE)

        raw_rms_db = round(lin_to_db(float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + EPS))), 2)
        dsp_rms_db = round(lin_to_db(float(np.sqrt(np.mean(dsp_wav.astype(np.float64) ** 2) + EPS))), 2)

        # Measure voicing ratio on raw human whisper to confirm genuine whispered acoustics
        f0_voicing = None
        if HAS_PYWORLD:
            w64 = np.ascontiguousarray(wav, dtype=np.float64)
            w_rms = float(np.sqrt(np.mean(w64 * w64) + EPS))
            if w_rms > 1e-7:
                f0_est, _ = pw.dio(w64 * (0.10 / w_rms), SAMPLE_RATE, frame_period=10.0)
                f0_voicing = round(float(np.mean(f0_est > 0.0)), 4)

        base_rec = {
            "clip_id": clip_id,
            "split": "eval",
            "source": corpus,
            "hf_repo": repo_id,
            "hf_source": src,
            "language": "en",
            "whisper_lang": "en",
            "expected_lang": "en",
            "dominant_lang": "en",
            "bucket": "real_whisper_en",
            "is_danglish": False,
            "is_real_whisper": True,
            "speaker_id": spk,
            "text": text,
            "duration_s": round(dur, 4),
            "raw_audio_path": str(raw_wav_path.resolve()),
            "dsp_audio_path": str(dsp_wav_path.resolve()),
            "raw_rms_dbfs": raw_rms_db,
            "dsp_rms_dbfs": dsp_rms_db,
            "f0_voicing_ratio": f0_voicing,
        }

        dr = dict(base_rec)
        dr["audio_path"] = str(dsp_wav_path.resolve())
        dr["dsp_variant"] = "tier1_dsp"
        dsp_records.append(dr)

        rr = dict(base_rec)
        rr["audio_path"] = str(raw_wav_path.resolve())
        rr["dsp_variant"] = "raw"
        raw_records.append(rr)

        if (idx + 1) % 40 == 0 or (idx + 1) == len(t2_rows):
            print(f"[Real-Whisper-EN] Processed {idx + 1}/{len(t2_rows)} clips", flush=True)

    out_dsp = eval_dir / "eval_real_whisper_en.jsonl"
    out_raw = eval_dir / "eval_real_whisper_en_raw.jsonl"
    write_jsonl(out_dsp, dsp_records)
    write_jsonl(out_raw, raw_records)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo": repo_id,
        "total_clips": len(dsp_records),
        "skipped": dict(skipped),
        "total_hours": round(sum(r["duration_s"] for r in dsp_records) / 3600.0, 4),
        "corpora": dict(Counter(r["source"] for r in dsp_records)),
        "unique_speakers": len(set(r["speaker_id"] for r in dsp_records)),
        "raw_rms_dbfs_mean": round(float(np.mean([r["raw_rms_dbfs"] for r in dsp_records])), 2) if dsp_records else None,
        "dsp_rms_dbfs_mean": round(float(np.mean([r["dsp_rms_dbfs"] for r in dsp_records])), 2) if dsp_records else None,
        "dsp_rms_dbfs_min": round(float(np.min([r["dsp_rms_dbfs"] for r in dsp_records])), 2) if dsp_records else None,
        "dsp_rms_dbfs_max": round(float(np.max([r["dsp_rms_dbfs"] for r in dsp_records])), 2) if dsp_records else None,
        "f0_voicing_mean": round(float(np.mean([r["f0_voicing_ratio"] for r in dsp_records if r["f0_voicing_ratio"] is not None])), 4) if dsp_records else None,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (eval_dir / "eval_real_whisper_en.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Real-Whisper-EN] Saved -> {out_dsp} & {out_raw}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# QA Aggregation
# ---------------------------------------------------------------------------

def summarize_qa_report(
    rows: List[Dict[str, Any]],
    failures: List[Dict[str, str]],
    elapsed_s: float,
    kind: str,
) -> Dict[str, Any]:
    qas = [r["pw_qa"] for r in rows if "pw_qa" in r]
    rms_vals = [q["rms_dbfs"] for q in qas if q.get("finite")]
    peak_vals = [q["peak_dbfs"] for q in qas if q.get("finite")]
    tilt_orig = [q["hf_tilt_orig_db"] for q in qas if q.get("finite")]
    tilt_pw = [q["hf_tilt_pw_db"] for q in qas if q.get("finite")]
    tilt_delta = [q["hf_tilt_delta_db"] for q in qas if q.get("finite")]
    acf_orig = [q["acf_periodicity_orig"] for q in qas if q.get("finite")]
    acf_pw = [q["acf_periodicity_pw"] for q in qas if q.get("finite")]
    v_orig = [q["f0_voicing_orig"] for q in qas if q.get("f0_voicing_orig") is not None]
    v_pw = [q["f0_voicing_pw"] for q in qas if q.get("f0_voicing_pw") is not None]

    n_in_rms_window = sum(1 for v in rms_vals if -24.0 <= v <= -14.0)
    bucket_hrs: Dict[str, float] = defaultdict(float)
    bucket_cnt: Counter = Counter()
    lang_cnt: Counter = Counter()
    method_cnt: Counter = Counter()
    airpods_cnt = 0
    en2da_cnt = 0
    real_hrs = 0.0
    synth_hrs = 0.0
    for r in rows:
        b = str(r.get("bucket") or r.get("eval_source") or "unknown")
        dur_h = float(r.get("duration_s") or 0.0) / 3600.0
        bucket_hrs[b] += dur_h
        bucket_cnt[b] += 1
        lang_cnt[str(r.get("whisper_lang") or "unknown")] += 1
        method_cnt[str(r.get("pw_method") or "unknown")] += 1
        if r.get("airpods_profile"):
            airpods_cnt += 1
        if r.get("is_en_to_da"):
            en2da_cnt += 1
        if "synth" in b.lower() or "synth" in str(r.get("source") or "").lower():
            synth_hrs += dur_h
        else:
            real_hrs += dur_h

    total_hrs = sum(float(r.get("duration_s") or 0.0) for r in rows) / 3600.0

    def _stats(vals: List[float]) -> Dict[str, Optional[float]]:
        if not vals:
            return {"mean": None, "min": None, "p5": None, "p50": None, "p95": None, "max": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(a)), 3),
            "min": round(float(np.min(a)), 3),
            "p5": round(float(np.percentile(a, 5)), 3),
            "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "max": round(float(np.max(a)), 3),
        }

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        "total_clips": len(rows),
        "total_hours": round(total_hrs, 4),
        "real_speech_hours": round(real_hrs, 4),
        "real_speech_pct": round(100.0 * real_hrs / max(total_hrs, 1e-6), 2),
        "synth_tts_hours": round(synth_hrs, 4),
        "failures_count": len(failures),
        "failures_sample": failures[:10],
        "nan_or_inf_clips": sum(1 for q in qas if not q.get("finite")),
        "silent_clips": sum(1 for q in qas if q.get("silent")),
        "rms_in_minus24_to_minus14_pct": round(100.0 * n_in_rms_window / max(len(rms_vals), 1), 2),
        "method_counts": dict(method_cnt),
        "airpods_profile_clips": airpods_cnt,
        "airpods_profile_pct": round(100.0 * airpods_cnt / max(len(rows), 1), 2),
        "whisper_lang_counts": dict(lang_cnt),
        "en_to_da_clips": en2da_cnt,
        "buckets": {
            b: {"count": bucket_cnt[b], "hours": round(bucket_hrs[b], 4)}
            for b in sorted(bucket_cnt)
        },
        "qa_metrics": {
            "rms_dbfs": _stats(rms_vals),
            "peak_dbfs": _stats(peak_vals),
            "hf_tilt_orig_db": _stats(tilt_orig),
            "hf_tilt_pw_db": _stats(tilt_pw),
            "hf_tilt_delta_db": _stats(tilt_delta),
            "acf_periodicity_orig": _stats(acf_orig),
            "acf_periodicity_pw": _stats(acf_pw),
            "f0_voicing_orig": _stats(v_orig),
            "f0_voicing_pw": _stats(v_pw),
        },
        "elapsed_seconds": round(elapsed_s, 2),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    p = argparse.ArgumentParser(description="CPU-Only Pseudo-Whisper Synthesis & Tier 1 DSP Pipeline.")
    p.add_argument("--mode", choices=["train", "eval", "real-eval"], default="train")
    p.add_argument("--train-manifest", type=str, default=str(root / "data/merged/train_final.jsonl"))
    p.add_argument("--val-manifest", type=str, default=str(root / "data/merged/val_final.jsonl"))
    p.add_argument("--out-dir", type=str, default=str(root / "data/pseudo_whisper"))
    p.add_argument("--eval-dir", type=str, default=str(root / "data/eval"))
    p.add_argument("--target-hours", type=float, default=9.10, help="Target hours for stratified training subset")
    p.add_argument("--eval-per-source", type=int, default=75, help="Clips per eval source (4 x 75 = 300)")
    p.add_argument("--pyworld-ratio", type=float, default=0.70, help="Fraction synthesized via PyWORLD (rest LPC)")
    p.add_argument("--airpods-ratio", type=float, default=0.35, help="Fraction with AirPods Pro 3 Bluetooth HFP channel profile before Tier 1 DSP")
    p.add_argument("--workers", type=int, default=8, help="CPU worker processes (capped <= 8)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="Optional cap for dry-run QA testing (0 = full)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing synthesized WAVs")
    p.add_argument("--hf-token", type=str, default="", help="Optional Hugging Face token for real-eval")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.workers > 8:
        print(f"[Guard] Clamping --workers from {args.workers} to 8 to protect GPU training host CPU.", flush=True)
        args.workers = 8
    if args.mode == "train":
        run_train_mode(args)
    elif args.mode == "eval":
        run_eval_mode(args)
    elif args.mode == "real-eval":
        run_real_eval_mode(args)


if __name__ == "__main__":
    main()
