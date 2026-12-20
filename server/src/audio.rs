//! Audio PCM / WAV decoding and fast linear resampling to 16 kHz mono f32.

use std::io::Cursor;

use anyhow::{anyhow, Context, Result};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Decodes little-endian signed 16-bit PCM bytes (`pcm_s16le`) into normalized `[-1.0, 1.0]` f32
/// and resamples to 16 kHz mono if `sample_rate != 16000`.
pub fn decode_pcm_s16le(bytes: &[u8], sample_rate: u32, channels: u16) -> Vec<f32> {
    let ch = usize::from(channels.max(1));
    let mut samples = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]);
        samples.push(f32::from(s) / 32768.0);
    }
    let mono = mix_to_mono(&samples, ch);
    resample_to_16k(&mono, sample_rate)
}

/// Decodes little-endian 32-bit IEEE float PCM bytes (`pcm_f32le`) to 16 kHz mono f32.
pub fn decode_pcm_f32le(bytes: &[u8], sample_rate: u32, channels: u16) -> Vec<f32> {
    let ch = usize::from(channels.max(1));
    let mut samples = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        samples.push(if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 });
    }
    let mono = mix_to_mono(&samples, ch);
    resample_to_16k(&mono, sample_rate)
}

/// Decodes an in-memory WAV byte buffer into 16 kHz mono f32 PCM.
pub fn decode_wav_bytes_to_16k_mono(bytes: &[u8]) -> Result<Vec<f32>> {
    let cursor = Cursor::new(bytes);
    let mut reader = hound::WavReader::new(cursor).context("failed to parse WAV header")?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels.max(1));
    if spec.sample_rate == 0 {
        return Err(anyhow!("invalid WAV sample_rate=0"));
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|r| r.map(|v| if v.is_finite() { v } else { 0.0 }))
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to decode float32 WAV")?,
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|r| r.map(|s| f32::from(s) / 32768.0))
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to decode int16 WAV")?,
        (hound::SampleFormat::Int, 24) => reader
            .samples::<i32>()
            .map(|r| r.map(|s| s as f32 / 8_388_608.0))
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to decode int24 WAV")?,
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|r| r.map(|s| s as f32 / 2_147_483_648.0))
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("failed to decode int32 WAV")?,
        (fmt, bits) => {
            return Err(anyhow!("unsupported WAV format {fmt:?} {bits}-bit"));
        }
    };

    let mono = mix_to_mono(&interleaved, channels);
    Ok(resample_to_16k(&mono, spec.sample_rate))
}

pub fn mix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

pub fn resample_to_16k(mono: &[f32], src_rate: u32) -> Vec<f32> {
    if src_rate == 0 || src_rate == TARGET_SAMPLE_RATE || mono.is_empty() {
        return mono.to_vec();
    }
    let ratio = f64::from(src_rate) / f64::from(TARGET_SAMPLE_RATE);
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let s0 = mono[idx.min(mono.len() - 1)];
        let s1 = mono[(idx + 1).min(mono.len() - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}
