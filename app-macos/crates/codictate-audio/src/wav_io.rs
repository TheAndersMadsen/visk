//! Clean 16 kHz mono PCM16 WAV reader and writer powered by `hound`.

use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

use crate::AudioError;
use crate::resampler::{Resampler, TARGET_SAMPLE_RATE, mix_to_mono};

/// Reads any PCM or IEEE-float WAV file, mixes multi-channel audio cleanly to mono,
/// and resamples to exact **16,000 Hz `f32`** (`-1.0..=1.0`).
///
/// Ideal for CLI `codictate transcribe <wav>`, offline benchmarks, and tests.
pub fn read_wav_16k_mono(path: impl AsRef<Path>) -> Result<Vec<f32>, AudioError> {
    let path_ref = path.as_ref();
    let mut reader = WavReader::open(path_ref).map_err(|e| AudioError::WavIo {
        path: path_ref.display().to_string(),
        message: e.to_string(),
    })?;

    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err(AudioError::WavIo {
            path: path_ref.display().to_string(),
            message: format!(
                "invalid WAV header: channels={}, sample_rate={}",
                spec.channels, spec.sample_rate
            ),
        });
    }

    let interleaved_f32: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader
            .samples::<f32>()
            .map(|r| {
                r.map(|s| if s.is_finite() { s } else { 0.0 })
                    .map_err(|e| AudioError::WavIo {
                        path: path_ref.display().to_string(),
                        message: e.to_string(),
                    })
            })
            .collect::<Result<Vec<f32>, _>>()?,
        SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            if bits == 0 || bits > 32 {
                return Err(AudioError::WavIo {
                    path: path_ref.display().to_string(),
                    message: format!("unsupported integer bit depth: {bits}"),
                });
            }
            let scale = (1u64 << (bits - 1)) as f64;
            reader
                .samples::<i32>()
                .map(|r| {
                    r.map(|s| ((s as f64) / scale).clamp(-1.0, 1.0) as f32)
                        .map_err(|e| AudioError::WavIo {
                            path: path_ref.display().to_string(),
                            message: e.to_string(),
                        })
                })
                .collect::<Result<Vec<f32>, _>>()?
        }
    };

    let channels = spec.channels as usize;
    if spec.sample_rate == TARGET_SAMPLE_RATE {
        return Ok(mix_to_mono(&interleaved_f32, channels));
    }

    let mut resampler = Resampler::to_16k(spec.sample_rate);
    let frames = interleaved_f32.len() / channels;
    let est_len = ((frames as u128 * TARGET_SAMPLE_RATE as u128) / (spec.sample_rate as u128))
        .saturating_add(8) as usize;
    let mut out = Vec::with_capacity(est_len);
    resampler.process_interleaved(&interleaved_f32, channels, &mut out);
    resampler.flush(&mut out);
    Ok(out)
}

/// Writes 16 kHz mono `f32` PCM samples (`-1.0..=1.0`) as a 16-bit signed PCM WAV file.
pub fn write_wav_16k_mono(path: impl AsRef<Path>, pcm: &[f32]) -> Result<(), AudioError> {
    write_wav_pcm16(path, pcm, TARGET_SAMPLE_RATE, 1)
}

/// Writes interleaved `f32` PCM samples at an arbitrary sample rate and channel count as PCM16 WAV.
pub fn write_wav_pcm16(
    path: impl AsRef<Path>,
    pcm: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<(), AudioError> {
    let path_ref = path.as_ref();
    if channels == 0 || sample_rate == 0 {
        return Err(AudioError::WavIo {
            path: path_ref.display().to_string(),
            message: format!("invalid WAV spec: sample_rate={sample_rate}, channels={channels}"),
        });
    }

    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };

    let mut writer = WavWriter::create(path_ref, spec).map_err(|e| AudioError::WavIo {
        path: path_ref.display().to_string(),
        message: e.to_string(),
    })?;

    for &sample in pcm {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let quantized = (clamped * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        writer
            .write_sample(quantized)
            .map_err(|e| AudioError::WavIo {
                path: path_ref.display().to_string(),
                message: e.to_string(),
            })?;
    }

    writer.finalize().map_err(|e| AudioError::WavIo {
        path: path_ref.display().to_string(),
        message: e.to_string(),
    })?;
    Ok(())
}
