//! `codictate-audio` — Native macOS microphone capture, anti-aliased 16 kHz resampling,
//! adaptive VAD & long-audio slicing, CoreAudio RAII media ducking, WAV I/O, and tactile cues.

pub mod airpods_hfp;
pub mod capture;
pub mod cues;
pub mod ducking;
pub mod resampler;
pub mod vad;
pub mod wav_io;
pub mod whisper_dsp;

use thiserror::Error;

pub use airpods_hfp::{
    AirpodsHeadsetInfo, AirpodsHfpConfig, AirpodsHfpMode, AirpodsHfpStatus,
    AirpodsHighStereoController,
};
pub use capture::{
    AudioCapture, AudioDeviceInfo, AudioLevelFrame, CaptureConfig, CaptureSession, LevelAnalyzer,
    list_input_devices,
};
pub use cues::{
    CUE_SAMPLE_RATE, CueConfig, CueKind, CuePlayer, CueStyle, cached_cue_wav, play_cue,
    render_cue_wav, synthesize_cue, synthesize_cue_stereo,
};
pub use ducking::{
    AudioDuckGuard, DEFAULT_DUCK_FADE_MS, OutputTransport, OutputVolumeState,
    query_default_output_state,
};
pub use resampler::{Resampler, TARGET_SAMPLE_RATE, mix_to_mono, resample_to_16k_mono};
pub use vad::{
    AudioQualityStats, AudioSlice, VadSliceConfig, plan_speech_slices, trim_and_normalize,
};
pub use wav_io::{read_wav_16k_mono, write_wav_16k_mono, write_wav_pcm16};
pub use whisper_dsp::{PreconditionStats, WhisperDspConfig, WhisperMode, WhisperPreconditioner};

/// Structured error type for `codictate-audio` operations.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("no audio input device available")]
    NoInputDevice,

    #[error("no audio output device available")]
    NoOutputDevice,

    #[error("audio input device not found: {0}")]
    DeviceNotFound(String),

    #[error("failed to enumerate audio devices: {0}")]
    DeviceEnumeration(String),

    #[error("unsupported audio stream configuration: {0}")]
    UnsupportedConfig(String),

    #[error("failed to build audio stream: {0}")]
    StreamBuild(String),

    #[error("failed to start audio stream: {0}")]
    StreamPlay(String),

    #[error("WAV I/O error for '{path}': {message}")]
    WavIo { path: String, message: String },

    #[error("CoreAudio error ({context}): OSStatus {status}")]
    CoreAudio { context: String, status: i32 },
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;

    #[test]
    fn public_handles_are_send_and_sync_as_expected() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}

        assert_send::<CaptureSession>();
        assert_sync::<CaptureSession>();
        assert_send::<AudioDuckGuard>();
        assert_send::<CuePlayer>();
        assert_sync::<CuePlayer>();
        assert_send::<WhisperPreconditioner>();
        assert_sync::<WhisperPreconditioner>();
        assert_send::<AirpodsHighStereoController>();
        assert_sync::<AirpodsHighStereoController>();
    }

    /// Generates a deterministic speech-like multi-harmonic formant waveform.
    fn synth_voice_tone(num_samples: usize, sample_rate: u32, amp: f32) -> Vec<f32> {
        let sr = sample_rate as f32;
        (0..num_samples)
            .map(|i| {
                let t = i as f32 / sr;
                // Natural syllable-like amplitude envelope (~4 Hz modulation)
                let env = 0.65 + 0.35 * (2.0 * PI * 4.0 * t).sin();
                let sig = 0.50 * (2.0 * PI * 180.0 * t).sin()
                    + 0.30 * (2.0 * PI * 460.0 * t).sin()
                    + 0.15 * (2.0 * PI * 1150.0 * t).sin()
                    + 0.05 * (2.0 * PI * 2400.0 * t).sin();
                sig * env * amp
            })
            .collect()
    }

    /// Measures spectral magnitude at `target_hz` via Goertzel DFT on `pcm`.
    fn dft_magnitude(pcm: &[f32], sample_rate: u32, target_hz: f32) -> f32 {
        let n = pcm.len();
        if n == 0 {
            return 0.0;
        }
        let omega = 2.0 * PI * target_hz / (sample_rate as f32);
        let coeff = 2.0 * omega.cos();
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        for &x in pcm {
            let s0 = (x as f64) + (coeff as f64) * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let power = (s1 * s1 + s2 * s2 - (coeff as f64) * s1 * s2).max(0.0);
        ((2.0 * power.sqrt()) / (n as f64)) as f32
    }

    #[test]
    fn resampler_48khz_stereo_to_16khz_mono_frequency_and_length_accuracy() {
        let src_rate = 48_000u32;
        let duration_s = 2usize;
        let frames = src_rate as usize * duration_s;
        let freq_hz = 440.0f32;

        // Build 48 kHz stereo signal: Left = 0.6 * sin(440Hz), Right = 0.4 * sin(440Hz)
        // Expected mono average amplitude = 0.50 at exact 440.0 Hz.
        let mut stereo = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f32 / src_rate as f32;
            let s = (2.0 * PI * freq_hz * t).sin();
            stereo.push(0.6 * s);
            stereo.push(0.4 * s);
        }

        // Feed in realistic streaming callback chunks (e.g. 512 stereo frames at a time)
        // to prove stateful streaming produces identical output to one-shot.
        let mut streaming = Resampler::to_16k(src_rate);
        let mut out_stream = Vec::new();
        for chunk in stereo.chunks(512 * 2) {
            streaming.process_interleaved(chunk, 2, &mut out_stream);
        }
        streaming.flush(&mut out_stream);

        let out_oneshot = resample_to_16k_mono(&stereo, src_rate, 2);
        assert_eq!(out_stream.len(), TARGET_SAMPLE_RATE as usize * duration_s);
        assert_eq!(out_oneshot.len(), TARGET_SAMPLE_RATE as usize * duration_s);

        let max_stream_diff = out_stream
            .iter()
            .zip(out_oneshot.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_stream_diff < 1e-6,
            "streaming and one-shot must match identically (diff={max_stream_diff})"
        );

        // Trim initial 20 ms filter settling transient and measure frequency + amplitude.
        let steady = &out_stream[320..out_stream.len() - 320];
        let mag_440 = dft_magnitude(steady, TARGET_SAMPLE_RATE, 440.0);
        let mag_435 = dft_magnitude(steady, TARGET_SAMPLE_RATE, 435.0);
        let mag_445 = dft_magnitude(steady, TARGET_SAMPLE_RATE, 445.0);
        let mag_880 = dft_magnitude(steady, TARGET_SAMPLE_RATE, 880.0);

        assert!(
            (mag_440 - 0.50).abs() < 0.015,
            "expected ~0.50 amplitude at 440 Hz, got {mag_440}"
        );
        assert!(mag_440 > mag_435 * 20.0 && mag_440 > mag_445 * 20.0);
        assert!(
            mag_880 < 0.005,
            "unexpected harmonic distortion at 880 Hz: {mag_880}"
        );

        // Estimate zero-crossing frequency on steady-state 16 kHz mono output.
        let mut crossings = 0usize;
        for w in steady.windows(2) {
            if w[0] <= 0.0 && w[1] > 0.0 {
                crossings += 1;
            }
        }
        let measured_hz = crossings as f32 / (steady.len() as f32 / TARGET_SAMPLE_RATE as f32);
        assert!(
            (measured_hz - 440.0).abs() < 1.0,
            "expected 440 Hz, measured {measured_hz} Hz"
        );

        // Verify exact 1.0s lengths for 44.1 kHz, 96 kHz, and 16 kHz passthrough too.
        for &rate in &[44_100u32, 96_000, 16_000, 8_000] {
            let one_sec = vec![0.25f32; rate as usize];
            let resampled = resample_to_16k_mono(&one_sec, rate, 1);
            assert_eq!(
                resampled.len(),
                TARGET_SAMPLE_RATE as usize,
                "1.0s at {rate} Hz must resample to exact 16,000 samples"
            );
        }

        // Verify anti-alias low-pass suppresses a 12 kHz out-of-band tone (would alias to 4 kHz).
        let alias_probe: Vec<f32> = (0..src_rate as usize)
            .map(|i| (2.0 * PI * 12_000.0 * (i as f32) / (src_rate as f32)).sin())
            .collect();
        let down = resample_to_16k_mono(&alias_probe, src_rate, 1);
        let aliased_4k = dft_magnitude(&down[320..], TARGET_SAMPLE_RATE, 4_000.0);
        assert!(
            aliased_4k < 0.15,
            "anti-alias LPF should strongly attenuate 12 kHz -> 4 kHz foldback (got {aliased_4k})"
        );
    }

    #[test]
    fn plan_speech_slices_95s_waveform_bounds_zero_speech_dropped_and_alignment() {
        let sr = TARGET_SAMPLE_RATE as usize;
        let total_s = 95usize;
        let mut pcm = vec![0.0f32; total_s * sr];

        // Deterministic gentle background floor (~0.0012 RMS)
        let mut rng: u32 = 0x1234_5678;
        for sample in &mut pcm {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = ((rng >> 16) as f32 / 32768.0) - 1.0;
            *sample = n * 0.0018;
        }

        // Plant realistic speech spans across 95 seconds, including a 36-second continuous monologue
        // from 35.0s..71.0s with a planted subtle quiet breath dip at 52.0s..52.12s (< min_pause_ms)!
        let speech_spans_s: &[(f32, f32)] = &[
            (1.0, 9.0),   // 8s speech
            (10.2, 18.0), // 7.8s speech (1.2s pause)
            (19.5, 29.5), // 10s speech (1.5s pause)
            (35.0, 71.0), // 36s nonstop monologue (> 26s limit -> must split at quietest dip!)
            (73.0, 82.0), // 9s speech (2.0s pause)
            (83.0, 93.0), // 10s speech (1.0s pause)
        ];

        for &(start_s, end_s) in speech_spans_s {
            let s = (start_s * sr as f32) as usize;
            let e = (end_s * sr as f32) as usize;
            let voice = synth_voice_tone(e - s, TARGET_SAMPLE_RATE, 0.22);
            for (dst, src) in pcm[s..e].iter_mut().zip(voice.iter()) {
                *dst += *src;
            }
        }

        // Plant a subtle 100 ms breath dip at 52.0s..52.10s inside the 36s monologue
        // (shorter than 160 ms min_pause_ms so VAD keeps the monologue together, forcing the
        // quietest-dip splitter to discover and cut right at ~52.05s!).
        let dip_start = (52.0 * sr as f32) as usize;
        let dip_end = (52.10 * sr as f32) as usize;
        for sample in &mut pcm[dip_start..dip_end] {
            *sample *= 0.08;
        }

        let cfg = VadSliceConfig::default();
        let max_samples = (cfg.max_slice_s as f64 * TARGET_SAMPLE_RATE as f64).floor() as usize;
        let slices = plan_speech_slices(&pcm, &cfg);

        assert!(
            slices.len() >= 4,
            "expected at least 4 slices for 95s waveform, got {}",
            slices.len()
        );

        // 1. Verify every slice <= 26.0s, exact ms alignment, and strictly ordered boundaries.
        for (idx, sl) in slices.iter().enumerate() {
            assert!(sl.start_sample < sl.end_sample);
            assert!(sl.end_sample <= pcm.len());
            assert!(
                sl.len_samples() <= max_samples,
                "slice {idx} exceeded 26.0s: {} samples ({} ms)",
                sl.len_samples(),
                sl.duration_ms()
            );
            assert!(
                sl.duration_ms() <= 26_000,
                "slice {idx} exceeded 26000 ms: {}",
                sl.duration_ms()
            );
            assert_eq!(sl.start_ms, (sl.start_sample as u64 * 1000) / sr as u64);
            assert_eq!(sl.end_ms, (sl.end_sample as u64 * 1000) / sr as u64);
            if idx > 0 {
                assert!(
                    slices[idx - 1].end_sample <= sl.start_sample,
                    "slices must be non-overlapping and ordered"
                );
            }
        }

        // 2. Verify ZERO speech dropped: every single sample in every planted speech span
        //    is contained inside some returned slice!
        for &(start_s, end_s) in speech_spans_s {
            let s = (start_s * sr as f32) as usize;
            let e = (end_s * sr as f32) as usize;
            let mut covered = 0usize;
            for sl in &slices {
                let ov_s = sl.start_sample.max(s);
                let ov_e = sl.end_sample.min(e);
                if ov_s < ov_e {
                    covered += ov_e - ov_s;
                }
            }
            assert_eq!(
                covered,
                e - s,
                "speech span {start_s}s..{end_s}s dropped {} samples!",
                (e - s).saturating_sub(covered)
            );
        }

        // 3. Verify the forced split inside the 36s monologue landed cleanly near the 52.05s dip
        //    with exact contiguous boundary (`slice_a.end_sample == slice_b.start_sample`).
        let monologue_split = slices.windows(2).find(|pair| {
            pair[0].end_sample == pair[1].start_sample
                && pair[0].end_sample >= 35 * sr
                && pair[0].end_sample <= 71 * sr
        });
        let split_pair = monologue_split.expect("expected contiguous split inside 36s monologue");
        let split_s = split_pair[0].end_sample as f32 / sr as f32;
        assert!(
            (split_s - 52.05).abs() < 0.25,
            "expected split near planted quiet breath dip at 52.05s, landed at {split_s:.3}s"
        );
    }

    #[test]
    fn silent_clip_detection_gates_silence_and_passes_speech() {
        // 1. Pure zeros -> silent
        let zeros = vec![0.0f32; TARGET_SAMPLE_RATE as usize];
        let (out_z, stats_z) = trim_and_normalize(&zeros, TARGET_SAMPLE_RATE);
        assert!(stats_z.is_effectively_silent);
        assert!(out_z.is_empty());
        assert_eq!(stats_z.rms, 0.0);

        // 2. Very quiet ambient noise (rms ~ 0.0005 < threshold) -> silent
        let quiet_hiss: Vec<f32> = (0..TARGET_SAMPLE_RATE as usize)
            .map(|i| 0.0007 * (2.0 * PI * 313.0 * (i as f32) / 16000.0).sin())
            .collect();
        let (out_q, stats_q) = trim_and_normalize(&quiet_hiss, TARGET_SAMPLE_RATE);
        assert!(stats_q.rms < 0.001);
        assert!(stats_q.is_effectively_silent);
        assert!(out_q.is_empty());

        // 3. Real voice-like burst surrounded by 1s leading/trailing silence -> NOT silent, trimmed & normalized
        let mut clip = vec![0.0f32; TARGET_SAMPLE_RATE as usize * 3];
        let speech = synth_voice_tone(TARGET_SAMPLE_RATE as usize, TARGET_SAMPLE_RATE, 0.05);
        clip[16_000..32_000].copy_from_slice(&speech);
        let (out_s, stats_s) = trim_and_normalize(&clip, TARGET_SAMPLE_RATE);
        assert!(!stats_s.is_effectively_silent);
        assert!(!out_s.is_empty());
        assert!(
            stats_s.trimmed_duration_ms < 1_700 && stats_s.trimmed_duration_ms >= 1_000,
            "expected leading/trailing silence trimmed while preserving padding, got {} ms",
            stats_s.trimmed_duration_ms
        );
        assert!(stats_s.gain_applied > 1.5, "expected gentle upward gain on quiet speech");
        let peak_after = out_s.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak_after <= 0.98, "normalized peak must never clip: {peak_after}");
    }

    #[test]
    #[ignore = "needs VISK_TEST_WAV pointing at a short speech clip"]
    fn wav_round_trip_on_real_speech() {
        let wav = std::path::PathBuf::from(std::env::var_os("VISK_TEST_WAV").expect("set VISK_TEST_WAV"));
        let bench_wav = wav.as_path();
        assert!(bench_wav.exists(), "missing {}", bench_wav.display());

        let pcm = read_wav_16k_mono(bench_wav).expect("read speech clip");
        assert!(pcm.len() > TARGET_SAMPLE_RATE as usize / 2, "clip too short");

        // Verify VAD + normalization succeed cleanly on real Danish/English speech.
        let (norm, stats) = trim_and_normalize(&pcm, TARGET_SAMPLE_RATE);
        assert!(!stats.is_effectively_silent, "real speech must not be gated as silent");
        assert!(!norm.is_empty());
        assert!(stats.snr_db > 5.0, "expected positive speech SNR, got {}", stats.snr_db);

        let slices = plan_speech_slices(&pcm, &VadSliceConfig::default());
        assert!(!slices.is_empty(), "expected speech slices");

        // Round-trip 16 kHz mono WAV write -> read and check quantization accuracy.
        let tmp_16k = std::env::temp_dir().join(format!(
            "codictate_audio_rt_{}.wav",
            std::process::id()
        ));
        write_wav_16k_mono(&tmp_16k, &pcm).expect("write 16k wav");
        let reread = read_wav_16k_mono(&tmp_16k).expect("reread 16k wav");
        let _ = std::fs::remove_file(&tmp_16k);

        assert_eq!(reread.len(), pcm.len());
        let max_err = pcm
            .iter()
            .zip(reread.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1.0e-4,
            "PCM16 round-trip error too large: {max_err}"
        );

        // Round-trip 48 kHz stereo WAV -> auto-resample + mono-mix via `read_wav_16k_mono`.
        let sr_48k = 48_000u32;
        let mut stereo_48k = Vec::with_capacity(sr_48k as usize * 2);
        for i in 0..sr_48k as usize {
            let s = 0.4 * (2.0 * PI * 660.0 * (i as f32) / (sr_48k as f32)).sin();
            stereo_48k.push(s);
            stereo_48k.push(s);
        }
        let tmp_48k = std::env::temp_dir().join(format!(
            "codictate_audio_48k_{}.wav",
            std::process::id()
        ));
        write_wav_pcm16(&tmp_48k, &stereo_48k, sr_48k, 2).expect("write 48k stereo wav");
        let mono_16k = read_wav_16k_mono(&tmp_48k).expect("read + resample 48k stereo wav");
        let _ = std::fs::remove_file(&tmp_48k);

        assert_eq!(mono_16k.len(), TARGET_SAMPLE_RATE as usize);
        let mag_660 = dft_magnitude(&mono_16k[320..mono_16k.len() - 320], TARGET_SAMPLE_RATE, 660.0);
        assert!(
            (mag_660 - 0.40).abs() < 0.02,
            "expected ~0.40 magnitude at 660 Hz after 48k stereo WAV read, got {mag_660}"
        );
    }

    #[test]
    fn level_analyzer_emits_40hz_frames_with_band_selectivity() {
        let mut analyzer = LevelAnalyzer::new(TARGET_SAMPLE_RATE);
        let tone_450: Vec<f32> = (0..TARGET_SAMPLE_RATE as usize)
            .map(|i| 0.35 * (2.0 * PI * 450.0 * (i as f32) / (TARGET_SAMPLE_RATE as f32)).sin())
            .collect();
        let silence = vec![0.0f32; TARGET_SAMPLE_RATE as usize];

        let mut frames = Vec::new();
        analyzer.push_samples(&tone_450, |f| frames.push(f));
        assert_eq!(frames.len(), 40, "1.0s at 25 ms hop must emit exact 40 frames (40 Hz)");
        let last_tone = frames.last().copied().unwrap();
        assert!(last_tone.is_speech);
        assert!(last_tone.rms > 0.20);
        assert_eq!(last_tone.elapsed_ms, 1000);
        // Band 5 is centered at 450 Hz; band 15 is centered at 6800 Hz.
        assert!(
            last_tone.bands[5] > last_tone.bands[15] + 0.35,
            "450 Hz tone must peak strongly in band 5 ({}) vs band 15 ({})",
            last_tone.bands[5],
            last_tone.bands[15]
        );

        analyzer.push_samples(&silence, |f| frames.push(f));
        assert_eq!(frames.len(), 80);
        assert!(!frames.last().unwrap().is_speech, "speech indicator must clear after hangover");
    }

    #[test]
    fn cue_synthesis_is_click_free_and_bounded() {
        for kind in [CueKind::Start, CueKind::Stop, CueKind::Cancel] {
            let pcm = synthesize_cue(kind, 48_000, 0.20);
            assert!(!pcm.is_empty());
            assert_eq!(pcm[0], 0.0, "start sample must be zero to prevent clicks");
            assert_eq!(*pcm.last().unwrap(), 0.0, "end sample must be zero to prevent clicks");
            let peak = pcm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            assert!(peak <= 0.2001 && peak > 0.15, "peak {peak} out of expected gain range");
            assert!(pcm.iter().all(|s| s.is_finite()));
        }

        // Disabled cue player must be an instant no-op.
        let player = CuePlayer::new(CueConfig {
            enabled: false,
            style: CueStyle::SubtleGlass,
            gain: 1.0,
        });
        assert!(!player.is_enabled());
        player.play(CueKind::Start);
    }

    #[test]
    fn macos_coreaudio_devices_and_readonly_output_volume_smoke() {
        let devices = list_input_devices().expect("list_input_devices should succeed on macOS");
        eprintln!("[CoreAudio smoke] input devices ({}): {devices:?}", devices.len());
        for dev in &devices {
            assert!(!dev.name.is_empty());
            assert!(dev.sample_rate > 0);
            assert!(dev.channels > 0);
        }
        let default_count = devices.iter().filter(|d| d.is_default).count();
        assert!(
            default_count <= 1,
            "at most one input device may be marked default, got {default_count}"
        );
        if !devices.is_empty() && default_count == 1 {
            assert!(devices[0].is_default, "default input device should be listed first");
        }

        // Strictly read-only query of default output device volume/mute/transport!
        let out_state = query_default_output_state()
            .expect("query_default_output_state should succeed on macOS");
        eprintln!("[CoreAudio smoke] default output state (read-only): {out_state:?}");
        assert_ne!(out_state.device_id, 0);
        if let Some(v) = out_state.volume {
            assert!(
                (0.0..=1.0).contains(&v),
                "CoreAudio scalar volume out of range: {v}"
            );
        }

        // `engage(100)` is a strict no-op — never modifies live system volume.
        let noop_guard = AudioDuckGuard::engage(100);
        assert!(!noop_guard.is_active());
    }

    #[test]
    fn edge_cases_nonexistent_device_bad_wav_dc_nan_and_6min_monologue() {
        // 1. Requesting a nonexistent input device returns clean DeviceNotFound error.
        let (tx, _rx) = crossbeam_channel::bounded(8);
        let err = AudioCapture::start(Some("__codictate_nonexistent_mic_xyz__"), tx)
            .expect_err("nonexistent device must return Err");
        assert!(matches!(err, AudioError::DeviceNotFound(_)));

        // 2. Reading a nonexistent WAV returns clean WavIo error.
        let wav_err = read_wav_16k_mono("/tmp/__codictate_missing_file_xyz__.wav")
            .expect_err("missing wav must return Err");
        assert!(matches!(wav_err, AudioError::WavIo { .. }));

        // 3. NaN / Inf / DC offset resilience in trim_and_normalize.
        let mut dirty = synth_voice_tone(TARGET_SAMPLE_RATE as usize, TARGET_SAMPLE_RATE, 0.10);
        for s in &mut dirty {
            *s += 0.45; // large DC offset
        }
        dirty[100] = f32::NAN;
        dirty[200] = f32::INFINITY;
        let (clean, stats) = trim_and_normalize(&dirty, TARGET_SAMPLE_RATE);
        assert!(!stats.is_effectively_silent);
        assert!(clean.iter().all(|s| s.is_finite()));

        // 4. Tiny chunk streaming equivalence in Resampler (1, 2, 3, 7 sample chunks).
        let src = synth_voice_tone(48_000, 48_000, 0.3);
        let reference = resample_to_16k_mono(&src, 48_000, 1);
        for &chunk_sz in &[1usize, 2, 3, 7, 1023] {
            let mut r = Resampler::to_16k(48_000);
            let mut out = Vec::new();
            for c in src.chunks(chunk_sz) {
                r.process_mono(c, &mut out);
            }
            r.flush(&mut out);
            assert_eq!(out.len(), reference.len(), "chunk_sz={chunk_sz}");
            let diff = out
                .iter()
                .zip(reference.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-6, "chunk_sz={chunk_sz} diff={diff}");
        }

        // 5. 6-minute (360s) pure nonstop speech monologue -> every slice <= 26.0s, 0 samples dropped!
        let sr = TARGET_SAMPLE_RATE as usize;
        let total_samples = 360 * sr;
        let monologue = synth_voice_tone(total_samples, TARGET_SAMPLE_RATE, 0.18);
        let cfg = VadSliceConfig::default();
        let max_samples = (cfg.max_slice_s as f64 * sr as f64).floor() as usize;
        let slices = plan_speech_slices(&monologue, &cfg);
        assert!(slices.len() >= 14, "360s / 26s needs at least 14 slices, got {}", slices.len());
        let mut total_covered = 0usize;
        for (i, sl) in slices.iter().enumerate() {
            assert!(sl.len_samples() <= max_samples);
            if i > 0 {
                assert_eq!(
                    slices[i - 1].end_sample, sl.start_sample,
                    "continuous monologue slices must be strictly contiguous with 0 dropped audio"
                );
            }
            total_covered += sl.len_samples();
        }
        assert_eq!(total_covered, total_samples);
    }

    #[test]
    fn resampler_dead_second_channel_avoids_6db_loss_on_usb_interfaces() {
        let src_rate = 48_000u32;
        let frames = src_rate as usize;
        // Simulate a 2-channel USB interface where XLR Ch1 has 0.40 amp signal and Ch2 is dead (0.0).
        let mut stereo_dead_right = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = 0.40 * (2.0 * PI * 440.0 * (i as f32) / (src_rate as f32)).sin();
            stereo_dead_right.push(s);
            stereo_dead_right.push(0.0);
        }

        // One-shot mix_to_mono must preserve full 0.40 amplitude (NOT 0.20!).
        let mono_direct = mix_to_mono(&stereo_dead_right, 2);
        let mag_direct = dft_magnitude(&mono_direct, src_rate, 440.0);
        assert!(
            (mag_direct - 0.40).abs() < 0.01,
            "expected full 0.40 amplitude with dead Ch2, got {mag_direct}"
        );

        // Streaming Resampler::process_interleaved must also preserve full 0.40 amplitude!
        let mut r = Resampler::to_16k(src_rate);
        let mut out_16k = Vec::new();
        for chunk in stereo_dead_right.chunks(512 * 2) {
            r.process_interleaved(chunk, 2, &mut out_16k);
        }
        r.flush(&mut out_16k);
        let mag_16k = dft_magnitude(&out_16k[320..out_16k.len() - 320], TARGET_SAMPLE_RATE, 440.0);
        assert!(
            (mag_16k - 0.40).abs() < 0.015,
            "streaming dead-channel detection must preserve full 0.40 amplitude (got {mag_16k})"
        );
    }

    #[test]
    fn vad_trim_and_normalize_is_immune_to_isolated_fn_clicks() {
        let sr = TARGET_SAMPLE_RATE as usize;

        // 1. Quiet speech (0.012 RMS) + loud -5 dBFS (0.56) Fn click spike at start and mid-clip.
        let mut clip = vec![0.0f32; sr * 3];
        // Isolated click at t = 0.05s (well before speech at 1.0s..2.0s)
        for i in 0..120 {
            clip[800 + i] = 0.56 * (2.0 * PI * 800.0 * (i as f32) / sr as f32).sin();
        }
        let quiet_speech = synth_voice_tone(sr, TARGET_SAMPLE_RATE, 0.03);
        clip[sr..sr * 2].copy_from_slice(&quiet_speech);
        // Isolated click inside speech at t = 1.5s
        for i in 0..120 {
            clip[sr + sr / 2 + i] += 0.56 * (2.0 * PI * 900.0 * (i as f32) / sr as f32).sin();
        }

        let (norm, stats) = trim_and_normalize(&clip, TARGET_SAMPLE_RATE);
        assert!(!stats.is_effectively_silent);
        // Must NOT be throttled to 0.95/0.56 = 1.69x! Should apply full ~5x..10x gain.
        assert!(
            stats.gain_applied > 4.0,
            "isolated click must not throttle quiet speech gain (got {:.2}x)",
            stats.gain_applied
        );
        // Must trim away the dead air before the isolated early click at t=0.05s!
        assert!(
            stats.trimmed_duration_ms < 1_750,
            "isolated click at t=0.05s must not anchor trim start (got {} ms)",
            stats.trimmed_duration_ms
        );
        let peak_after = norm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak_after <= 0.96, "soft limiter must prevent clipping: {peak_after}");

        // 2. Single isolated Fn click in pure silence must be gated as silent!
        let mut click_only = vec![0.0f32; sr * 2];
        for i in 0..120 {
            click_only[sr / 2 + i] = 0.50 * (2.0 * PI * 900.0 * (i as f32) / sr as f32).sin();
        }
        let (out_click, stats_click) = trim_and_normalize(&click_only, TARGET_SAMPLE_RATE);
        assert!(
            stats_click.is_effectively_silent,
            "single isolated Fn click in silence must be gated as effectively silent"
        );
        assert!(out_click.is_empty());
    }

    #[test]
    fn whisper_mode_serde_snake_case_contract() {
        assert_eq!(serde_json::to_string(&WhisperMode::Off).unwrap(), "\"off\"");
        assert_eq!(serde_json::to_string(&WhisperMode::Auto).unwrap(), "\"auto\"");
        assert_eq!(serde_json::to_string(&WhisperMode::Boost).unwrap(), "\"boost\"");
        assert_eq!(WhisperMode::default(), WhisperMode::Auto);
        assert_eq!(
            serde_json::from_str::<WhisperMode>("\"boost\"").unwrap(),
            WhisperMode::Boost
        );
    }
}
