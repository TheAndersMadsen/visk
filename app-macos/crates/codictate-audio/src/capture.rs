//! Production CoreAudio / `cpal` microphone capture with live 16 kHz mono resampling
//! and 40 Hz 16-band spectrum streaming for the HUD waveform.

use std::f32::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use crossbeam_channel::{Sender, bounded, select};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::AudioError;
use crate::resampler::{Resampler, TARGET_SAMPLE_RATE};
use crate::whisper_dsp::{BiquadHighPass, WhisperMode};

/// Metadata describing a macOS audio input device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub is_default: bool,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Realtime metering frame streamed at ~40 Hz for the floating HUD waveform.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioLevelFrame {
    /// Root-mean-square amplitude in `[0.0, 1.0]`.
    pub rms: f32,
    /// Peak absolute amplitude in `[0.0, 1.0]`.
    pub peak: f32,
    /// 16 speech-tuned logarithmic spectral energy bands in `[0.0, 1.0]`.
    pub bands: [f32; 16],
    /// Fast realtime speech-activity indicator with hangover smoothing.
    pub is_speech: bool,
    /// Elapsed audio time in milliseconds derived from the 16 kHz sample clock.
    pub elapsed_ms: u64,
}

/// Lists all available audio input devices on the host, placing the system default first.
pub fn list_input_devices() -> Result<Vec<AudioDeviceInfo>, AudioError> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|dev| dev.name().ok());

    let devices = host
        .input_devices()
        .map_err(|e| AudioError::DeviceEnumeration(e.to_string()))?;

    let mut result = Vec::new();
    let mut default_marked = false;

    for dev in devices {
        let name = match dev.name() {
            Ok(n) => n,
            Err(e) => {
                debug!("Skipping unnamed input device: {e}");
                continue;
            }
        };

        let (sample_rate, channels) = match dev.default_input_config() {
            Ok(cfg) => (cfg.sample_rate().0, cfg.channels()),
            Err(e) => {
                // Fallback to supported ranges if the device has no default config yet.
                match dev.supported_input_configs() {
                    Ok(mut ranges) => {
                        if let Some(first) = ranges.next() {
                            (first.max_sample_rate().0, first.channels())
                        } else {
                            debug!("Skipping input device '{name}' with no configs: {e}");
                            continue;
                        }
                    }
                    Err(_) => {
                        debug!("Skipping unusable input device '{name}': {e}");
                        continue;
                    }
                }
            }
        };

        let is_default = if !default_marked {
            default_name.as_deref() == Some(name.as_str())
        } else {
            false
        };
        if is_default {
            default_marked = true;
        }

        result.push(AudioDeviceInfo {
            name,
            is_default,
            sample_rate,
            channels,
        });
    }

    // Place the system default device first while preserving relative order for others.
    if let Some(pos) = result.iter().position(|d| d.is_default)
        && pos > 0
    {
        let def = result.remove(pos);
        result.insert(0, def);
    }

    Ok(result)
}

/// Configuration options for starting an [`AudioCapture`] session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureConfig {
    /// Optional input device name (`None` selects the system default microphone).
    pub device_name: Option<String>,
    /// Whisper Mode sensitivity profile used by the live HUD [`LevelAnalyzer`].
    #[serde(default)]
    pub whisper_mode: WhisperMode,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            device_name: None,
            whisper_mode: WhisperMode::Auto,
        }
    }
}

/// Entry point for starting live 16 kHz mono microphone capture.
#[derive(Debug, Default, Clone, Copy)]
pub struct AudioCapture;

impl AudioCapture {
    /// Starts microphone capture from `device_name` (or the system default input device when `None`),
    /// streaming ~40 Hz `AudioLevelFrame` updates to `level_tx` with default [`WhisperMode::Auto`].
    pub fn start(
        device_name: Option<&str>,
        level_tx: Sender<AudioLevelFrame>,
    ) -> Result<CaptureSession, AudioError> {
        Self::start_with_optional_levels(device_name, Some(level_tx))
    }

    /// Starts microphone capture without a HUD level channel.
    pub fn start_silent(device_name: Option<&str>) -> Result<CaptureSession, AudioError> {
        Self::start_with_optional_levels(device_name, None)
    }

    /// Starts microphone capture with an optional HUD level channel and default [`WhisperMode::Auto`].
    pub fn start_with_optional_levels(
        device_name: Option<&str>,
        level_tx: Option<Sender<AudioLevelFrame>>,
    ) -> Result<CaptureSession, AudioError> {
        Self::start_with_config(
            CaptureConfig {
                device_name: device_name.map(str::to_owned),
                whisper_mode: WhisperMode::Auto,
            },
            level_tx,
        )
    }

    /// Starts microphone capture with an explicit [`CaptureConfig`] (including [`WhisperMode`]).
    pub fn start_with_config(
        config: CaptureConfig,
        level_tx: Option<Sender<AudioLevelFrame>>,
    ) -> Result<CaptureSession, AudioError> {
        let requested_name = config
            .device_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        // Pre-allocate ~30 seconds of 16 kHz mono PCM to keep reallocations rare.
        let pcm_buf = Arc::new(Mutex::new(Vec::<f32>::with_capacity(
            TARGET_SAMPLE_RATE as usize * 30,
        )));
        let sample_count = Arc::new(AtomicUsize::new(0));
        let is_running = Arc::new(AtomicBool::new(false));
        let stream_error = Arc::new(Mutex::new(None::<String>));
        let whisper_mode_atom = Arc::new(AtomicU8::new(whisper_mode_to_u8(config.whisper_mode)));

        let (init_tx, init_rx) = bounded::<Result<AudioDeviceInfo, AudioError>>(1);
        let (stop_tx, stop_rx) = bounded::<()>(1);

        let pcm_buf_worker = Arc::clone(&pcm_buf);
        let sample_count_worker = Arc::clone(&sample_count);
        let is_running_worker = Arc::clone(&is_running);
        let stream_error_worker = Arc::clone(&stream_error);
        let whisper_mode_worker = Arc::clone(&whisper_mode_atom);

        let worker = thread::Builder::new()
            .name("codictate-audio-capture".to_string())
            .spawn(move || {
                capture_worker_main(
                    requested_name,
                    level_tx,
                    init_tx,
                    stop_rx,
                    pcm_buf_worker,
                    sample_count_worker,
                    is_running_worker,
                    stream_error_worker,
                    whisper_mode_worker,
                );
            })
            .map_err(|e| AudioError::StreamBuild(format!("failed to spawn capture thread: {e}")))?;

        let device_info = init_rx
            .recv()
            .map_err(|_| AudioError::StreamBuild("capture thread exited before init".into()))??;

        Ok(CaptureSession {
            device_info,
            pcm_buf,
            sample_count,
            is_running,
            stream_error,
            whisper_mode: whisper_mode_atom,
            stop_tx: Some(stop_tx),
            worker: Some(worker),
        })
    }
}

/// Active microphone capture handle (`Send + Sync`).
///
/// Automatically stops capture on `Drop` if not explicitly stopped via [`CaptureSession::stop`].
pub struct CaptureSession {
    device_info: AudioDeviceInfo,
    pcm_buf: Arc<Mutex<Vec<f32>>>,
    sample_count: Arc<AtomicUsize>,
    is_running: Arc<AtomicBool>,
    stream_error: Arc<Mutex<Option<String>>>,
    whisper_mode: Arc<AtomicU8>,
    stop_tx: Option<Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl CaptureSession {
    /// Returns metadata for the active input device.
    pub fn device_info(&self) -> &AudioDeviceInfo {
        &self.device_info
    }

    /// Updates the live HUD [`LevelAnalyzer`]'s [`WhisperMode`] while recording.
    pub fn set_whisper_mode(&self, mode: WhisperMode) {
        self.whisper_mode
            .store(whisper_mode_to_u8(mode), Ordering::Relaxed);
    }

    /// Returns the currently configured [`WhisperMode`] for this session's HUD analyzer.
    pub fn whisper_mode(&self) -> WhisperMode {
        whisper_mode_from_u8(self.whisper_mode.load(Ordering::Relaxed))
    }

    /// Returns a lock-free approximation of captured 16 kHz mono samples so far.
    pub fn sample_count(&self) -> usize {
        self.sample_count.load(Ordering::Relaxed)
    }

    /// Returns elapsed captured audio duration in milliseconds.
    pub fn elapsed_ms(&self) -> u64 {
        (self.sample_count() as u64 * 1000) / (TARGET_SAMPLE_RATE as u64)
    }

    /// Returns `true` while the CoreAudio capture stream is active.
    pub fn is_running(&self) -> bool {
        self.is_running.load(Ordering::Acquire)
    }

    /// Returns the last CoreAudio callback error (e.g. USB mic disconnected), if any.
    pub fn stream_error(&self) -> Option<String> {
        self.stream_error.lock().clone()
    }

    /// Returns a cloned snapshot of all captured 16 kHz mono `f32` PCM samples so far
    /// **without interrupting or stopping** the live microphone stream.
    ///
    /// Designed for live streaming interim transcription during dictation.
    pub fn snapshot_pcm(&self) -> Vec<f32> {
        self.pcm_buf.lock().clone()
    }

    /// Returns only new 16 kHz mono samples captured since `from_sample_offset`,
    /// along with the updated total sample offset.
    pub fn snapshot_pcm_since(&self, from_sample_offset: usize) -> (Vec<f32>, usize) {
        let guard = self.pcm_buf.lock();
        let len = guard.len();
        if from_sample_offset >= len {
            (Vec::new(), len)
        } else {
            (guard[from_sample_offset..].to_vec(), len)
        }
    }

    /// Stops microphone capture, flushes the resampler tail, and returns the complete
    /// 16 kHz mono `f32` PCM recording.
    pub fn stop(mut self) -> Vec<f32> {
        self.shutdown_worker();
        let mut guard = self.pcm_buf.lock();
        std::mem::take(&mut *guard)
    }

    fn shutdown_worker(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.try_send(());
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl std::fmt::Debug for CaptureSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CaptureSession")
            .field("device_info", &self.device_info)
            .field("sample_count", &self.sample_count())
            .field("is_running", &self.is_running())
            .finish()
    }
}

impl Drop for CaptureSession {
    fn drop(&mut self) {
        self.shutdown_worker();
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_worker_main(
    requested_name: Option<String>,
    level_tx: Option<Sender<AudioLevelFrame>>,
    init_tx: Sender<Result<AudioDeviceInfo, AudioError>>,
    stop_rx: crossbeam_channel::Receiver<()>,
    pcm_buf: Arc<Mutex<Vec<f32>>>,
    sample_count: Arc<AtomicUsize>,
    is_running: Arc<AtomicBool>,
    stream_error: Arc<Mutex<Option<String>>>,
    whisper_mode_atom: Arc<AtomicU8>,
) {
    let (device, is_default, resolved_name) = match select_input_device(requested_name.as_deref()) {
        Ok(found) => found,
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };

    let supported_cfg = match device.default_input_config() {
        Ok(cfg) => cfg,
        Err(e) => {
            let _ = init_tx.send(Err(AudioError::UnsupportedConfig(format!(
                "default input config unavailable for '{resolved_name}': {e}"
            ))));
            return;
        }
    };

    let sample_format = supported_cfg.sample_format();
    let stream_cfg: StreamConfig = supported_cfg.into();
    let src_rate = stream_cfg.sample_rate.0;
    let channels = stream_cfg.channels as usize;

    let device_info = AudioDeviceInfo {
        name: resolved_name.clone(),
        is_default,
        sample_rate: src_rate,
        channels: stream_cfg.channels,
    };

    // Bounded channel keeps CoreAudio's realtime IO callback wait-free and immune to
    // any mutex contention from `snapshot_pcm()`.
    let (chunk_tx, chunk_rx) = bounded::<Vec<f32>>(512);

    let err_running = Arc::clone(&is_running);
    let err_slot = Arc::clone(&stream_error);
    let err_name = resolved_name.clone();
    let err_fn = move |err: cpal::StreamError| {
        warn!("CoreAudio input stream error on '{err_name}': {err}");
        err_running.store(false, Ordering::Release);
        *err_slot.lock() = Some(err.to_string());
    };

    let stream = match build_input_stream(&device, &stream_cfg, sample_format, chunk_tx, err_fn) {
        Ok(s) => s,
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };

    if let Err(e) = stream.play() {
        let _ = init_tx.send(Err(AudioError::StreamPlay(e.to_string())));
        return;
    }

    is_running.store(true, Ordering::Release);
    info!(
        device = %device_info.name,
        sample_rate = device_info.sample_rate,
        channels = device_info.channels,
        format = ?sample_format,
        "Started microphone capture"
    );

    if init_tx.send(Ok(device_info)).is_err() {
        // Caller dropped immediately before receiving init confirmation.
        drop(stream);
        is_running.store(false, Ordering::Release);
        return;
    }

    let mut resampler = Resampler::to_16k(src_rate);
    let initial_mode = whisper_mode_from_u8(whisper_mode_atom.load(Ordering::Relaxed));
    let mut analyzer = LevelAnalyzer::with_whisper_mode(TARGET_SAMPLE_RATE, initial_mode);
    let mut resampled_scratch = Vec::<f32>::with_capacity(2048);

    let mut process_chunk = |interleaved: Vec<f32>| {
        resampled_scratch.clear();
        resampler.process_interleaved(&interleaved, channels, &mut resampled_scratch);
        if resampled_scratch.is_empty() {
            return;
        }
        {
            let mut guard = pcm_buf.lock();
            guard.extend_from_slice(&resampled_scratch);
            sample_count.store(guard.len(), Ordering::Relaxed);
        }
        if let Some(tx) = &level_tx {
            let desired_mode = whisper_mode_from_u8(whisper_mode_atom.load(Ordering::Relaxed));
            if analyzer.whisper_mode() != desired_mode {
                analyzer.set_whisper_mode(desired_mode);
            }
            analyzer.push_samples(&resampled_scratch, |frame| {
                // Non-blocking send: drop frame if HUD cannot keep up or disconnected.
                let _ = tx.try_send(frame);
            });
        }
    };

    loop {
        select! {
            recv(chunk_rx) -> msg => {
                match msg {
                    Ok(chunk) => process_chunk(chunk),
                    Err(_) => {
                        debug!("Audio chunk channel closed; ending capture loop");
                        break;
                    }
                }
            }
            recv(stop_rx) -> _ => {
                debug!("Received stop signal for microphone capture");
                break;
            }
        }
    }

    // Stop CoreAudio stream first so no further callbacks run, then drain queued chunks.
    drop(stream);
    is_running.store(false, Ordering::Release);

    while let Ok(chunk) = chunk_rx.try_recv() {
        process_chunk(chunk);
    }

    // Flush the final 2-sample Catmull-Rom lookahead tail.
    resampled_scratch.clear();
    resampler.flush(&mut resampled_scratch);
    if !resampled_scratch.is_empty() {
        let mut guard = pcm_buf.lock();
        guard.extend_from_slice(&resampled_scratch);
        sample_count.store(guard.len(), Ordering::Relaxed);
    }

    debug!(
        total_samples_16k = sample_count.load(Ordering::Relaxed),
        "Stopped microphone capture cleanly"
    );
}

fn select_input_device(
    requested_name: Option<&str>,
) -> Result<(cpal::Device, bool, String), AudioError> {
    let host = cpal::default_host();
    let default_dev = host.default_input_device();
    let default_name = default_dev.as_ref().and_then(|d| d.name().ok());

    match requested_name {
        None => {
            let dev = default_dev.ok_or(AudioError::NoInputDevice)?;
            let name = dev.name().unwrap_or_else(|_| "Default Input".to_string());
            Ok((dev, true, name))
        }
        Some(target) => {
            let devices = host
                .input_devices()
                .map_err(|e| AudioError::DeviceEnumeration(e.to_string()))?;

            let mut case_insensitive_match: Option<(cpal::Device, String)> = None;
            for dev in devices {
                let Ok(name) = dev.name() else {
                    continue;
                };
                if name == target {
                    let is_def = default_name.as_deref() == Some(name.as_str());
                    return Ok((dev, is_def, name));
                }
                if case_insensitive_match.is_none() && name.eq_ignore_ascii_case(target) {
                    case_insensitive_match = Some((dev, name));
                }
            }

            if let Some((dev, name)) = case_insensitive_match {
                let is_def = default_name.as_deref() == Some(name.as_str());
                return Ok((dev, is_def, name));
            }

            Err(AudioError::DeviceNotFound(target.to_string()))
        }
    }
}

fn build_input_stream<E>(
    device: &cpal::Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    chunk_tx: Sender<Vec<f32>>,
    err_fn: E,
) -> Result<Stream, AudioError>
where
    E: FnMut(cpal::StreamError) + Send + 'static,
{
    let stream_res = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _| {
                if !data.is_empty() {
                    let _ = chunk_tx.try_send(data.to_vec());
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_input_stream(
            config,
            move |data: &[i16], _| {
                if !data.is_empty() {
                    let converted: Vec<f32> = data.iter().map(|&s| s as f32 / 32768.0).collect();
                    let _ = chunk_tx.try_send(converted);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_input_stream(
            config,
            move |data: &[u16], _| {
                if !data.is_empty() {
                    let converted: Vec<f32> = data
                        .iter()
                        .map(|&s| (s as f32 - 32768.0) / 32768.0)
                        .collect();
                    let _ = chunk_tx.try_send(converted);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::I32 => device.build_input_stream(
            config,
            move |data: &[i32], _| {
                if !data.is_empty() {
                    let converted: Vec<f32> = data
                        .iter()
                        .map(|&s| (s as f64 / 2_147_483_648.0) as f32)
                        .collect();
                    let _ = chunk_tx.try_send(converted);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::U32 => device.build_input_stream(
            config,
            move |data: &[u32], _| {
                if !data.is_empty() {
                    let converted: Vec<f32> = data
                        .iter()
                        .map(|&s| ((s as f64 - 2_147_483_648.0) / 2_147_483_648.0) as f32)
                        .collect();
                    let _ = chunk_tx.try_send(converted);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::I8 => device.build_input_stream(
            config,
            move |data: &[i8], _| {
                if !data.is_empty() {
                    let converted: Vec<f32> = data.iter().map(|&s| s as f32 / 128.0).collect();
                    let _ = chunk_tx.try_send(converted);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::U8 => device.build_input_stream(
            config,
            move |data: &[u8], _| {
                if !data.is_empty() {
                    let converted: Vec<f32> =
                        data.iter().map(|&s| (s as f32 - 128.0) / 128.0).collect();
                    let _ = chunk_tx.try_send(converted);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::F64 => device.build_input_stream(
            config,
            move |data: &[f64], _| {
                if !data.is_empty() {
                    let converted: Vec<f32> = data.iter().map(|&s| s as f32).collect();
                    let _ = chunk_tx.try_send(converted);
                }
            },
            err_fn,
            None,
        ),
        other => {
            return Err(AudioError::UnsupportedConfig(format!(
                "unsupported cpal sample format: {other:?}"
            )));
        }
    };

    stream_res.map_err(|e| AudioError::StreamBuild(e.to_string()))
}

#[inline]
fn whisper_mode_to_u8(mode: WhisperMode) -> u8 {
    match mode {
        WhisperMode::Off => 0,
        WhisperMode::Auto => 1,
        WhisperMode::Boost => 2,
    }
}

#[inline]
fn whisper_mode_from_u8(v: u8) -> WhisperMode {
    match v {
        0 => WhisperMode::Off,
        2 => WhisperMode::Boost,
        _ => WhisperMode::Auto,
    }
}

/// Realtime 16-band speech-tuned Goertzel spectrum & RMS/VAD level analyzer.
///
/// Emits [`AudioLevelFrame`] at ~40 Hz (every 25 ms = 400 samples at 16 kHz) with
/// whisper-aware high-pass filtering, floor sensitivity, and HUD dB range scaling.
pub struct LevelAnalyzer {
    sample_rate: u32,
    hop_samples: usize,
    whisper_mode: WhisperMode,
    hpf: BiquadHighPass,
    window: [f32; Self::WIN_LEN],
    hann: [f32; Self::WIN_LEN],
    goertzel_coeff: [f32; 16],
    smoothed_bands: [f32; 16],
    since_last_emit: usize,
    total_samples: u64,
    noise_floor: f32,
    hangover_frames: u8,
}

impl LevelAnalyzer {
    const WIN_LEN: usize = 512;

    /// 16 logarithmically-spaced voice center frequencies (Hz) spanning 90 Hz .. 6800 Hz.
    const BAND_FREQS_HZ: [f32; 16] = [
        90.0, 125.0, 175.0, 240.0, 330.0, 450.0, 620.0, 850.0, 1150.0, 1550.0, 2100.0, 2800.0,
        3650.0, 4650.0, 5700.0, 6800.0,
    ];

    /// Creates a new `LevelAnalyzer` defaulting to [`WhisperMode::Auto`].
    pub fn new(sample_rate: u32) -> Self {
        Self::with_whisper_mode(sample_rate, WhisperMode::Auto)
    }

    /// Creates a new `LevelAnalyzer` configured with an explicit [`WhisperMode`].
    pub fn with_whisper_mode(sample_rate: u32, whisper_mode: WhisperMode) -> Self {
        let sr = sample_rate.max(1);
        // 25 ms hop => 40 Hz emission rate (right in the middle of 30..60 Hz).
        let hop_samples = ((sr as usize) * 25 / 1000).max(1);

        let mut hann = [0.0f32; Self::WIN_LEN];
        for (i, w) in hann.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * (i as f32) / ((Self::WIN_LEN - 1) as f32)).cos());
        }

        let mut goertzel_coeff = [0.0f32; 16];
        for (idx, &freq) in Self::BAND_FREQS_HZ.iter().enumerate() {
            let omega = 2.0 * PI * (freq.min(0.47 * sr as f32) / (sr as f32));
            goertzel_coeff[idx] = 2.0 * omega.cos();
        }

        let (_, initial_floor, _, _) = Self::mode_thresholds(whisper_mode);

        Self {
            sample_rate: sr,
            hop_samples,
            whisper_mode,
            // Lightweight 2nd-order Butterworth 90 Hz HPF kills DC & sub-bass chassis rumble
            // so whisper RMS/HUD metering reacts to voice rather than low-frequency vibrations.
            hpf: BiquadHighPass::new(sr, 90.0, std::f64::consts::FRAC_1_SQRT_2),
            window: [0.0; Self::WIN_LEN],
            hann,
            goertzel_coeff,
            smoothed_bands: [0.0; 16],
            since_last_emit: 0,
            total_samples: 0,
            noise_floor: initial_floor,
            hangover_frames: 0,
        }
    }

    /// Returns the active [`WhisperMode`].
    pub fn whisper_mode(&self) -> WhisperMode {
        self.whisper_mode
    }

    /// Updates the active [`WhisperMode`] and re-clamps the adaptive noise floor immediately.
    pub fn set_whisper_mode(&mut self, mode: WhisperMode) {
        self.whisper_mode = mode;
        let (_, _, nf_min, nf_max) = Self::mode_thresholds(mode);
        self.noise_floor = self.noise_floor.clamp(nf_min, nf_max);
    }

    /// Returns `(speech_min_floor, initial_noise_floor, nf_min_clamp, nf_max_clamp)`.
    fn mode_thresholds(mode: WhisperMode) -> (f32, f32, f32, f32) {
        match mode {
            WhisperMode::Off => (0.011, 0.004, 0.001, 0.05),
            WhisperMode::Auto => (0.004, 0.0014, 0.0003, 0.02),
            WhisperMode::Boost => (0.0018, 0.0006, 0.00015, 0.01),
        }
    }

    pub fn push_samples<F>(&mut self, samples: &[f32], mut emit: F)
    where
        F: FnMut(AudioLevelFrame),
    {
        let mut cursor = 0;
        while cursor < samples.len() {
            let needed = self.hop_samples - self.since_last_emit;
            let take = needed.min(samples.len() - cursor);
            let slice = &samples[cursor..cursor + take];

            self.push_into_window(slice);
            self.since_last_emit += take;
            self.total_samples += take as u64;
            cursor += take;

            if self.since_last_emit >= self.hop_samples {
                self.since_last_emit = 0;
                emit(self.compute_frame());
            }
        }
    }

    fn push_into_window(&mut self, slice: &[f32]) {
        let len = slice.len();
        let use_hpf = self.whisper_mode != WhisperMode::Off;

        if len >= Self::WIN_LEN {
            // Keep HPF state continuous across skipped prefix samples when a large block arrives.
            if use_hpf {
                for &s in &slice[..len - Self::WIN_LEN] {
                    let clean = if s.is_finite() { s as f64 } else { 0.0 };
                    let _ = self.hpf.process(clean);
                }
            }
            for (dst, &s) in self
                .window
                .iter_mut()
                .zip(slice[len - Self::WIN_LEN..].iter())
            {
                let clean = if s.is_finite() { s } else { 0.0 };
                *dst = if use_hpf {
                    self.hpf.process(clean as f64) as f32
                } else {
                    clean
                };
            }
        } else {
            self.window.copy_within(len..Self::WIN_LEN, 0);
            for (dst, &s) in self.window[Self::WIN_LEN - len..].iter_mut().zip(slice.iter()) {
                let clean = if s.is_finite() { s } else { 0.0 };
                *dst = if use_hpf {
                    self.hpf.process(clean as f64) as f32
                } else {
                    clean
                };
            }
        }
    }

    fn compute_frame(&mut self) -> AudioLevelFrame {
        // Compute RMS & peak over the newest hop inside the analysis window.
        let hop_start = Self::WIN_LEN.saturating_sub(self.hop_samples);
        let recent = &self.window[hop_start..];
        let mut sum_sq = 0.0f32;
        let mut peak = 0.0f32;
        for &s in recent {
            let clean = if s.is_finite() { s } else { 0.0 };
            sum_sq += clean * clean;
            let a = clean.abs();
            if a > peak {
                peak = a;
            }
        }
        let rms = (sum_sq / (recent.len().max(1) as f32)).sqrt().min(1.0);
        let peak = peak.min(1.0);

        // Adaptive speech activity gate with 200 ms hangover (8 frames @ 40 Hz).
        // Freeze upward noise-floor adaptation during active speech or hangover so quiet
        // whispers are never swallowed by a rising floor!
        let (min_floor, _, nf_min, nf_max) = Self::mode_thresholds(self.whisper_mode);
        let mult = match self.whisper_mode {
            WhisperMode::Off => 2.5,
            WhisperMode::Auto => 2.2,
            WhisperMode::Boost => 1.8,
        };
        let threshold = (self.noise_floor * mult).max(min_floor);
        let raw_speech = rms >= threshold;
        if raw_speech {
            self.hangover_frames = 8;
        } else if self.hangover_frames > 0 {
            self.hangover_frames -= 1;
            // During hangover, only allow noise floor to track downward.
            if rms < self.noise_floor {
                self.noise_floor =
                    (self.noise_floor * 0.90 + rms * 0.10).clamp(nf_min, nf_max);
            }
        } else {
            // Outside active speech & hangover: track ambient room floor smoothly.
            let up_alpha = match self.whisper_mode {
                WhisperMode::Off => 0.03,
                WhisperMode::Auto => 0.012,
                WhisperMode::Boost => 0.008,
            };
            let alpha = if rms < self.noise_floor { 0.15 } else { up_alpha };
            self.noise_floor =
                (self.noise_floor * (1.0 - alpha) + rms * alpha).clamp(nf_min, nf_max);
        }
        let is_speech = raw_speech || self.hangover_frames > 0;

        // Compute 16-band Hann-windowed Goertzel magnitudes.
        let mut windowed = [0.0f32; Self::WIN_LEN];
        for ((dst, &s), &w) in windowed
            .iter_mut()
            .zip(self.window.iter())
            .zip(self.hann.iter())
        {
            *dst = if s.is_finite() { s * w } else { 0.0 };
        }

        // Whisper-aware perceptual HUD dB floor so amber LED bars animate vividly even at -45 dBFS.
        let (floor_db, span_db) = match self.whisper_mode {
            WhisperMode::Off => (-52.0f32, 48.0f32),
            WhisperMode::Auto => (-60.0f32, 52.0f32),
            WhisperMode::Boost => (-68.0f32, 54.0f32),
        };

        let norm = 2.0 / (Self::WIN_LEN as f32 * 0.5); // Compensate for Hann window coherent gain (0.5).
        for band in 0..16 {
            let coeff = self.goertzel_coeff[band];
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for &x in &windowed {
                let s0 = x + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
            let amp = power.sqrt() * norm;
            let db = 20.0 * (amp + 1e-6).log10();
            let target = ((db - floor_db) / span_db).clamp(0.0, 1.0);

            let prev = self.smoothed_bands[band];
            let alpha = if target > prev { 0.65 } else { 0.28 };
            self.smoothed_bands[band] = prev + (target - prev) * alpha;
        }

        let elapsed_ms = (self.total_samples * 1000) / (self.sample_rate as u64);
        AudioLevelFrame {
            rms,
            peak,
            bands: self.smoothed_bands,
            is_speech,
            elapsed_ms,
        }
    }
}
