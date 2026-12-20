//! Native macOS AirPods 48 kHz High Stereo (`btfo=1`) + `<100 ms` Instant Mic (`InputKeeper`).
//!
//! Architecture, CoreAudio `BTAudioHALPlugin` selectors (`shsp`/`shal`/`avcp`/`btfo`),
//! busy-output 24 kHz Low Stereo recovery, centered volume handoffs, and zero-stream
//! `InputKeeper` technique are adapted from **Airband** (<https://tangled.org/kaeden.codes/airband>),
//! MIT License, Copyright (c) 2026 Kaeden Murphy.
//!
//! Key guarantees:
//! - Non-blocking public API: all CoreAudio transitions run serially on one background worker.
//! - Coexistence with external `Airband.app` (or any externally engaged 48 kHz SCO session):
//!   enters [`AirpodsHfpStatus::AdoptedExternal`] and NEVER fights `btfo` or releases it on exit.
//! - Zero-stream `InputKeeper` holds the paired AirPods mic transport warm for `<100 ms`
//!   dictation startup without recording audio or lighting the macOS orange mic indicator.
//! - Idle auto-pause returns AirPods to A2DP after `idle_timeout_secs` (default 10 min) of
//!   inactivity and wakes immediately on [`AirpodsHighStereoController::note_dictation_activity`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Sender, select, unbounded};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 600;
const HIGH_STEREO_MIN_RATE_HZ: f64 = 44_100.0;

const fn default_idle_timeout_secs() -> u64 {
    DEFAULT_IDLE_TIMEOUT_SECS
}

const fn fourcc(bytes: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*bytes)
}

/// CoreAudio / `BTAudioHALPlugin` Bluetooth audio profile FourCC values (`'avcp'`).
pub(crate) const PROFILE_A2DP: u32 = fourcc(b"tacl"); // 0x7461_636C
pub(crate) const PROFILE_SCO: u32 = fourcc(b"tsco"); // 0x7473_636F
pub(crate) const PROFILE_LE_AUDIO: u32 = fourcc(b"tlea"); // 0x746C_6561
pub(crate) const PROFILE_LE_CONNECTED: u32 = fourcc(b"leca"); // 0x6C65_6361
pub(crate) const PROFILE_ROUTED_ELSEWHERE: u32 = fourcc(b"hnet"); // 0x686E_6574

const SCOPE_INPUT: u32 = fourcc(b"inpt");
const SCOPE_OUTPUT: u32 = fourcc(b"outp");
const TRANSPORT_BLUETOOTH: u32 = fourcc(b"blue");
const TRANSPORT_BLUETOOTH_LE: u32 = fourcc(b"blea");

const FORMAT_A2DP: u32 = 0;
const FORMAT_STEREO_HFP: u32 = 1;

/// Operating mode for native AirPods 48 kHz High Stereo & Instant Mic management.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AirpodsHfpMode {
    /// Disabled — never modifies Bluetooth audio format or attaches an `InputKeeper`.
    Off,
    /// Engage 48 kHz Stereo HFP (`btfo=1`) AND hold the paired mic warm via zero-stream `IOProc`.
    #[default]
    HighStereoInstantMic,
    /// Engage 48 kHz Stereo HFP (`btfo=1`) without holding an `InputKeeper` `IOProc`.
    HighStereoOnly,
}

/// Configuration for [`AirpodsHighStereoController`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AirpodsHfpConfig {
    #[serde(default)]
    pub mode: AirpodsHfpMode,
    /// Seconds of dictation inactivity before cleanly releasing back to A2DP (default 600 = 10 min).
    /// Set to `0` to disable idle auto-pause.
    #[serde(default = "default_idle_timeout_secs")]
    pub idle_timeout_secs: u64,
}

impl Default for AirpodsHfpConfig {
    fn default() -> Self {
        Self {
            mode: AirpodsHfpMode::HighStereoInstantMic,
            idle_timeout_secs: DEFAULT_IDLE_TIMEOUT_SECS,
        }
    }
}

/// Discovery & telemetry snapshot of a connected Bluetooth headset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AirpodsHeadsetInfo {
    pub name: String,
    pub output_device_id: u32,
    pub input_device_id: Option<u32>,
    pub stereo_hfp_supported: bool,
    pub stereo_hfp_allowed: Option<bool>,
    pub nominal_sample_rate: f64,
    /// Human-readable active profile (`"A2DP"`, `"Stereo HFP"`, `"Routed Elsewhere"`, ...).
    pub profile: String,
    pub is_high_stereo_48k: bool,
    pub is_blocked_by_hid: bool,
}

/// Live state reported by [`AirpodsHighStereoController::status`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum AirpodsHfpStatus {
    Off,
    NoSupportedHeadset,
    /// External `Airband.app` or an already-active 48 kHz SCO session owns the headset —
    /// we adopt it passively and NEVER fight `btfo` or release it on exit.
    AdoptedExternal {
        headset: AirpodsHeadsetInfo,
    },
    Switching {
        headset: AirpodsHeadsetInfo,
    },
    ActiveHighStereo48k {
        headset: AirpodsHeadsetInfo,
        instant_mic_holding: bool,
    },
    ActiveLowStereo {
        headset: AirpodsHeadsetInfo,
        sample_rate: f64,
    },
    WaitingForAudioPause {
        headset: AirpodsHeadsetInfo,
    },
    BlockedByBluetoothHid {
        headset: AirpodsHeadsetInfo,
    },
    RoutedElsewhere {
        headset: AirpodsHeadsetInfo,
    },
    Error(String),
}

/// Internal hardware abstraction so production CoreAudio FFI and deterministic mock tests
/// drive the exact same transition engine.
trait BluetoothHfpBackend: Send + Sync {
    fn all_devices(&self) -> Vec<u32>;
    fn default_output_device_id(&self) -> u32;
    fn is_alive(&self, device_id: u32) -> bool;
    fn is_running_somewhere(&self, device_id: u32) -> bool;
    fn transport_type(&self, device_id: u32) -> Option<u32>;
    fn device_name(&self, device_id: u32) -> Option<String>;
    fn device_uid(&self, device_id: u32) -> Option<String>;
    fn nominal_sample_rate(&self, device_id: u32) -> f64;
    fn stream_count(&self, device_id: u32, scope: u32) -> usize;
    fn related_devices(&self, device_id: u32) -> Vec<u32>;
    fn stereo_hfp_supported(&self, device_id: u32) -> bool;
    fn stereo_hfp_allowed(&self, device_id: u32) -> Option<bool>;
    fn is_format_settable(&self, device_id: u32) -> bool;
    fn current_audio_profile(&self, device_id: u32) -> Option<u32>;
    fn set_bluetooth_format(&self, device_id: u32, format: u32) -> i32;

    fn has_settable_volume(&self, device_id: u32, element: u32) -> bool;
    fn get_channel_volume(&self, device_id: u32, element: u32) -> Option<f32>;
    fn set_channel_volume(&self, device_id: u32, element: u32, volume: f32) -> i32;
    fn get_virtual_main_volume(&self, device_id: u32) -> Option<f32>;
    fn set_virtual_main_volume(&self, device_id: u32, volume: f32) -> i32;

    fn is_external_airband_running(&self) -> bool;
}

/// Abstraction for the zero-stream `IOProc` input keeper.
trait InputKeeperBackend: Send + Sync {
    fn start_holding(&self, input_device_id: u32) -> bool;
    fn stop_holding(&self);
    fn held_device_id(&self) -> Option<u32>;
}

/// Timing knobs matching Airband's proven macOS `BTAudioHALPlugin` race-avoidance delays.
#[derive(Debug, Clone)]
struct EngineTiming {
    input_idle_poll: Duration,
    input_idle_timeout: Duration,
    post_input_idle_settle: Duration,
    a2dp_poll: Duration,
    a2dp_wait_timeout: Duration,
    sco_poll: Duration,
    sco_wait_timeout: Duration,
    post_sco_settle: Duration,
    volume_reassert_delays: [Duration; 3],
    monitor_idle_tick: Duration,
    monitor_fast_tick: Duration,
}

impl Default for EngineTiming {
    fn default() -> Self {
        Self {
            input_idle_poll: Duration::from_millis(20),
            input_idle_timeout: Duration::from_millis(300),
            post_input_idle_settle: Duration::from_millis(60),
            a2dp_poll: Duration::from_millis(20),
            a2dp_wait_timeout: Duration::from_millis(1000),
            sco_poll: Duration::from_millis(25),
            sco_wait_timeout: Duration::from_millis(1500),
            post_sco_settle: Duration::from_millis(60),
            volume_reassert_delays: [
                Duration::from_millis(250),
                Duration::from_millis(600),
                Duration::from_millis(950),
            ],
            monitor_idle_tick: Duration::from_millis(2000),
            monitor_fast_tick: Duration::from_millis(250),
        }
    }
}

#[derive(Debug, Clone)]
struct DiscoveredHeadset {
    info: AirpodsHeadsetInfo,
    uid: String,
    format_settable: bool,
    profile_raw: Option<u32>,
    is_output_running: bool,
    is_default_output: bool,
}

impl DiscoveredHeadset {
    fn can_use_stereo_hfp(&self) -> bool {
        self.info.stereo_hfp_supported && self.format_settable && !self.info.is_blocked_by_hid
    }

    fn discovery_rank(&self) -> u8 {
        if self.can_use_stereo_hfp() {
            0
        } else if self.info.is_blocked_by_hid {
            1
        } else {
            2
        }
    }
}

enum WorkerCmd {
    SetConfig(AirpodsHfpConfig),
    NoteActivity,
    EngageNow,
    Shutdown(Sender<()>),
    #[cfg(test)]
    SyncBarrier(Sender<()>),
}

struct PendingVolumeRestore {
    output_device_id: u32,
    target_volume: f32,
    started_at: Instant,
    next_idx: usize,
    user_took_over: bool,
}

/// Non-blocking, panic-safe controller for AirPods 48 kHz High Stereo & Instant Mic (`Send + Sync`).
///
/// Automatically releases any `btfo = 1` session we engaged on [`Drop`] (or explicit
/// [`AirpodsHighStereoController::shutdown_sync`]), while never interfering with external
/// `Airband.app` sessions.
pub struct AirpodsHighStereoController {
    shared_status: Arc<RwLock<AirpodsHfpStatus>>,
    backend: Arc<dyn BluetoothHfpBackend>,
    cmd_tx: Sender<WorkerCmd>,
    shutdown_done: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for AirpodsHighStereoController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AirpodsHighStereoController")
            .field("status", &self.status())
            .finish()
    }
}

impl AirpodsHighStereoController {
    /// Creates and starts the controller with its background serial transition worker.
    pub fn new(config: AirpodsHfpConfig) -> Self {
        #[cfg(target_os = "macos")]
        let (backend, keeper): (Arc<dyn BluetoothHfpBackend>, Arc<dyn InputKeeperBackend>) = (
            Arc::new(macos::CoreAudioBluetoothBackend),
            Arc::new(macos::CoreAudioInputKeeper::new()),
        );
        #[cfg(not(target_os = "macos"))]
        let (backend, keeper): (Arc<dyn BluetoothHfpBackend>, Arc<dyn InputKeeperBackend>) = (
            Arc::new(NoopBluetoothBackend),
            Arc::new(NoopInputKeeper),
        );

        Self::with_backends(config, backend, keeper, EngineTiming::default())
    }

    fn with_backends(
        config: AirpodsHfpConfig,
        backend: Arc<dyn BluetoothHfpBackend>,
        keeper: Arc<dyn InputKeeperBackend>,
        timing: EngineTiming,
    ) -> Self {
        let initial_status = if config.mode == AirpodsHfpMode::Off {
            AirpodsHfpStatus::Off
        } else {
            AirpodsHfpStatus::NoSupportedHeadset
        };
        let shared_status = Arc::new(RwLock::new(initial_status));
        let (cmd_tx, cmd_rx) = unbounded::<WorkerCmd>();
        let shutdown_done = Arc::new(AtomicBool::new(false));

        let worker_status = Arc::clone(&shared_status);
        let worker_backend = Arc::clone(&backend);

        let handle = thread::Builder::new()
            .name("codictate-airpods-hfp".to_string())
            .spawn(move || {
                let mut engine = TransitionWorker::new(
                    config,
                    worker_backend,
                    keeper,
                    worker_status,
                    timing,
                );
                engine.run(cmd_rx);
            })
            .ok();

        if handle.is_none() {
            warn!("Failed to spawn codictate-airpods-hfp worker thread");
            *shared_status.write() =
                AirpodsHfpStatus::Error("failed to spawn AirPods HFP worker thread".into());
        }

        Self {
            shared_status,
            backend,
            cmd_tx,
            shutdown_done,
            worker: Mutex::new(handle),
        }
    }

    /// Updates mode / idle timeout asynchronously on the serial worker thread.
    pub fn set_config(&self, config: AirpodsHfpConfig) {
        let _ = self.cmd_tx.send(WorkerCmd::SetConfig(config));
    }

    /// Returns a lock-free snapshot of the latest AirPods High Stereo status.
    pub fn status(&self) -> AirpodsHfpStatus {
        self.shared_status.read().clone()
    }

    /// Discovers currently connected Bluetooth headsets with Stereo HFP capability metadata.
    pub fn discover_headsets(&self) -> Vec<AirpodsHeadsetInfo> {
        discover_headsets_internal(self.backend.as_ref())
            .into_iter()
            .map(|h| h.info)
            .collect()
    }

    /// Marks active dictation usage, resetting the idle auto-pause timer and immediately
    /// re-engaging High Stereo if previously idle-paused back to A2DP.
    pub fn note_dictation_activity(&self) {
        let _ = self.cmd_tx.send(WorkerCmd::NoteActivity);
    }

    /// Requests an immediate evaluation / engage attempt on the background serial worker.
    pub fn engage_now(&self) {
        let _ = self.cmd_tx.send(WorkerCmd::EngageNow);
    }

    /// Synchronously stops `InputKeeper`, drains input IO, and releases `btfo = 0` (only if
    /// WE engaged it — never touching `AdoptedExternal` sessions). Safe to call on app exit.
    pub fn shutdown_sync(&self) {
        if self.shutdown_done.swap(true, Ordering::AcqRel) {
            return;
        }
        let (ack_tx, ack_rx) = crossbeam_channel::bounded::<()>(1);
        if self.cmd_tx.send(WorkerCmd::Shutdown(ack_tx)).is_ok() {
            let _ = ack_rx.recv_timeout(Duration::from_secs(3));
        }
        if let Some(handle) = self.worker.lock().take() {
            let _ = handle.join();
        }
    }

    #[cfg(test)]
    fn wait_until_idle_for_test(&self) {
        let (tx, rx) = crossbeam_channel::bounded::<()>(1);
        if self.cmd_tx.send(WorkerCmd::SyncBarrier(tx)).is_ok() {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        }
    }
}

impl Drop for AirpodsHighStereoController {
    fn drop(&mut self) {
        self.shutdown_sync();
    }
}

/// Worker-confined serial transition engine.
struct TransitionWorker {
    config: AirpodsHfpConfig,
    backend: Arc<dyn BluetoothHfpBackend>,
    keeper: Arc<dyn InputKeeperBackend>,
    shared_status: Arc<RwLock<AirpodsHfpStatus>>,
    timing: EngineTiming,

    /// Output device ID to which WE sent `btfo = 1` and have not yet released.
    engaged_output_id: Option<u32>,
    engaged_input_id: Option<u32>,
    engaged_uid: Option<String>,
    /// Saved A2DP volume prior to `btfo = 1` (restored across SCO settle and exit).
    saved_a2dp_volume: Option<f32>,
    /// Settled SCO volume snapshot (to preserve manual user volume changes on exit).
    settled_sco_volume: Option<f32>,
    /// Pending re-assert schedule across `bluetoothd`'s settle window (+250/+600/+950 ms).
    pending_volume_restore: Option<PendingVolumeRestore>,

    /// Headset UIDs that landed in 24 kHz Low Stereo when engaged during active playback;
    /// remembered for the session so we wait for a brief playback pause before `btfo = 1`.
    requires_idle_for_48k: HashSet<String>,
    /// Output device whose `btfo = 0` release was interrupted by `'hnet'` handoff.
    interrupted_releases: HashSet<u32>,
    /// Headset output device passively adopted because Airband.app or existing 48 kHz SCO owns it.
    adopted_external_output: Option<u32>,

    last_activity: Instant,
    idle_paused: bool,
}

impl TransitionWorker {
    fn new(
        config: AirpodsHfpConfig,
        backend: Arc<dyn BluetoothHfpBackend>,
        keeper: Arc<dyn InputKeeperBackend>,
        shared_status: Arc<RwLock<AirpodsHfpStatus>>,
        timing: EngineTiming,
    ) -> Self {
        Self {
            config,
            backend,
            keeper,
            shared_status,
            timing,
            engaged_output_id: None,
            engaged_input_id: None,
            engaged_uid: None,
            saved_a2dp_volume: None,
            settled_sco_volume: None,
            pending_volume_restore: None,
            requires_idle_for_48k: HashSet::new(),
            interrupted_releases: HashSet::new(),
            adopted_external_output: None,
            last_activity: Instant::now(),
            idle_paused: false,
        }
    }

    fn set_status(&self, status: AirpodsHfpStatus) {
        *self.shared_status.write() = status;
    }

    fn run(&mut self, cmd_rx: crossbeam_channel::Receiver<WorkerCmd>) {
        // Initial evaluation right after thread start (non-blocking for constructor caller!).
        if self.config.mode != AirpodsHfpMode::Off {
            self.reconcile(false);
        } else {
            self.set_status(AirpodsHfpStatus::Off);
        }

        loop {
            let next_wait = self.next_wakeup_delay();
            let timer = crossbeam_channel::after(next_wait);

            select! {
                recv(cmd_rx) -> msg => {
                    match msg {
                        Ok(WorkerCmd::SetConfig(new_cfg)) => {
                            self.handle_set_config(new_cfg);
                        }
                        Ok(WorkerCmd::NoteActivity) => {
                            self.last_activity = Instant::now();
                            let was_paused = self.idle_paused;
                            self.idle_paused = false;
                            if self.config.mode != AirpodsHfpMode::Off && (was_paused || self.engaged_output_id.is_none()) {
                                self.reconcile(false);
                            }
                        }
                        Ok(WorkerCmd::EngageNow) => {
                            self.last_activity = Instant::now();
                            self.idle_paused = false;
                            if self.config.mode != AirpodsHfpMode::Off {
                                self.reconcile(true);
                            }
                        }
                        Ok(WorkerCmd::Shutdown(ack)) => {
                            self.perform_shutdown();
                            let _ = ack.send(());
                            return;
                        }
                        #[cfg(test)]
                        Ok(WorkerCmd::SyncBarrier(ack)) => {
                            // Process any due volume re-asserts before acknowledging barrier.
                            self.process_pending_volume_restore();
                            let _ = ack.send(());
                        }
                        Err(_) => {
                            self.perform_shutdown();
                            return;
                        }
                    }
                }
                recv(timer) -> _ => {
                    self.process_pending_volume_restore();
                    if self.config.mode != AirpodsHfpMode::Off {
                        self.reconcile(false);
                    }
                }
            }
        }
    }

    fn next_wakeup_delay(&self) -> Duration {
        let mut delay = match *self.shared_status.read() {
            AirpodsHfpStatus::WaitingForAudioPause { .. }
            | AirpodsHfpStatus::ActiveLowStereo { .. }
            | AirpodsHfpStatus::Switching { .. } => self.timing.monitor_fast_tick,
            _ => self.timing.monitor_idle_tick,
        };

        if let Some(pending) = &self.pending_volume_restore
            && pending.next_idx < self.timing.volume_reassert_delays.len()
        {
            let target_time =
                pending.started_at + self.timing.volume_reassert_delays[pending.next_idx];
            let until = target_time.saturating_duration_since(Instant::now());
            delay = delay.min(until);
        }

        delay
    }

    fn handle_set_config(&mut self, new_cfg: AirpodsHfpConfig) {
        let old_mode = self.config.mode;
        self.config = new_cfg;

        if self.config.mode == AirpodsHfpMode::Off {
            self.idle_paused = false;
            self.release_if_engaged("mode set to Off", true);
            self.adopted_external_output = None;
            self.set_status(AirpodsHfpStatus::Off);
            return;
        }

        // Switching between HighStereoInstantMic and HighStereoOnly while already engaged:
        // toggle InputKeeper in-place without tearing down btfo=1!
        if old_mode != self.config.mode
            && let Some(out_id) = self.engaged_output_id
            && self.backend.is_alive(out_id)
            && self.backend.current_audio_profile(out_id) == Some(PROFILE_SCO)
        {
            match self.config.mode {
                AirpodsHfpMode::HighStereoOnly => {
                    self.keeper.stop_holding();
                }
                AirpodsHfpMode::HighStereoInstantMic => {
                    if let Some(in_id) = self.engaged_input_id {
                        self.keeper.start_holding(in_id);
                    }
                }
                AirpodsHfpMode::Off => {}
            }
            self.refresh_engaged_status(out_id);
            return;
        }

        self.last_activity = Instant::now();
        self.idle_paused = false;
        self.reconcile(false);
    }

    fn perform_shutdown(&mut self) {
        // NEVER release if AdoptedExternal — only release sessions WE engaged!
        self.release_if_engaged("controller shutting down", true);
        self.adopted_external_output = None;
        self.set_status(AirpodsHfpStatus::Off);
    }

    /// Core state-machine reconciliation pass.
    fn reconcile(&mut self, force_retry: bool) {
        if self.config.mode == AirpodsHfpMode::Off {
            self.set_status(AirpodsHfpStatus::Off);
            return;
        }

        // Idle timeout check: cleanly release back to A2DP after `idle_timeout_secs` of inactivity
        // to protect AirPods Pro 3 battery.
        if self.config.idle_timeout_secs > 0
            && self.engaged_output_id.is_some()
            && self.last_activity.elapsed() >= Duration::from_secs(self.config.idle_timeout_secs)
        {
            info!(
                idle_secs = self.config.idle_timeout_secs,
                "AirPods High Stereo idle timeout reached; pausing back to A2DP"
            );
            self.release_if_engaged("idle timeout", true);
            self.idle_paused = true;
            self.set_status(AirpodsHfpStatus::Off);
            return;
        }

        if self.idle_paused {
            return;
        }

        let headsets = discover_headsets_internal(self.backend.as_ref());
        let candidate = headsets
            .into_iter()
            .find(|h| h.info.stereo_hfp_supported);

        let Some(headset) = candidate else {
            // Supported headset disconnected: forget our bookkeeping without touching dead btfo.
            if let Some(old_out) = self.engaged_output_id.take() {
                self.interrupted_releases.remove(&old_out);
                self.engaged_input_id = None;
                self.engaged_uid = None;
                self.pending_volume_restore = None;
                self.keeper.stop_holding();
            }
            self.adopted_external_output = None;
            self.set_status(AirpodsHfpStatus::NoSupportedHeadset);
            return;
        };

        let out_id = headset.info.output_device_id;

        // If our previously engaged device changed (e.g. second pair of AirPods became default),
        // cleanly release the old one first.
        if let Some(prev_out) = self.engaged_output_id
            && prev_out != out_id
        {
            self.release_if_engaged("headset changed", true);
        }

        // Coexistence check 1: External Airband.app is running -> adopt passively, never fight!
        if self.backend.is_external_airband_running() {
            if self.engaged_output_id.is_some() {
                // Stop our InputKeeper so Airband owns the headset cleanly without fighting btfo.
                self.keeper.stop_holding();
                self.engaged_output_id = None;
                self.engaged_input_id = None;
                self.engaged_uid = None;
                self.pending_volume_restore = None;
            }
            self.adopted_external_output = Some(out_id);
            self.set_status(AirpodsHfpStatus::AdoptedExternal {
                headset: headset.info,
            });
            return;
        }

        // Coexistence check 2: Headset is already in 48 kHz SCO when WE did not engage it ->
        // adopt passively and NEVER write btfo=0 on exit!
        if self.engaged_output_id.is_none() && headset.info.is_high_stereo_48k {
            debug!(
                output_id = out_id,
                rate = headset.info.nominal_sample_rate,
                "Adopting existing external 48 kHz Stereo HFP session"
            );
            self.adopted_external_output = Some(out_id);
            self.set_status(AirpodsHfpStatus::AdoptedExternal {
                headset: headset.info,
            });
            return;
        }

        // If we were passively adopting an external 48 kHz session and it dropped back to A2DP,
        // clear adoption so we can take over cleanly.
        if self.adopted_external_output == Some(out_id) && !headset.info.is_high_stereo_48k {
            self.adopted_external_output = None;
        }

        // Check Bluetooth HID blocking (`shal == 0`).
        if headset.info.is_blocked_by_hid {
            if self.engaged_output_id == Some(out_id) {
                self.release_if_engaged("blocked by Bluetooth HID (shal=0)", true);
            }
            self.set_status(AirpodsHfpStatus::BlockedByBluetoothHid {
                headset: headset.info,
            });
            return;
        }

        // Check `'hnet'` handoff to another Apple device (e.g. iPhone).
        if headset.profile_raw == Some(PROFILE_ROUTED_ELSEWHERE) {
            if self.engaged_output_id == Some(out_id) {
                self.interrupted_releases.insert(out_id);
                self.keeper.stop_holding();
                self.pending_volume_restore = None;
            }
            self.set_status(AirpodsHfpStatus::RoutedElsewhere {
                headset: headset.info,
            });
            return;
        }

        if !headset.format_settable {
            self.set_status(AirpodsHfpStatus::Error(
                "Bluetooth audio format property (btfo) is not settable on this headset".into(),
            ));
            return;
        }

        // Already engaged on this headset: check for late-appearing input device, 24 kHz recovery,
        // or external drop back to A2DP.
        if self.engaged_output_id == Some(out_id) {
            self.engaged_input_id = headset.info.input_device_id;

            if headset.profile_raw == Some(PROFILE_SCO) {
                let rate = headset.info.nominal_sample_rate;
                if rate >= HIGH_STEREO_MIN_RATE_HZ {
                    // Late-appearing input device after Bluetooth reconnect: start InputKeeper!
                    let holding = if self.config.mode == AirpodsHfpMode::HighStereoInstantMic {
                        if let Some(in_id) = headset.info.input_device_id {
                            if self.keeper.held_device_id() != Some(in_id) {
                                self.keeper.start_holding(in_id)
                            } else {
                                true
                            }
                        } else {
                            false
                        }
                    } else {
                        if self.keeper.held_device_id().is_some() {
                            self.keeper.stop_holding();
                        }
                        false
                    };
                    self.set_status(AirpodsHfpStatus::ActiveHighStereo48k {
                        headset: headset.info,
                        instant_mic_holding: holding,
                    });
                    return;
                }

                // Landed in or dropped to 24 kHz Low Stereo while engaged:
                // if output is now idle (or force_retry), cycle btfo=0 -> 'tacl' -> btfo=1 to recover 48 kHz!
                if !headset.is_output_running || force_retry {
                    info!(
                        output_id = out_id,
                        rate,
                        "Recovering 48 kHz High Stereo from Low Stereo by cycling btfo"
                    );
                    self.requires_idle_for_48k.insert(headset.uid.clone());
                    self.release_if_engaged("recovering 48 kHz from Low Stereo", true);
                    if !self.backend.is_running_somewhere(out_id) {
                        self.perform_engage(&headset, false);
                    } else {
                        let refreshed = self.refresh_headset_info(out_id, &headset.info);
                        self.set_status(AirpodsHfpStatus::WaitingForAudioPause {
                            headset: refreshed,
                        });
                    }
                } else {
                    self.set_status(AirpodsHfpStatus::ActiveLowStereo {
                        headset: headset.info,
                        sample_rate: rate,
                    });
                }
                return;
            }

            // Profile dropped back to A2DP while we thought we were engaged -> re-engage cleanly.
            self.keeper.stop_holding();
            self.engaged_output_id = None;
            self.pending_volume_restore = None;
        }

        // Not yet engaged -> engage now!
        let allow_busy = !self.requires_idle_for_48k.contains(&headset.uid);
        self.perform_engage(&headset, allow_busy);
    }

    fn perform_engage(&mut self, headset: &DiscoveredHeadset, allow_busy_output: bool) {
        let out_id = headset.info.output_device_id;
        let in_id = headset.info.input_device_id;

        if !self.backend.is_alive(out_id) {
            self.set_status(AirpodsHfpStatus::NoSupportedHeadset);
            return;
        }

        let current_profile = self.backend.current_audio_profile(out_id);
        if current_profile == Some(PROFILE_ROUTED_ELSEWHERE) {
            self.set_status(AirpodsHfpStatus::RoutedElsewhere {
                headset: headset.info.clone(),
            });
            return;
        }
        if current_profile == Some(PROFILE_A2DP) {
            self.interrupted_releases.remove(&out_id);
        }

        // Handle idle low/mono SCO left over after a call or interrupted handoff:
        // cycle btfo=1 -> btfo=0 -> wait 'tacl' so BTAudioHALPlugin doesn't ignore our btfo=1.
        if current_profile == Some(PROFILE_SCO) {
            if self.backend.nominal_sample_rate(out_id) >= HIGH_STEREO_MIN_RATE_HZ {
                self.adopted_external_output = Some(out_id);
                let refreshed = self.refresh_headset_info(out_id, &headset.info);
                self.set_status(AirpodsHfpStatus::AdoptedExternal { headset: refreshed });
                return;
            }
            if let Some(input) = in_id
                && self.backend.is_running_somewhere(input)
            {
                // Another app is actively holding the mic in low/mono SCO; wait until it finishes.
                self.set_status(AirpodsHfpStatus::ActiveLowStereo {
                    headset: headset.info.clone(),
                    sample_rate: self.backend.nominal_sample_rate(out_id),
                });
                return;
            }

            // Idle low/mono SCO: settle briefly and cycle back to A2DP first.
            sleep_nonzero(self.timing.post_input_idle_settle);
            if !self.interrupted_releases.contains(&out_id) {
                let _ = self.backend.set_bluetooth_format(out_id, FORMAT_STEREO_HFP);
            }
            let _ = self.backend.set_bluetooth_format(out_id, FORMAT_A2DP);
            let rel_profile = self.wait_for_a2dp(out_id);
            if rel_profile == Some(PROFILE_ROUTED_ELSEWHERE) {
                let refreshed = self.refresh_headset_info(out_id, &headset.info);
                self.set_status(AirpodsHfpStatus::RoutedElsewhere { headset: refreshed });
                return;
            }
            if rel_profile != Some(PROFILE_A2DP) {
                let refreshed = self.refresh_headset_info(out_id, &headset.info);
                self.set_status(AirpodsHfpStatus::ActiveLowStereo {
                    headset: refreshed,
                    sample_rate: self.backend.nominal_sample_rate(out_id),
                });
                return;
            }
            self.interrupted_releases.remove(&out_id);
        }

        // Busy-output guard: if we already know this headset drops to 24 kHz while output IO runs,
        // wait cleanly for playback to pause instead of churning btfo.
        let output_was_busy = self.backend.is_running_somewhere(out_id);
        if output_was_busy && !allow_busy_output {
            debug!(
                output_id = out_id,
                "Output IO active on headset requiring idle engage; waiting for audio pause"
            );
            let refreshed = self.refresh_headset_info(out_id, &headset.info);
            self.set_status(AirpodsHfpStatus::WaitingForAudioPause { headset: refreshed });
            return;
        }

        self.set_status(AirpodsHfpStatus::Switching {
            headset: headset.info.clone(),
        });

        // Snapshot A2DP volume right before btfo=1 so bluetoothd's cached HFP level cannot jump volume.
        if let Some(vol) = read_output_volume(self.backend.as_ref(), out_id)
            && vol >= 0.02
        {
            self.saved_a2dp_volume = Some(vol);
        }
        self.settled_sco_volume = None;

        let status = self.backend.set_bluetooth_format(out_id, FORMAT_STEREO_HFP);
        if status != 0 {
            warn!(
                output_id = out_id,
                status, "CoreAudio set btfo=1 failed on Bluetooth headset"
            );
            self.set_status(AirpodsHfpStatus::Error(format!(
                "set_bluetooth_format(1) failed with OSStatus {status}"
            )));
            return;
        }

        let btfo_sent_at = Instant::now();
        self.engaged_output_id = Some(out_id);
        self.engaged_input_id = in_id;
        self.engaged_uid = Some(headset.uid.clone());

        // Wait for BTAudioHALPlugin to complete asynchronous 'avcp' -> 'tsco' transition.
        let mut observed_profile = None;
        let reached_sco = poll_until(
            self.timing.sco_poll,
            self.timing.sco_wait_timeout,
            || {
                if !self.backend.is_alive(out_id) {
                    return true;
                }
                observed_profile = self.backend.current_audio_profile(out_id);
                observed_profile == Some(PROFILE_SCO)
                    || observed_profile == Some(PROFILE_ROUTED_ELSEWHERE)
            },
        );

        if !self.backend.is_alive(out_id) {
            self.engaged_output_id = None;
            self.engaged_input_id = None;
            self.engaged_uid = None;
            self.set_status(AirpodsHfpStatus::NoSupportedHeadset);
            return;
        }

        if observed_profile == Some(PROFILE_ROUTED_ELSEWHERE) {
            self.interrupted_releases.insert(out_id);
            let refreshed = self.refresh_headset_info(out_id, &headset.info);
            self.set_status(AirpodsHfpStatus::RoutedElsewhere { headset: refreshed });
            return;
        }

        if !reached_sco {
            warn!(
                output_id = out_id,
                "Headset did not enter 'tsco' within timeout after btfo=1"
            );
            let refreshed = self.refresh_headset_info(out_id, &headset.info);
            self.set_status(AirpodsHfpStatus::Switching { headset: refreshed });
            return;
        }

        // Immediately restore saved A2DP volume centered (L == R) on SCO arrival, and schedule
        // re-asserts across bluetoothd's settle window (+250ms, +600ms, +950ms).
        if let Some(saved_vol) = self.saved_a2dp_volume {
            write_centered_output_volume(
                self.backend.as_ref(),
                out_id,
                saved_vol,
                Some(PROFILE_SCO),
            );
            self.pending_volume_restore = Some(PendingVolumeRestore {
                output_device_id: out_id,
                target_volume: saved_vol,
                started_at: btfo_sent_at,
                next_idx: 0,
                user_took_over: false,
            });
        }

        sleep_nonzero(self.timing.post_sco_settle);

        let sample_rate = self.backend.nominal_sample_rate(out_id);
        let refreshed = self.refresh_headset_info(out_id, &headset.info);

        if sample_rate >= HIGH_STEREO_MIN_RATE_HZ {
            let holding = if self.config.mode == AirpodsHfpMode::HighStereoInstantMic {
                if let Some(input) = in_id {
                    self.keeper.start_holding(input)
                } else {
                    false
                }
            } else {
                false
            };
            info!(
                device = %refreshed.name,
                output_id = out_id,
                sample_rate,
                instant_mic_holding = holding,
                "Engaged AirPods 48 kHz High Stereo"
            );
            self.set_status(AirpodsHfpStatus::ActiveHighStereo48k {
                headset: refreshed,
                instant_mic_holding: holding,
            });
            return;
        }

        // Landed in 24 kHz Low Stereo! If output was busy when we tried btfo=1, remember this
        // headset UID and cycle btfo=0 -> wait 'tacl' -> wait output idle -> btfo=1 for 48 kHz!
        if output_was_busy {
            info!(
                device = %refreshed.name,
                output_id = out_id,
                sample_rate,
                "Busy-output btfo=1 landed in Low Stereo; cycling back to A2DP to recover 48 kHz High Stereo"
            );
            self.requires_idle_for_48k.insert(headset.uid.clone());
            self.release_if_engaged("busy-output 24 kHz Low Stereo fallback", true);

            if !self.backend.is_running_somewhere(out_id) && self.backend.is_alive(out_id) {
                // Output is now idle — immediately retry btfo=1 to lock 48 kHz High Stereo!
                let fresh_headset = DiscoveredHeadset {
                    info: self.refresh_headset_info(out_id, &headset.info),
                    uid: headset.uid.clone(),
                    format_settable: headset.format_settable,
                    profile_raw: self.backend.current_audio_profile(out_id),
                    is_output_running: false,
                    is_default_output: headset.is_default_output,
                };
                self.perform_engage(&fresh_headset, false);
            } else {
                let waiting_info = self.refresh_headset_info(out_id, &headset.info);
                self.set_status(AirpodsHfpStatus::WaitingForAudioPause {
                    headset: waiting_info,
                });
            }
            return;
        }

        // Still Low Stereo even on idle output: report accurately (Instant Mic still optional).
        self.set_status(AirpodsHfpStatus::ActiveLowStereo {
            headset: refreshed,
            sample_rate,
        });
    }

    fn process_pending_volume_restore(&mut self) {
        let Some(mut pending) = self.pending_volume_restore.take() else {
            return;
        };

        if self.engaged_output_id != Some(pending.output_device_id)
            || !self.backend.is_alive(pending.output_device_id)
            || self.backend.current_audio_profile(pending.output_device_id) != Some(PROFILE_SCO)
        {
            return;
        }

        let now = Instant::now();
        while pending.next_idx < self.timing.volume_reassert_delays.len() {
            let due = pending.started_at + self.timing.volume_reassert_delays[pending.next_idx];
            if now < due {
                break;
            }
            pending.next_idx += 1;

            if !pending.user_took_over {
                let left = self.backend.get_channel_volume(pending.output_device_id, 1);
                let right = self.backend.get_channel_volume(pending.output_device_id, 2);
                let cur = read_output_volume(self.backend.as_ref(), pending.output_device_id);

                let drifted_lr = match (left, right) {
                    (Some(l), Some(r)) => (l - r).abs() > 0.005,
                    _ => false,
                };
                let off_target = cur.is_some_and(|v| (v - pending.target_volume).abs() > 0.01);

                if drifted_lr || off_target {
                    // During the settle window (<= 650 ms) or when bluetoothd pushes a stale
                    // near-zero level (<= 0.06), re-assert our saved A2DP volume centered L == R.
                    let in_settle = now.duration_since(pending.started_at)
                        <= self.timing.volume_reassert_delays[1] + Duration::from_millis(50);
                    let looks_stale = cur.is_some_and(|v| v <= 0.06);
                    if in_settle || looks_stale || drifted_lr {
                        write_centered_output_volume(
                            self.backend.as_ref(),
                            pending.output_device_id,
                            pending.target_volume,
                            Some(PROFILE_SCO),
                        );
                    } else {
                        pending.user_took_over = true;
                    }
                }
            }
        }

        if pending.next_idx < self.timing.volume_reassert_delays.len() {
            self.pending_volume_restore = Some(pending);
        } else {
            self.settled_sco_volume =
                read_output_volume(self.backend.as_ref(), pending.output_device_id);
        }
    }

    fn release_if_engaged(&mut self, reason: &str, wait_for_a2dp: bool) {
        self.pending_volume_restore = None;
        let Some(out_id) = self.engaged_output_id.take() else {
            // Never touch btfo if we didn't engage it (e.g. AdoptedExternal)!
            self.keeper.stop_holding();
            return;
        };
        let in_id = self.engaged_input_id.take();
        self.engaged_uid = None;

        let alive = self.backend.is_alive(out_id);
        // Capture any manual user volume change made while in Stereo HFP so we sync it back to A2DP.
        let restore_volume = if alive {
            let cur = read_output_volume(self.backend.as_ref(), out_id);
            match (cur, self.settled_sco_volume) {
                (Some(c), Some(settled)) if (c - settled).abs() > 0.025 && c >= 0.02 => {
                    self.saved_a2dp_volume = Some(c);
                    Some(c)
                }
                _ => self.saved_a2dp_volume,
            }
        } else {
            None
        };

        // 1. Stop & destroy InputKeeper IOProc first.
        self.keeper.stop_holding();

        if !alive {
            return;
        }

        // 2. Drain paired input IO before writing btfo=0 (CRITICAL: BTAudioHALPlugin ignores
        //    btfo=0 while the input shim still reports IsRunningSomewhere == 1!).
        if let Some(input) = in_id {
            let idle = poll_until(
                self.timing.input_idle_poll,
                self.timing.input_idle_timeout,
                || !self.backend.is_running_somewhere(input),
            );
            if !idle {
                debug!(
                    input_id = input,
                    "Input device still running after InputKeeper stop; proceeding with btfo=0"
                );
            }
            sleep_nonzero(self.timing.post_input_idle_settle);
        }

        // 3. Write btfo = 0 to return headset to A2DP ('tacl').
        info!(output_id = out_id, reason, "Releasing AirPods High Stereo (btfo=0)");
        let _ = self.backend.set_bluetooth_format(out_id, FORMAT_A2DP);

        // 4. Wait for 'avcp' -> 'tacl' so subsequent transitions never race.
        if wait_for_a2dp {
            let _ = self.wait_for_a2dp(out_id);
        }

        // 5. Restore centered L == R volume on A2DP.
        if let Some(vol) = restore_volume
            && self.backend.is_alive(out_id)
        {
            write_centered_output_volume(
                self.backend.as_ref(),
                out_id,
                vol,
                Some(PROFILE_A2DP),
            );
        }
    }

    fn wait_for_a2dp(&mut self, out_id: u32) -> Option<u32> {
        let mut profile = None;
        let finished = poll_until(self.timing.a2dp_poll, self.timing.a2dp_wait_timeout, || {
            if !self.backend.is_alive(out_id) {
                return true;
            }
            profile = self.backend.current_audio_profile(out_id);
            profile == Some(PROFILE_A2DP) || profile == Some(PROFILE_ROUTED_ELSEWHERE)
        });
        if profile == Some(PROFILE_ROUTED_ELSEWHERE) {
            self.interrupted_releases.insert(out_id);
        } else if finished {
            self.interrupted_releases.remove(&out_id);
        }
        profile
    }

    fn refresh_engaged_status(&self, out_id: u32) {
        let headsets = discover_headsets_internal(self.backend.as_ref());
        if let Some(h) = headsets
            .into_iter()
            .find(|h| h.info.output_device_id == out_id)
        {
            if h.info.is_high_stereo_48k {
                let holding = self.keeper.held_device_id().is_some();
                self.set_status(AirpodsHfpStatus::ActiveHighStereo48k {
                    headset: h.info,
                    instant_mic_holding: holding,
                });
            } else {
                let rate = h.info.nominal_sample_rate;
                self.set_status(AirpodsHfpStatus::ActiveLowStereo {
                    headset: h.info,
                    sample_rate: rate,
                });
            }
        }
    }

    fn refresh_headset_info(&self, out_id: u32, fallback: &AirpodsHeadsetInfo) -> AirpodsHeadsetInfo {
        let profile_raw = self.backend.current_audio_profile(out_id);
        let rate = self.backend.nominal_sample_rate(out_id);
        let allowed = self.backend.stereo_hfp_allowed(out_id);
        let supported = self.backend.stereo_hfp_supported(out_id);
        AirpodsHeadsetInfo {
            name: self
                .backend
                .device_name(out_id)
                .unwrap_or_else(|| fallback.name.clone()),
            output_device_id: out_id,
            input_device_id: self.engaged_input_id.or(fallback.input_device_id),
            stereo_hfp_supported: supported,
            stereo_hfp_allowed: allowed,
            nominal_sample_rate: rate,
            profile: profile_display_name(profile_raw),
            is_high_stereo_48k: profile_raw == Some(PROFILE_SCO) && rate >= HIGH_STEREO_MIN_RATE_HZ,
            is_blocked_by_hid: supported && allowed == Some(false),
        }
    }
}

fn discover_headsets_internal(backend: &dyn BluetoothHfpBackend) -> Vec<DiscoveredHeadset> {
    let devices = backend.all_devices();
    let default_out = backend.default_output_device_id();

    let mut by_uid: HashMap<String, u32> = HashMap::new();
    let mut input_by_name: HashMap<String, u32> = HashMap::new();
    for &dev in &devices {
        if !backend.is_alive(dev) {
            continue;
        }
        if let Some(uid) = backend.device_uid(dev) {
            by_uid.insert(uid, dev);
        }
        if is_bluetooth_transport(backend.transport_type(dev))
            && backend.stream_count(dev, SCOPE_INPUT) > 0
            && let Some(name) = backend.device_name(dev)
        {
            input_by_name.entry(name).or_insert(dev);
        }
    }

    let mut results = Vec::new();
    for &dev in &devices {
        if !backend.is_alive(dev)
            || !is_bluetooth_transport(backend.transport_type(dev))
            || backend.stream_count(dev, SCOPE_OUTPUT) == 0
        {
            continue;
        }
        let Some(uid) = backend.device_uid(dev) else {
            continue;
        };
        let name = backend
            .device_name(dev)
            .unwrap_or_else(|| "Bluetooth Audio".to_string());
        let input_id = find_paired_input_device(backend, dev, &uid, &name, &by_uid, &input_by_name);

        let supported = backend.stereo_hfp_supported(dev);
        let allowed = backend.stereo_hfp_allowed(dev);
        let format_settable = backend.is_format_settable(dev);
        let profile_raw = backend.current_audio_profile(dev);
        let rate = backend.nominal_sample_rate(dev);
        let is_high_stereo_48k =
            profile_raw == Some(PROFILE_SCO) && rate >= HIGH_STEREO_MIN_RATE_HZ;
        let is_blocked_by_hid = supported && allowed == Some(false);

        results.push(DiscoveredHeadset {
            info: AirpodsHeadsetInfo {
                name,
                output_device_id: dev,
                input_device_id: input_id,
                stereo_hfp_supported: supported,
                stereo_hfp_allowed: allowed,
                nominal_sample_rate: rate,
                profile: profile_display_name(profile_raw),
                is_high_stereo_48k,
                is_blocked_by_hid,
            },
            uid,
            format_settable,
            profile_raw,
            is_output_running: backend.is_running_somewhere(dev),
            is_default_output: dev == default_out,
        });
    }

    results.sort_by(|a, b| {
        a.discovery_rank()
            .cmp(&b.discovery_rank())
            .then_with(|| b.is_default_output.cmp(&a.is_default_output))
            .then_with(|| a.info.name.to_lowercase().cmp(&b.info.name.to_lowercase()))
    });

    results
}

fn find_paired_input_device(
    backend: &dyn BluetoothHfpBackend,
    output_id: u32,
    output_uid: &str,
    output_name: &str,
    by_uid: &HashMap<String, u32>,
    input_by_name: &HashMap<String, u32>,
) -> Option<u32> {
    // 1. Primary: `kAudioDevicePropertyRelatedDevices`
    for related in backend.related_devices(output_id) {
        if related != 0
            && related != output_id
            && is_bluetooth_transport(backend.transport_type(related))
            && backend.stream_count(related, SCOPE_INPUT) > 0
        {
            return Some(related);
        }
    }

    // 2. Fallback: swap ":output" suffix -> ":input" on UID
    if let Some(prefix) = output_uid.strip_suffix(":output") {
        let input_uid = format!("{prefix}:input");
        if let Some(&cand) = by_uid.get(&input_uid)
            && backend.stream_count(cand, SCOPE_INPUT) > 0
        {
            return Some(cand);
        }
    }

    // 3. Fallback: matching Bluetooth device name with input streams
    if let Some(&cand) = input_by_name.get(output_name)
        && cand != output_id
    {
        return Some(cand);
    }

    // 4. Unified Bluetooth device exposing input streams on the same AudioDeviceID
    if backend.stream_count(output_id, SCOPE_INPUT) > 0 {
        return Some(output_id);
    }

    None
}

#[inline]
fn is_bluetooth_transport(transport: Option<u32>) -> bool {
    matches!(transport, Some(TRANSPORT_BLUETOOTH | TRANSPORT_BLUETOOTH_LE))
}

fn profile_display_name(raw: Option<u32>) -> String {
    match raw {
        Some(PROFILE_A2DP) => "A2DP".to_string(),
        Some(PROFILE_SCO) => "Stereo HFP".to_string(),
        Some(PROFILE_ROUTED_ELSEWHERE) => "Routed Elsewhere".to_string(),
        Some(PROFILE_LE_AUDIO) => "LE Audio".to_string(),
        Some(PROFILE_LE_CONNECTED) => "LE Connected".to_string(),
        Some(other) => {
            let b = other.to_be_bytes();
            if b.iter().all(|&c| (32..127).contains(&c)) {
                String::from_utf8_lossy(&b).into_owned()
            } else {
                format!("0x{other:08x}")
            }
        }
        None => "Unknown".to_string(),
    }
}

fn read_output_volume(backend: &dyn BluetoothHfpBackend, device_id: u32) -> Option<f32> {
    if let Some(v) = backend.get_virtual_main_volume(device_id) {
        return Some(v.clamp(0.0, 1.0));
    }
    if let Some(main) = backend.get_channel_volume(device_id, 0) {
        return Some(main.clamp(0.0, 1.0));
    }
    match (
        backend.get_channel_volume(device_id, 1),
        backend.get_channel_volume(device_id, 2),
    ) {
        (Some(l), Some(r)) => Some(((l + r) * 0.5).clamp(0.0, 1.0)),
        _ => None,
    }
}

/// Profile-guarded centered volume writer (Airband `SystemAudioVolume` strategy):
/// 1. Main channel (`element 0`) if settable
/// 2. Explicit Left (1) + Right (2) with rollback so `L == R` always
/// 3. Fallback `VirtualMainVolume` (`'vmvc'`)
fn write_centered_output_volume(
    backend: &dyn BluetoothHfpBackend,
    device_id: u32,
    volume: f32,
    expected_profile: Option<u32>,
) -> bool {
    if device_id == 0 {
        return false;
    }
    let clamped = volume.clamp(0.0, 1.0);
    let profile_ok = || match expected_profile {
        Some(exp) => backend.current_audio_profile(device_id) == Some(exp),
        None => true,
    };

    if backend.has_settable_volume(device_id, 0) {
        if !profile_ok() {
            return false;
        }
        return backend.set_channel_volume(device_id, 0, clamped) == 0;
    }

    if backend.has_settable_volume(device_id, 1) && backend.has_settable_volume(device_id, 2) {
        let Some(prior_left) = backend.get_channel_volume(device_id, 1) else {
            return false;
        };
        if !profile_ok() {
            return false;
        }
        if backend.set_channel_volume(device_id, 1, clamped) != 0 {
            return false;
        }
        let right_ok =
            profile_ok() && backend.set_channel_volume(device_id, 2, clamped) == 0;
        if !right_ok {
            if profile_ok() {
                let _ = backend.set_channel_volume(device_id, 1, prior_left);
            }
            return false;
        }
        return true;
    }

    if !profile_ok() {
        return false;
    }
    backend.set_virtual_main_volume(device_id, clamped) == 0
}

fn poll_until(interval: Duration, timeout: Duration, mut predicate: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if predicate() {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        let step = interval.min(deadline.saturating_duration_since(now));
        sleep_nonzero(step);
    }
}

#[inline]
fn sleep_nonzero(d: Duration) {
    if !d.is_zero() {
        thread::sleep(d);
    }
}

#[cfg(not(target_os = "macos"))]
struct NoopBluetoothBackend;

#[cfg(not(target_os = "macos"))]
impl BluetoothHfpBackend for NoopBluetoothBackend {
    fn all_devices(&self) -> Vec<u32> { Vec::new() }
    fn default_output_device_id(&self) -> u32 { 0 }
    fn is_alive(&self, _: u32) -> bool { false }
    fn is_running_somewhere(&self, _: u32) -> bool { false }
    fn transport_type(&self, _: u32) -> Option<u32> { None }
    fn device_name(&self, _: u32) -> Option<String> { None }
    fn device_uid(&self, _: u32) -> Option<String> { None }
    fn nominal_sample_rate(&self, _: u32) -> f64 { 0.0 }
    fn stream_count(&self, _: u32, _: u32) -> usize { 0 }
    fn related_devices(&self, _: u32) -> Vec<u32> { Vec::new() }
    fn stereo_hfp_supported(&self, _: u32) -> bool { false }
    fn stereo_hfp_allowed(&self, _: u32) -> Option<bool> { None }
    fn is_format_settable(&self, _: u32) -> bool { false }
    fn current_audio_profile(&self, _: u32) -> Option<u32> { None }
    fn set_bluetooth_format(&self, _: u32, _: u32) -> i32 { -1 }
    fn has_settable_volume(&self, _: u32, _: u32) -> bool { false }
    fn get_channel_volume(&self, _: u32, _: u32) -> Option<f32> { None }
    fn set_channel_volume(&self, _: u32, _: u32, _: f32) -> i32 { -1 }
    fn get_virtual_main_volume(&self, _: u32) -> Option<f32> { None }
    fn set_virtual_main_volume(&self, _: u32, _: f32) -> i32 { -1 }
    fn is_external_airband_running(&self) -> bool { false }
}

#[cfg(not(target_os = "macos"))]
struct NoopInputKeeper;

#[cfg(not(target_os = "macos"))]
impl InputKeeperBackend for NoopInputKeeper {
    fn start_holding(&self, _: u32) -> bool { false }
    fn stop_holding(&self) {}
    fn held_device_id(&self) -> Option<u32> { None }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::mem::{MaybeUninit, size_of};
    use std::ptr;

    use parking_lot::Mutex;
    use tracing::{debug, warn};

    use super::{BluetoothHfpBackend, InputKeeperBackend, SCOPE_INPUT, SCOPE_OUTPUT, fourcc};

    type AudioObjectID = u32;
    type AudioObjectPropertySelector = u32;
    type AudioObjectPropertyScope = u32;
    type AudioObjectPropertyElement = u32;
    type OSStatus = i32;
    type CFIndex = isize;
    type CFStringEncoding = u32;
    type CFNumberType = isize;

    type AudioDeviceIOProc = unsafe extern "C" fn(
        in_device: AudioObjectID,
        in_now: *const c_void,
        in_input_data: *const c_void,
        in_input_time: *const c_void,
        out_output_data: *mut c_void,
        in_output_time: *const c_void,
        in_client_data: *mut c_void,
    ) -> OSStatus;

    const K_AUDIO_OBJECT_SYSTEM_OBJECT: AudioObjectID = 1;
    const K_AUDIO_HARDWARE_NO_ERROR: OSStatus = 0;

    const K_SCOPE_GLOBAL: AudioObjectPropertyScope = fourcc(b"glob");
    const K_SCOPE_OUTPUT: AudioObjectPropertyScope = SCOPE_OUTPUT;
    const K_ELEMENT_MAIN: AudioObjectPropertyElement = 0;

    // Standard CoreAudio selectors (verified against macOS SDK AudioHardware.h / AudioHardwareBase.h)
    const K_PROP_DEVICES: AudioObjectPropertySelector = fourcc(b"dev#");
    const K_PROP_DEFAULT_OUTPUT_DEVICE: AudioObjectPropertySelector = fourcc(b"dOut");
    const K_PROP_NAME: AudioObjectPropertySelector = fourcc(b"lnam");
    const K_PROP_DEVICE_UID: AudioObjectPropertySelector = fourcc(b"uid ");
    const K_PROP_TRANSPORT_TYPE: AudioObjectPropertySelector = fourcc(b"tran");
    const K_PROP_RELATED_DEVICES: AudioObjectPropertySelector = fourcc(b"akin");
    const K_PROP_IS_ALIVE: AudioObjectPropertySelector = fourcc(b"livn");
    const K_PROP_IS_RUNNING_SOMEWHERE: AudioObjectPropertySelector = fourcc(b"gone");
    const K_PROP_STREAMS: AudioObjectPropertySelector = fourcc(b"stm#");
    const K_PROP_NOMINAL_SAMPLE_RATE: AudioObjectPropertySelector = fourcc(b"nsrt");
    const K_PROP_IO_PROC_STREAM_USAGE: AudioObjectPropertySelector = fourcc(b"suse");
    const K_PROP_VOLUME_SCALAR: AudioObjectPropertySelector = fourcc(b"volm");
    const K_PROP_VIRTUAL_MAIN_VOLUME: AudioObjectPropertySelector = fourcc(b"vmvc");

    // Apple BTAudioHALPlugin selectors (from Airband, MIT License, Copyright (c) 2026 Kaeden Murphy)
    const K_BT_PROP_STEREO_HFP_SUPPORTED: AudioObjectPropertySelector = 0x7368_7370; // 'shsp'
    const K_BT_PROP_STEREO_HFP_ALLOWED: AudioObjectPropertySelector = 0x7368_616C; // 'shal'
    const K_BT_PROP_FORMAT: AudioObjectPropertySelector = 0x6274_666F; // 'btfo'
    const K_BT_PROP_CURRENT_AUDIO_PROFILE: AudioObjectPropertySelector = 0x6176_6370; // 'avcp'

    const BT_FORMAT_DICT_KEY: &CStr = c"kBluetoothAudioDevicePropertyFormat";
    const K_CF_STRING_ENCODING_UTF8: CFStringEncoding = 0x0800_0100;
    const K_CF_NUMBER_SINT32_TYPE: CFNumberType = 3;

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct AudioObjectPropertyAddress {
        m_selector: AudioObjectPropertySelector,
        m_scope: AudioObjectPropertyScope,
        m_element: AudioObjectPropertyElement,
    }

    unsafe extern "C" {
        // CoreAudio
        fn AudioObjectHasProperty(
            in_object_id: AudioObjectID,
            in_address: *const AudioObjectPropertyAddress,
        ) -> u8;

        fn AudioObjectIsPropertySettable(
            in_object_id: AudioObjectID,
            in_address: *const AudioObjectPropertyAddress,
            out_is_settable: *mut u8,
        ) -> OSStatus;

        fn AudioObjectGetPropertyDataSize(
            in_object_id: AudioObjectID,
            in_address: *const AudioObjectPropertyAddress,
            in_qualifier_data_size: u32,
            in_qualifier_data: *const c_void,
            out_data_size: *mut u32,
        ) -> OSStatus;

        fn AudioObjectGetPropertyData(
            in_object_id: AudioObjectID,
            in_address: *const AudioObjectPropertyAddress,
            in_qualifier_data_size: u32,
            in_qualifier_data: *const c_void,
            io_data_size: *mut u32,
            out_data: *mut c_void,
        ) -> OSStatus;

        fn AudioObjectSetPropertyData(
            in_object_id: AudioObjectID,
            in_address: *const AudioObjectPropertyAddress,
            in_qualifier_data_size: u32,
            in_qualifier_data: *const c_void,
            in_data_size: u32,
            in_data: *const c_void,
        ) -> OSStatus;

        fn AudioDeviceCreateIOProcID(
            in_device: AudioObjectID,
            in_proc: AudioDeviceIOProc,
            in_client_data: *mut c_void,
            out_io_proc_id: *mut *mut c_void,
        ) -> OSStatus;

        fn AudioDeviceDestroyIOProcID(
            in_device: AudioObjectID,
            in_io_proc_id: *mut c_void,
        ) -> OSStatus;

        fn AudioDeviceStart(in_device: AudioObjectID, in_proc_id: *mut c_void) -> OSStatus;
        fn AudioDeviceStop(in_device: AudioObjectID, in_proc_id: *mut c_void) -> OSStatus;

        // CoreFoundation
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;

        fn CFRelease(cf: *const c_void);

        fn CFStringCreateWithCString(
            alloc: *const c_void,
            c_str: *const c_char,
            encoding: CFStringEncoding,
        ) -> *const c_void;

        fn CFStringGetLength(the_string: *const c_void) -> CFIndex;

        fn CFStringGetMaximumSizeForEncoding(
            length: CFIndex,
            encoding: CFStringEncoding,
        ) -> CFIndex;

        fn CFStringGetCString(
            the_string: *const c_void,
            buffer: *mut c_char,
            buffer_size: CFIndex,
            encoding: CFStringEncoding,
        ) -> u8;

        fn CFNumberCreate(
            allocator: *const c_void,
            the_type: CFNumberType,
            value_ptr: *const c_void,
        ) -> *const c_void;

        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: CFIndex,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> *const c_void;

        // libproc (in libSystem) for zero-subprocess Airband.app coexistence detection
        fn proc_listallpids(buffer: *mut c_void, buffersize: c_int) -> c_int;
        fn proc_name(pid: c_int, buffer: *mut c_void, buffersize: u32) -> c_int;
    }

    /// RAII CoreFoundation ownership guard guaranteeing zero CF object leaks.
    struct CfOwned(*const c_void);

    impl CfOwned {
        fn new(ptr: *const c_void) -> Option<Self> {
            if ptr.is_null() { None } else { Some(Self(ptr)) }
        }

        fn as_ptr(&self) -> *const c_void {
            self.0
        }
    }

    impl Drop for CfOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is an owned CoreFoundation object created or retained for us.
                unsafe { CFRelease(self.0) };
            }
        }
    }

    fn has_property(object_id: AudioObjectID, addr: &AudioObjectPropertyAddress) -> bool {
        // SAFETY: `addr` points to a valid `AudioObjectPropertyAddress`.
        unsafe { AudioObjectHasProperty(object_id, addr) != 0 }
    }

    fn is_settable(object_id: AudioObjectID, addr: &AudioObjectPropertyAddress) -> bool {
        if !has_property(object_id, addr) {
            return false;
        }
        let mut settable: u8 = 0;
        // SAFETY: `addr` and `settable` are valid pointers.
        let status = unsafe { AudioObjectIsPropertySettable(object_id, addr, &mut settable) };
        status == K_AUDIO_HARDWARE_NO_ERROR && settable != 0
    }

    fn get_scalar<T: Copy>(
        object_id: AudioObjectID,
        addr: &AudioObjectPropertyAddress,
    ) -> Option<T> {
        if !has_property(object_id, addr) {
            return None;
        }
        let mut val = MaybeUninit::<T>::uninit();
        let mut size = size_of::<T>() as u32;
        // SAFETY: `val` has exact size `size_of::<T>()` and is valid for writes.
        let status = unsafe {
            AudioObjectGetPropertyData(
                object_id,
                addr,
                0,
                ptr::null(),
                &mut size,
                val.as_mut_ptr().cast::<c_void>(),
            )
        };
        if status == K_AUDIO_HARDWARE_NO_ERROR && size as usize == size_of::<T>() {
            // SAFETY: CoreAudio wrote a complete `T` and returned `noErr`.
            Some(unsafe { val.assume_init() })
        } else {
            None
        }
    }

    fn get_u32_global(object_id: AudioObjectID, selector: AudioObjectPropertySelector) -> Option<u32> {
        let addr = AudioObjectPropertyAddress {
            m_selector: selector,
            m_scope: K_SCOPE_GLOBAL,
            m_element: K_ELEMENT_MAIN,
        };
        get_scalar::<u32>(object_id, &addr)
    }

    fn get_u32_vec(object_id: AudioObjectID, addr: &AudioObjectPropertyAddress) -> Vec<u32> {
        let mut size: u32 = 0;
        // SAFETY: `addr` and `size` are valid pointers.
        let size_status = unsafe {
            AudioObjectGetPropertyDataSize(object_id, addr, 0, ptr::null(), &mut size)
        };
        if size_status != K_AUDIO_HARDWARE_NO_ERROR || size < size_of::<u32>() as u32 {
            return Vec::new();
        }
        let count = (size as usize) / size_of::<u32>();
        let mut buf = vec![0u32; count];
        // SAFETY: `buf` has capacity `count * size_of::<u32>()`.
        let status = unsafe {
            AudioObjectGetPropertyData(
                object_id,
                addr,
                0,
                ptr::null(),
                &mut size,
                buf.as_mut_ptr().cast::<c_void>(),
            )
        };
        if status == K_AUDIO_HARDWARE_NO_ERROR {
            let actual = ((size as usize) / size_of::<u32>()).min(buf.len());
            buf.truncate(actual);
            buf
        } else {
            Vec::new()
        }
    }

    fn get_cfstring_global(
        object_id: AudioObjectID,
        selector: AudioObjectPropertySelector,
    ) -> Option<String> {
        let addr = AudioObjectPropertyAddress {
            m_selector: selector,
            m_scope: K_SCOPE_GLOBAL,
            m_element: K_ELEMENT_MAIN,
        };
        let raw_cf = get_scalar::<*const c_void>(object_id, &addr)?;
        let cf = CfOwned::new(raw_cf)?;
        // SAFETY: `cf.as_ptr()` is a valid retained `CFStringRef` returned by CoreAudio.
        unsafe {
            let len = CFStringGetLength(cf.as_ptr());
            let max_bytes = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8);
            if max_bytes < 0 {
                return None;
            }
            let buf_len = (max_bytes as usize).saturating_add(1);
            let mut buf = vec![0u8; buf_len];
            let ok = CFStringGetCString(
                cf.as_ptr(),
                buf.as_mut_ptr().cast::<c_char>(),
                buf_len as CFIndex,
                K_CF_STRING_ENCODING_UTF8,
            );
            if ok == 0 {
                return None;
            }
            let cstr = CStr::from_ptr(buf.as_ptr().cast::<c_char>());
            Some(cstr.to_string_lossy().into_owned())
        }
    }

    pub(super) struct CoreAudioBluetoothBackend;

    impl BluetoothHfpBackend for CoreAudioBluetoothBackend {
        fn all_devices(&self) -> Vec<u32> {
            let addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_DEVICES,
                m_scope: K_SCOPE_GLOBAL,
                m_element: K_ELEMENT_MAIN,
            };
            get_u32_vec(K_AUDIO_OBJECT_SYSTEM_OBJECT, &addr)
        }

        fn default_output_device_id(&self) -> u32 {
            get_u32_global(K_AUDIO_OBJECT_SYSTEM_OBJECT, K_PROP_DEFAULT_OUTPUT_DEVICE).unwrap_or(0)
        }

        fn is_alive(&self, device_id: u32) -> bool {
            device_id != 0 && get_u32_global(device_id, K_PROP_IS_ALIVE).unwrap_or(0) != 0
        }

        fn is_running_somewhere(&self, device_id: u32) -> bool {
            device_id != 0
                && get_u32_global(device_id, K_PROP_IS_RUNNING_SOMEWHERE).unwrap_or(0) != 0
        }

        fn transport_type(&self, device_id: u32) -> Option<u32> {
            (device_id != 0)
                .then(|| get_u32_global(device_id, K_PROP_TRANSPORT_TYPE))
                .flatten()
        }

        fn device_name(&self, device_id: u32) -> Option<String> {
            (device_id != 0)
                .then(|| get_cfstring_global(device_id, K_PROP_NAME))
                .flatten()
        }

        fn device_uid(&self, device_id: u32) -> Option<String> {
            (device_id != 0)
                .then(|| get_cfstring_global(device_id, K_PROP_DEVICE_UID))
                .flatten()
        }

        fn nominal_sample_rate(&self, device_id: u32) -> f64 {
            if device_id == 0 {
                return 0.0;
            }
            let addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_NOMINAL_SAMPLE_RATE,
                m_scope: K_SCOPE_GLOBAL,
                m_element: K_ELEMENT_MAIN,
            };
            get_scalar::<f64>(device_id, &addr).unwrap_or(0.0)
        }

        fn stream_count(&self, device_id: u32, scope: u32) -> usize {
            if device_id == 0 {
                return 0;
            }
            let addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_STREAMS,
                m_scope: scope,
                m_element: K_ELEMENT_MAIN,
            };
            let mut size: u32 = 0;
            // SAFETY: `addr` and `size` are valid pointers.
            let status = unsafe {
                AudioObjectGetPropertyDataSize(device_id, &addr, 0, ptr::null(), &mut size)
            };
            if status == K_AUDIO_HARDWARE_NO_ERROR {
                (size as usize) / size_of::<u32>()
            } else {
                0
            }
        }

        fn related_devices(&self, device_id: u32) -> Vec<u32> {
            if device_id == 0 {
                return Vec::new();
            }
            let addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_RELATED_DEVICES,
                m_scope: K_SCOPE_GLOBAL,
                m_element: K_ELEMENT_MAIN,
            };
            get_u32_vec(device_id, &addr)
        }

        fn stereo_hfp_supported(&self, device_id: u32) -> bool {
            device_id != 0
                && get_u32_global(device_id, K_BT_PROP_STEREO_HFP_SUPPORTED) == Some(1)
        }

        fn stereo_hfp_allowed(&self, device_id: u32) -> Option<bool> {
            (device_id != 0)
                .then(|| get_u32_global(device_id, K_BT_PROP_STEREO_HFP_ALLOWED).map(|v| v == 1))
                .flatten()
        }

        fn is_format_settable(&self, device_id: u32) -> bool {
            if device_id == 0 {
                return false;
            }
            let addr = AudioObjectPropertyAddress {
                m_selector: K_BT_PROP_FORMAT,
                m_scope: K_SCOPE_GLOBAL,
                m_element: K_ELEMENT_MAIN,
            };
            is_settable(device_id, &addr)
        }

        fn current_audio_profile(&self, device_id: u32) -> Option<u32> {
            (device_id != 0)
                .then(|| get_u32_global(device_id, K_BT_PROP_CURRENT_AUDIO_PROFILE))
                .flatten()
        }

        fn set_bluetooth_format(&self, device_id: u32, format: u32) -> i32 {
            if device_id == 0 {
                return -1;
            }
            // Build CFDictionary { "kBluetoothAudioDevicePropertyFormat": CFNumber(format) }
            // with RAII `CfOwned` guards so zero CoreFoundation memory leaks can ever occur.
            let key_cf = CfOwned::new(unsafe {
                CFStringCreateWithCString(
                    ptr::null(),
                    BT_FORMAT_DICT_KEY.as_ptr(),
                    K_CF_STRING_ENCODING_UTF8,
                )
            });
            let Some(key_cf) = key_cf else {
                return -1;
            };

            let fmt_i32 = format as i32;
            let num_cf = CfOwned::new(unsafe {
                CFNumberCreate(
                    ptr::null(),
                    K_CF_NUMBER_SINT32_TYPE,
                    (&fmt_i32 as *const i32).cast::<c_void>(),
                )
            });
            let Some(num_cf) = num_cf else {
                return -1;
            };

            let keys = [key_cf.as_ptr()];
            let values = [num_cf.as_ptr()];
            let dict_cf = CfOwned::new(unsafe {
                CFDictionaryCreate(
                    ptr::null(),
                    keys.as_ptr(),
                    values.as_ptr(),
                    1,
                    &raw const kCFTypeDictionaryKeyCallBacks,
                    &raw const kCFTypeDictionaryValueCallBacks,
                )
            });
            let Some(dict_cf) = dict_cf else {
                return -1;
            };

            let addr = AudioObjectPropertyAddress {
                m_selector: K_BT_PROP_FORMAT,
                m_scope: K_SCOPE_GLOBAL,
                m_element: K_ELEMENT_MAIN,
            };
            let raw_dict_ref: *const c_void = dict_cf.as_ptr();
            // SAFETY: CoreAudio `btfo` expects a pointer to `CFDictionaryRef` of size `sizeof(CFDictionaryRef)`.
            let status = unsafe {
                AudioObjectSetPropertyData(
                    device_id,
                    &addr,
                    0,
                    ptr::null(),
                    size_of::<*const c_void>() as u32,
                    (&raw_dict_ref as *const *const c_void).cast::<c_void>(),
                )
            };
            debug!(device_id, format, status, "CoreAudio set btfo");
            status
        }

        fn has_settable_volume(&self, device_id: u32, element: u32) -> bool {
            if device_id == 0 {
                return false;
            }
            let addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_VOLUME_SCALAR,
                m_scope: K_SCOPE_OUTPUT,
                m_element: element,
            };
            is_settable(device_id, &addr)
        }

        fn get_channel_volume(&self, device_id: u32, element: u32) -> Option<f32> {
            if device_id == 0 {
                return None;
            }
            let addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_VOLUME_SCALAR,
                m_scope: K_SCOPE_OUTPUT,
                m_element: element,
            };
            get_scalar::<f32>(device_id, &addr)
        }

        fn set_channel_volume(&self, device_id: u32, element: u32, volume: f32) -> i32 {
            if device_id == 0 {
                return -1;
            }
            let addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_VOLUME_SCALAR,
                m_scope: K_SCOPE_OUTPUT,
                m_element: element,
            };
            let clamped = volume.clamp(0.0, 1.0);
            // SAFETY: `clamped` is a valid stack `f32`.
            unsafe {
                AudioObjectSetPropertyData(
                    device_id,
                    &addr,
                    0,
                    ptr::null(),
                    size_of::<f32>() as u32,
                    (&clamped as *const f32).cast::<c_void>(),
                )
            }
        }

        fn get_virtual_main_volume(&self, device_id: u32) -> Option<f32> {
            if device_id == 0 {
                return None;
            }
            let addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_VIRTUAL_MAIN_VOLUME,
                m_scope: K_SCOPE_OUTPUT,
                m_element: K_ELEMENT_MAIN,
            };
            get_scalar::<f32>(device_id, &addr)
        }

        fn set_virtual_main_volume(&self, device_id: u32, volume: f32) -> i32 {
            if device_id == 0 {
                return -1;
            }
            let addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_VIRTUAL_MAIN_VOLUME,
                m_scope: K_SCOPE_OUTPUT,
                m_element: K_ELEMENT_MAIN,
            };
            let clamped = volume.clamp(0.0, 1.0);
            // SAFETY: `clamped` is a valid stack `f32`.
            unsafe {
                AudioObjectSetPropertyData(
                    device_id,
                    &addr,
                    0,
                    ptr::null(),
                    size_of::<f32>() as u32,
                    (&clamped as *const f32).cast::<c_void>(),
                )
            }
        }

        fn is_external_airband_running(&self) -> bool {
            detect_external_airband_process()
        }
    }

    fn detect_external_airband_process() -> bool {
        let my_pid = std::process::id() as c_int;
        // SAFETY: `proc_listallpids(NULL, 0)` queries the current process count safely.
        let count_hint = unsafe { proc_listallpids(ptr::null_mut(), 0) };
        if count_hint <= 0 {
            return false;
        }
        let capacity = (count_hint as usize).saturating_add(64);
        let mut pids = vec![0 as c_int; capacity];
        let byte_size = (pids.len() * size_of::<c_int>()) as c_int;
        // SAFETY: `pids` is valid for `byte_size` bytes.
        let actual_count =
            unsafe { proc_listallpids(pids.as_mut_ptr().cast::<c_void>(), byte_size) };
        if actual_count <= 0 {
            return false;
        }

        let mut name_buf = [0u8; 256];
        for &pid in pids.iter().take((actual_count as usize).min(pids.len())) {
            if pid <= 0 || pid == my_pid {
                continue;
            }
            // SAFETY: `name_buf` is a 256-byte writable buffer.
            let n = unsafe {
                proc_name(
                    pid,
                    name_buf.as_mut_ptr().cast::<c_void>(),
                    name_buf.len() as u32,
                )
            };
            if n > 0 {
                let len = (n as usize).min(name_buf.len() - 1);
                if let Ok(name) = std::str::from_utf8(&name_buf[..len])
                    && name.trim_end_matches('\0').eq_ignore_ascii_case("Airband")
                {
                    return true;
                }
            }
        }
        false
    }

    /// No-op realtime CoreAudio `IOProc` callback — all streams are disabled via
    /// `kAudioDevicePropertyIOProcStreamUsage`, so zero audio buffers are pulled and the
    /// macOS orange microphone indicator stays off.
    unsafe extern "C" fn noop_io_proc(
        _in_device: AudioObjectID,
        _in_now: *const c_void,
        _in_input_data: *const c_void,
        _in_input_time: *const c_void,
        _out_output_data: *mut c_void,
        _in_output_time: *const c_void,
        _in_client_data: *mut c_void,
    ) -> OSStatus {
        K_AUDIO_HARDWARE_NO_ERROR
    }

    struct HeldIoProc {
        device_id: AudioObjectID,
        proc_id: *mut c_void,
    }

    // SAFETY: CoreAudio `AudioDeviceIOProcID` handles are opaque thread-safe HAL tokens.
    unsafe impl Send for HeldIoProc {}

    /// Native zero-stream CoreAudio `InputKeeper` keeping AirPods mic transport warm (`<100 ms` start).
    pub(super) struct CoreAudioInputKeeper {
        held: Mutex<Option<HeldIoProc>>,
    }

    impl CoreAudioInputKeeper {
        pub(super) fn new() -> Self {
            Self {
                held: Mutex::new(None),
            }
        }

        fn disable_all_streams(
            device_id: AudioObjectID,
            proc_id: *mut c_void,
            scope: AudioObjectPropertyScope,
        ) -> bool {
            let streams_addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_STREAMS,
                m_scope: scope,
                m_element: K_ELEMENT_MAIN,
            };
            let mut streams_size: u32 = 0;
            // SAFETY: `streams_addr` and `streams_size` are valid pointers.
            let size_status = unsafe {
                AudioObjectGetPropertyDataSize(
                    device_id,
                    &streams_addr,
                    0,
                    ptr::null(),
                    &mut streams_size,
                )
            };
            if size_status != K_AUDIO_HARDWARE_NO_ERROR {
                return true;
            }
            let stream_count = (streams_size as usize) / size_of::<u32>();
            if stream_count == 0 {
                return true;
            }

            // Exact ABI layout of `AudioHardwareIOProcStreamUsage`:
            //   offset 0:  mIOProc        (*mut c_void, pointer-aligned)
            //   offset 8:  mNumberStreams (u32)
            //   offset 12: mStreamIsOn[N] ([u32; N], all 0 = stream disabled)
            let header_bytes = size_of::<*mut c_void>() + size_of::<u32>();
            let total_bytes = header_bytes + stream_count * size_of::<u32>();
            let words = total_bytes.div_ceil(size_of::<usize>());
            let mut aligned = vec![0usize; words];
            let base = aligned.as_mut_ptr().cast::<u8>();

            // SAFETY: `aligned` is usize-aligned and at least `total_bytes` long; zero-filled
            // so all `mStreamIsOn[0..stream_count]` entries are 0.
            unsafe {
                base.cast::<*mut c_void>().write(proc_id);
                base.add(size_of::<*mut c_void>())
                    .cast::<u32>()
                    .write(stream_count as u32);
            }

            let usage_addr = AudioObjectPropertyAddress {
                m_selector: K_PROP_IO_PROC_STREAM_USAGE,
                m_scope: scope,
                m_element: K_ELEMENT_MAIN,
            };
            // SAFETY: `base` contains a valid `AudioHardwareIOProcStreamUsage` of `total_bytes`.
            let status = unsafe {
                AudioObjectSetPropertyData(
                    device_id,
                    &usage_addr,
                    0,
                    ptr::null(),
                    total_bytes as u32,
                    base.cast::<c_void>(),
                )
            };
            if status != K_AUDIO_HARDWARE_NO_ERROR {
                warn!(
                    device_id,
                    scope,
                    status,
                    "InputKeeper failed to zero kAudioDevicePropertyIOProcStreamUsage"
                );
                return false;
            }
            true
        }
    }

    impl InputKeeperBackend for CoreAudioInputKeeper {
        fn start_holding(&self, input_device_id: u32) -> bool {
            if input_device_id == 0 {
                return false;
            }
            if self.held_device_id() == Some(input_device_id) {
                return true;
            }
            self.stop_holding();

            let mut proc_id: *mut c_void = ptr::null_mut();
            // SAFETY: `noop_io_proc` is a valid static `extern "C"` AudioDeviceIOProc.
            let create_status = unsafe {
                AudioDeviceCreateIOProcID(
                    input_device_id,
                    noop_io_proc,
                    ptr::null_mut(),
                    &mut proc_id,
                )
            };
            if create_status != K_AUDIO_HARDWARE_NO_ERROR || proc_id.is_null() {
                warn!(
                    input_device_id,
                    create_status, "InputKeeper AudioDeviceCreateIOProcID failed"
                );
                return false;
            }

            if !Self::disable_all_streams(input_device_id, proc_id, SCOPE_INPUT)
                || !Self::disable_all_streams(input_device_id, proc_id, SCOPE_OUTPUT)
            {
                // SAFETY: `proc_id` was created by `AudioDeviceCreateIOProcID` above.
                unsafe {
                    let _ = AudioDeviceDestroyIOProcID(input_device_id, proc_id);
                }
                return false;
            }

            // SAFETY: `proc_id` is registered with all streams disabled.
            let start_status = unsafe { AudioDeviceStart(input_device_id, proc_id) };
            if start_status != K_AUDIO_HARDWARE_NO_ERROR {
                warn!(
                    input_device_id,
                    start_status, "InputKeeper AudioDeviceStart failed"
                );
                unsafe {
                    let _ = AudioDeviceDestroyIOProcID(input_device_id, proc_id);
                }
                return false;
            }

            *self.held.lock() = Some(HeldIoProc {
                device_id: input_device_id,
                proc_id,
            });
            debug!(
                input_device_id,
                "InputKeeper holding paired AirPods input with zero-stream IOProc"
            );
            true
        }

        fn stop_holding(&self) {
            let taken = self.held.lock().take();
            if let Some(held) = taken {
                // SAFETY: `held.proc_id` was registered and started on `held.device_id`.
                unsafe {
                    let _ = AudioDeviceStop(held.device_id, held.proc_id);
                    let _ = AudioDeviceDestroyIOProcID(held.device_id, held.proc_id);
                }
                debug!(
                    input_device_id = held.device_id,
                    "InputKeeper released zero-stream IOProc"
                );
            }
        }

        fn held_device_id(&self) -> Option<u32> {
            self.held.lock().as_ref().map(|h| h.device_id)
        }
    }

    impl Drop for CoreAudioInputKeeper {
        fn drop(&mut self) {
            self.stop_holding();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fast_timing() -> EngineTiming {
        EngineTiming {
            input_idle_poll: Duration::from_millis(2),
            input_idle_timeout: Duration::from_millis(40),
            post_input_idle_settle: Duration::from_millis(2),
            a2dp_poll: Duration::from_millis(2),
            a2dp_wait_timeout: Duration::from_millis(80),
            sco_poll: Duration::from_millis(2),
            sco_wait_timeout: Duration::from_millis(80),
            post_sco_settle: Duration::from_millis(2),
            volume_reassert_delays: [
                Duration::from_millis(5),
                Duration::from_millis(12),
                Duration::from_millis(20),
            ],
            monitor_idle_tick: Duration::from_millis(40),
            monitor_fast_tick: Duration::from_millis(10),
        }
    }

    #[derive(Debug, Clone)]
    struct MockDevice {
        name: String,
        uid: String,
        transport: u32,
        alive: bool,
        running_somewhere: bool,
        in_streams: usize,
        out_streams: usize,
        related: Vec<u32>,
        shsp: bool,
        shal: Option<bool>,
        format_settable: bool,
        profile: Option<u32>,
        sample_rate: f64,
        vol_l: f32,
        vol_r: f32,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum MockEvent {
        SetBtfo(u32, u32),
        KeeperStart(u32),
        KeeperStop,
    }

    struct MockWorld {
        devices: HashMap<u32, MockDevice>,
        default_output: u32,
        external_airband: bool,
        /// If true, writing `btfo=1` while output is running lands in 24 kHz Low Stereo,
        /// while writing `btfo=1` when output is idle lands in 48 kHz High Stereo!
        drop_to_24k_when_busy: bool,
        /// Simulate bluetoothd pushing stale HFP volume (0.04) and L/R drift upon btfo=1.
        simulate_bluetoothd_volume_jump: bool,
        /// Tracks exact ordering of btfo writes and keeper start/stop calls.
        events: Vec<MockEvent>,
        /// Records whether `input_id` was still running at the moment `btfo=0` was written!
        input_running_on_btfo_zero: Vec<bool>,
        paired_input_for_btfo_check: Option<u32>,
    }

    impl MockWorld {
        fn new_airpods_pro_3() -> Self {
            let mut devices = HashMap::new();
            devices.insert(
                100,
                MockDevice {
                    name: "Anders’s AirPods Pro".into(),
                    uid: "AA-BB-CC-DD-EE-FF:output".into(),
                    transport: TRANSPORT_BLUETOOTH,
                    alive: true,
                    running_somewhere: false,
                    in_streams: 0,
                    out_streams: 1,
                    related: vec![101],
                    shsp: true,
                    shal: Some(true),
                    format_settable: true,
                    profile: Some(PROFILE_A2DP),
                    sample_rate: 48_000.0,
                    vol_l: 0.65,
                    vol_r: 0.65,
                },
            );
            devices.insert(
                101,
                MockDevice {
                    name: "Anders’s AirPods Pro".into(),
                    uid: "AA-BB-CC-DD-EE-FF:input".into(),
                    transport: TRANSPORT_BLUETOOTH,
                    alive: true,
                    running_somewhere: false,
                    in_streams: 1,
                    out_streams: 0,
                    related: vec![100],
                    shsp: false,
                    shal: None,
                    format_settable: false,
                    profile: None,
                    sample_rate: 16_000.0,
                    vol_l: 0.0,
                    vol_r: 0.0,
                },
            );
            Self {
                devices,
                default_output: 100,
                external_airband: false,
                drop_to_24k_when_busy: false,
                simulate_bluetoothd_volume_jump: false,
                events: Vec::new(),
                input_running_on_btfo_zero: Vec::new(),
                paired_input_for_btfo_check: Some(101),
            }
        }
    }

    struct MockBackend {
        world: Arc<Mutex<MockWorld>>,
    }

    impl BluetoothHfpBackend for MockBackend {
        fn all_devices(&self) -> Vec<u32> {
            self.world.lock().devices.keys().copied().collect()
        }
        fn default_output_device_id(&self) -> u32 {
            self.world.lock().default_output
        }
        fn is_alive(&self, id: u32) -> bool {
            self.world.lock().devices.get(&id).is_some_and(|d| d.alive)
        }
        fn is_running_somewhere(&self, id: u32) -> bool {
            self.world
                .lock()
                .devices
                .get(&id)
                .is_some_and(|d| d.running_somewhere)
        }
        fn transport_type(&self, id: u32) -> Option<u32> {
            self.world.lock().devices.get(&id).map(|d| d.transport)
        }
        fn device_name(&self, id: u32) -> Option<String> {
            self.world.lock().devices.get(&id).map(|d| d.name.clone())
        }
        fn device_uid(&self, id: u32) -> Option<String> {
            self.world.lock().devices.get(&id).map(|d| d.uid.clone())
        }
        fn nominal_sample_rate(&self, id: u32) -> f64 {
            self.world
                .lock()
                .devices
                .get(&id)
                .map_or(0.0, |d| d.sample_rate)
        }
        fn stream_count(&self, id: u32, scope: u32) -> usize {
            self.world.lock().devices.get(&id).map_or(0, |d| {
                if scope == SCOPE_INPUT {
                    d.in_streams
                } else {
                    d.out_streams
                }
            })
        }
        fn related_devices(&self, id: u32) -> Vec<u32> {
            self.world
                .lock()
                .devices
                .get(&id)
                .map_or_else(Vec::new, |d| d.related.clone())
        }
        fn stereo_hfp_supported(&self, id: u32) -> bool {
            self.world.lock().devices.get(&id).is_some_and(|d| d.shsp)
        }
        fn stereo_hfp_allowed(&self, id: u32) -> Option<bool> {
            self.world.lock().devices.get(&id).and_then(|d| d.shal)
        }
        fn is_format_settable(&self, id: u32) -> bool {
            self.world
                .lock()
                .devices
                .get(&id)
                .is_some_and(|d| d.format_settable)
        }
        fn current_audio_profile(&self, id: u32) -> Option<u32> {
            self.world.lock().devices.get(&id).and_then(|d| d.profile)
        }
        fn set_bluetooth_format(&self, id: u32, format: u32) -> i32 {
            let mut w = self.world.lock();
            w.events.push(MockEvent::SetBtfo(id, format));
            if format == FORMAT_A2DP {
                let in_running = w
                    .paired_input_for_btfo_check
                    .and_then(|in_id| w.devices.get(&in_id))
                    .is_some_and(|d| d.running_somewhere);
                w.input_running_on_btfo_zero.push(in_running);
                // Real BTAudioHALPlugin ignores btfo=0 if input IO is still running!
                if in_running {
                    return 0;
                }
                if let Some(dev) = w.devices.get_mut(&id) {
                    dev.profile = Some(PROFILE_A2DP);
                    dev.sample_rate = 48_000.0;
                }
                return 0;
            }
            if format == FORMAT_STEREO_HFP {
                let drop_24k = w.drop_to_24k_when_busy;
                let sim_vol_jump = w.simulate_bluetoothd_volume_jump;
                if let Some(dev) = w.devices.get_mut(&id) {
                    dev.profile = Some(PROFILE_SCO);
                    dev.sample_rate = if drop_24k && dev.running_somewhere {
                        24_000.0
                    } else {
                        48_000.0
                    };
                    if sim_vol_jump {
                        dev.vol_l = 0.04;
                        dev.vol_r = 0.12; // lopsided stale bluetoothd HFP volume!
                    }
                }
                return 0;
            }
            -1
        }
        fn has_settable_volume(&self, id: u32, element: u32) -> bool {
            self.world.lock().devices.contains_key(&id) && (element == 1 || element == 2)
        }
        fn get_channel_volume(&self, id: u32, element: u32) -> Option<f32> {
            let w = self.world.lock();
            let d = w.devices.get(&id)?;
            match element {
                1 => Some(d.vol_l),
                2 => Some(d.vol_r),
                _ => None,
            }
        }
        fn set_channel_volume(&self, id: u32, element: u32, volume: f32) -> i32 {
            let mut w = self.world.lock();
            if let Some(d) = w.devices.get_mut(&id) {
                match element {
                    1 => d.vol_l = volume,
                    2 => d.vol_r = volume,
                    _ => return -1,
                }
                0
            } else {
                -1
            }
        }
        fn get_virtual_main_volume(&self, id: u32) -> Option<f32> {
            let w = self.world.lock();
            let d = w.devices.get(&id)?;
            Some((d.vol_l + d.vol_r) * 0.5)
        }
        fn set_virtual_main_volume(&self, id: u32, volume: f32) -> i32 {
            let mut w = self.world.lock();
            if let Some(d) = w.devices.get_mut(&id) {
                d.vol_l = volume;
                d.vol_r = volume;
                0
            } else {
                -1
            }
        }
        fn is_external_airband_running(&self) -> bool {
            self.world.lock().external_airband
        }
    }

    struct MockInputKeeper {
        world: Arc<Mutex<MockWorld>>,
        held: Mutex<Option<u32>>,
    }

    impl MockInputKeeper {
        fn new(world: Arc<Mutex<MockWorld>>) -> Self {
            Self {
                world,
                held: Mutex::new(None),
            }
        }
    }

    impl InputKeeperBackend for MockInputKeeper {
        fn start_holding(&self, input_device_id: u32) -> bool {
            *self.held.lock() = Some(input_device_id);
            let mut w = self.world.lock();
            w.events.push(MockEvent::KeeperStart(input_device_id));
            if let Some(dev) = w.devices.get_mut(&input_device_id) {
                dev.running_somewhere = true;
            }
            true
        }

        fn stop_holding(&self) {
            if let Some(id) = self.held.lock().take() {
                let mut w = self.world.lock();
                w.events.push(MockEvent::KeeperStop);
                if let Some(dev) = w.devices.get_mut(&id) {
                    dev.running_somewhere = false;
                }
            }
        }

        fn held_device_id(&self) -> Option<u32> {
            *self.held.lock()
        }
    }

    #[test]
    fn engages_48khz_high_stereo_restores_centered_volume_and_drains_keeper_before_btfo_zero() {
        let mut world = MockWorld::new_airpods_pro_3();
        world.simulate_bluetoothd_volume_jump = true;
        let world = Arc::new(Mutex::new(world));

        let ctrl = AirpodsHighStereoController::with_backends(
            AirpodsHfpConfig::default(),
            Arc::new(MockBackend {
                world: Arc::clone(&world),
            }),
            Arc::new(MockInputKeeper::new(Arc::clone(&world))),
            fast_timing(),
        );
        ctrl.wait_until_idle_for_test();

        match ctrl.status() {
            AirpodsHfpStatus::ActiveHighStereo48k {
                headset,
                instant_mic_holding,
            } => {
                assert_eq!(headset.output_device_id, 100);
                assert_eq!(headset.input_device_id, Some(101));
                assert!(headset.is_high_stereo_48k);
                assert!(instant_mic_holding, "InputKeeper must hold paired input device");
            }
            other => panic!("expected ActiveHighStereo48k, got {other:?}"),
        }

        // Verify volume was restored centered (L == R == 0.65) over bluetoothd's stale 0.04/0.12 jump!
        {
            let w = world.lock();
            let dev = w.devices.get(&100).unwrap();
            assert!((dev.vol_l - 0.65).abs() < 1e-4, "L={}", dev.vol_l);
            assert!((dev.vol_r - 0.65).abs() < 1e-4, "R={}", dev.vol_r);
        }

        // Clean shutdown: MUST stop InputKeeper and drain input IO BEFORE writing btfo=0!
        ctrl.shutdown_sync();
        assert_eq!(ctrl.status(), AirpodsHfpStatus::Off);

        let w = world.lock();
        assert_eq!(
            w.input_running_on_btfo_zero,
            vec![false],
            "input IO must be completely drained before btfo=0 is written!"
        );
        let keeper_stop_idx = w
            .events
            .iter()
            .position(|e| *e == MockEvent::KeeperStop)
            .expect("expected KeeperStop");
        let btfo_zero_idx = w
            .events
            .iter()
            .position(|e| *e == MockEvent::SetBtfo(100, FORMAT_A2DP))
            .expect("expected btfo=0");
        assert!(
            keeper_stop_idx < btfo_zero_idx,
            "InputKeeper must stop strictly before btfo=0: {:?}",
            w.events
        );
        assert_eq!(w.devices.get(&100).unwrap().profile, Some(PROFILE_A2DP));
    }

    #[test]
    fn busy_output_24khz_fallback_waits_for_pause_then_recovers_48khz_high_stereo() {
        let mut world = MockWorld::new_airpods_pro_3();
        world.drop_to_24k_when_busy = true;
        world.devices.get_mut(&100).unwrap().running_somewhere = true; // music playing!
        let world = Arc::new(Mutex::new(world));

        let ctrl = AirpodsHighStereoController::with_backends(
            AirpodsHfpConfig::default(),
            Arc::new(MockBackend {
                world: Arc::clone(&world),
            }),
            Arc::new(MockInputKeeper::new(Arc::clone(&world))),
            fast_timing(),
        );
        ctrl.wait_until_idle_for_test();

        // First busy attempt landed in 24 kHz -> controller cycled btfo=0 and entered WaitingForAudioPause!
        assert!(
            matches!(ctrl.status(), AirpodsHfpStatus::WaitingForAudioPause { .. }),
            "expected WaitingForAudioPause after busy 24 kHz fallback, got {:?}",
            ctrl.status()
        );

        // Now user pauses playback -> monitor tick automatically engages clean 48 kHz High Stereo!
        world.lock().devices.get_mut(&100).unwrap().running_somewhere = false;
        thread::sleep(Duration::from_millis(35));
        ctrl.wait_until_idle_for_test();

        match ctrl.status() {
            AirpodsHfpStatus::ActiveHighStereo48k {
                headset,
                instant_mic_holding,
            } => {
                assert_eq!(headset.nominal_sample_rate, 48_000.0);
                assert!(instant_mic_holding);
            }
            other => panic!("expected 48 kHz recovery after pause, got {other:?}"),
        }

        ctrl.shutdown_sync();
    }

    #[test]
    fn adopted_external_airband_coexistence_never_fights_or_releases_btfo() {
        // Case 1: External Airband.app process is running
        let mut world = MockWorld::new_airpods_pro_3();
        world.external_airband = true;
        world.devices.get_mut(&100).unwrap().profile = Some(PROFILE_SCO);
        world.devices.get_mut(&100).unwrap().sample_rate = 48_000.0;
        let world = Arc::new(Mutex::new(world));

        let ctrl = AirpodsHighStereoController::with_backends(
            AirpodsHfpConfig::default(),
            Arc::new(MockBackend {
                world: Arc::clone(&world),
            }),
            Arc::new(MockInputKeeper::new(Arc::clone(&world))),
            fast_timing(),
        );
        ctrl.wait_until_idle_for_test();

        assert!(
            matches!(ctrl.status(), AirpodsHfpStatus::AdoptedExternal { .. }),
            "expected AdoptedExternal when Airband.app is running, got {:?}",
            ctrl.status()
        );

        ctrl.shutdown_sync();
        assert!(
            world.lock().events.is_empty(),
            "AdoptedExternal must NEVER write btfo or attach/detach InputKeeper: {:?}",
            world.lock().events
        );

        // Case 2: No Airband process, but headset is ALREADY in 48 kHz SCO externally
        let mut world2 = MockWorld::new_airpods_pro_3();
        world2.devices.get_mut(&100).unwrap().profile = Some(PROFILE_SCO);
        world2.devices.get_mut(&100).unwrap().sample_rate = 48_000.0;
        let world2 = Arc::new(Mutex::new(world2));

        let ctrl2 = AirpodsHighStereoController::with_backends(
            AirpodsHfpConfig::default(),
            Arc::new(MockBackend {
                world: Arc::clone(&world2),
            }),
            Arc::new(MockInputKeeper::new(Arc::clone(&world2))),
            fast_timing(),
        );
        ctrl2.wait_until_idle_for_test();
        assert!(matches!(
            ctrl2.status(),
            AirpodsHfpStatus::AdoptedExternal { .. }
        ));
        ctrl2.shutdown_sync();
        assert!(
            world2.lock().events.is_empty(),
            "AdoptedExternal 48 kHz session must NEVER send btfo=0 on shutdown"
        );
    }

    #[test]
    fn hid_blocked_shal_zero_reports_blocked_and_does_not_write_btfo() {
        let mut world = MockWorld::new_airpods_pro_3();
        world.devices.get_mut(&100).unwrap().shal = Some(false);
        let world = Arc::new(Mutex::new(world));

        let ctrl = AirpodsHighStereoController::with_backends(
            AirpodsHfpConfig::default(),
            Arc::new(MockBackend {
                world: Arc::clone(&world),
            }),
            Arc::new(MockInputKeeper::new(Arc::clone(&world))),
            fast_timing(),
        );
        ctrl.wait_until_idle_for_test();

        match ctrl.status() {
            AirpodsHfpStatus::BlockedByBluetoothHid { headset } => {
                assert!(headset.is_blocked_by_hid);
                assert_eq!(headset.stereo_hfp_allowed, Some(false));
            }
            other => panic!("expected BlockedByBluetoothHid, got {other:?}"),
        }
        assert!(world.lock().events.is_empty());
        ctrl.shutdown_sync();
    }

    #[test]
    fn mode_toggle_and_serde_snake_case_contract() {
        assert_eq!(serde_json::to_string(&AirpodsHfpMode::Off).unwrap(), "\"off\"");
        assert_eq!(
            serde_json::to_string(&AirpodsHfpMode::HighStereoInstantMic).unwrap(),
            "\"high_stereo_instant_mic\""
        );
        assert_eq!(
            serde_json::to_string(&AirpodsHfpMode::HighStereoOnly).unwrap(),
            "\"high_stereo_only\""
        );
        assert_eq!(AirpodsHfpConfig::default().idle_timeout_secs, 600);

        let world = Arc::new(Mutex::new(MockWorld::new_airpods_pro_3()));
        let ctrl = AirpodsHighStereoController::with_backends(
            AirpodsHfpConfig::default(),
            Arc::new(MockBackend {
                world: Arc::clone(&world),
            }),
            Arc::new(MockInputKeeper::new(Arc::clone(&world))),
            fast_timing(),
        );
        ctrl.wait_until_idle_for_test();
        assert!(matches!(
            ctrl.status(),
            AirpodsHfpStatus::ActiveHighStereo48k {
                instant_mic_holding: true,
                ..
            }
        ));

        // Switch to HighStereoOnly: stops InputKeeper WITHOUT sending btfo=0!
        ctrl.set_config(AirpodsHfpConfig {
            mode: AirpodsHfpMode::HighStereoOnly,
            idle_timeout_secs: 600,
        });
        ctrl.wait_until_idle_for_test();
        assert!(matches!(
            ctrl.status(),
            AirpodsHfpStatus::ActiveHighStereo48k {
                instant_mic_holding: false,
                ..
            }
        ));
        assert!(
            !world
                .lock()
                .events
                .contains(&MockEvent::SetBtfo(100, FORMAT_A2DP)),
            "switching InstantMic -> HighStereoOnly must keep btfo=1 active"
        );

        ctrl.shutdown_sync();
    }

    #[test]
    fn idle_timeout_pauses_back_to_a2dp_and_note_activity_wakes_immediately() {
        let world = Arc::new(Mutex::new(MockWorld::new_airpods_pro_3()));
        let ctrl = AirpodsHighStereoController::with_backends(
            AirpodsHfpConfig {
                mode: AirpodsHfpMode::HighStereoInstantMic,
                idle_timeout_secs: 1,
            },
            Arc::new(MockBackend {
                world: Arc::clone(&world),
            }),
            Arc::new(MockInputKeeper::new(Arc::clone(&world))),
            fast_timing(),
        );
        ctrl.wait_until_idle_for_test();
        assert!(matches!(
            ctrl.status(),
            AirpodsHfpStatus::ActiveHighStereo48k {
                instant_mic_holding: true,
                ..
            }
        ));

        // Wait past the 1-second idle timeout -> should cleanly release back to A2DP!
        thread::sleep(Duration::from_millis(1120));
        ctrl.wait_until_idle_for_test();
        assert_eq!(ctrl.status(), AirpodsHfpStatus::Off);
        assert_eq!(
            world.lock().devices.get(&100).unwrap().profile,
            Some(PROFILE_A2DP)
        );

        // Dictation activity wakes High Stereo + Instant Mic right back up!
        ctrl.note_dictation_activity();
        ctrl.wait_until_idle_for_test();
        assert!(matches!(
            ctrl.status(),
            AirpodsHfpStatus::ActiveHighStereo48k {
                instant_mic_holding: true,
                ..
            }
        ));

        // Simulate iPhone handoff ('hnet') -> reports RoutedElsewhere without fighting!
        world.lock().devices.get_mut(&100).unwrap().profile = Some(PROFILE_ROUTED_ELSEWHERE);
        ctrl.engage_now();
        ctrl.wait_until_idle_for_test();
        assert!(matches!(
            ctrl.status(),
            AirpodsHfpStatus::RoutedElsewhere { .. }
        ));

        ctrl.shutdown_sync();
    }

    #[test]
    fn macos_live_coreaudio_airpods_discovery_smoke() {
        // Safe read-only smoke test on the host Mac: initializes with Mode::Off so it never
        // modifies any live Bluetooth headset even if one were connected, and exercises real
        // CoreAudio device enumeration + CFString property reads without leaks or crashes.
        let ctrl = AirpodsHighStereoController::new(AirpodsHfpConfig {
            mode: AirpodsHfpMode::Off,
            idle_timeout_secs: 600,
        });
        assert_eq!(ctrl.status(), AirpodsHfpStatus::Off);
        let headsets = ctrl.discover_headsets();
        eprintln!(
            "[AirPods HFP live smoke] discovered {} Bluetooth headset(s): {headsets:?}",
            headsets.len()
        );
        for h in &headsets {
            assert_ne!(h.output_device_id, 0);
            assert!(!h.name.is_empty());
        }

        // If no Stereo HFP headset is connected right now, enabling HighStereoInstantMic
        // safely settles in NoSupportedHeadset without error.
        if !headsets.iter().any(|h| h.stereo_hfp_supported) {
            ctrl.set_config(AirpodsHfpConfig::default());
            ctrl.wait_until_idle_for_test();
            assert_eq!(ctrl.status(), AirpodsHfpStatus::NoSupportedHeadset);
        }

        ctrl.shutdown_sync();
    }
}
