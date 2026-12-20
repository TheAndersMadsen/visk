//! Native macOS CoreAudio media ducking with smooth volume ramps and panic-safe RAII restore.

use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tracing::{debug, trace, warn};

use crate::AudioError;

/// Default fade duration in milliseconds for smooth ducking & restoration ramps.
pub const DEFAULT_DUCK_FADE_MS: u64 = 60;

/// Hardware transport classification for the default output audio device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputTransport {
    BuiltInSpeaker,
    BuiltInHeadphones,
    BuiltInOther,
    Bluetooth,
    Usb,
    Hdmi,
    DisplayPort,
    AirPlay,
    Virtual,
    Other(u32),
}

impl OutputTransport {
    /// Returns `true` for headphone / headset transports (wired or Bluetooth).
    pub fn is_headphones(&self) -> bool {
        matches!(self, Self::BuiltInHeadphones | Self::Bluetooth)
    }

    /// Returns `true` for built-in Mac speakers.
    pub fn is_builtin_speaker(&self) -> bool {
        matches!(self, Self::BuiltInSpeaker)
    }
}

/// Snapshot of the default system output device's volume, mute, and transport properties.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputVolumeState {
    pub device_id: u32,
    /// Scalar output volume in `0.0..=1.0`, if exposed by the device.
    pub volume: Option<f32>,
    /// Current mute state, if exposed by the device.
    pub is_muted: Option<bool>,
    /// Whether scalar output volume can be modified programmatically.
    pub volume_settable: bool,
    /// Whether mute state can be modified programmatically.
    pub mute_settable: bool,
    /// Output hardware transport (built-in speaker, wired headphones, Bluetooth, HDMI, etc.).
    pub transport: OutputTransport,
}

/// Queries the current macOS default output audio device's volume, mute state, and transport.
///
/// Strictly read-only — never modifies system volume or mute state.
pub fn query_default_output_state() -> Result<OutputVolumeState, AudioError> {
    #[cfg(target_os = "macos")]
    {
        macos::query_default_output_state_impl()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(AudioError::CoreAudio {
            context: "CoreAudio ducking is only available on macOS".into(),
            status: -1,
        })
    }
}

/// Strategy used to control a device's scalar volume.
#[derive(Debug, Clone, PartialEq)]
enum VolumeControlMode {
    /// `kAudioHardwareServiceDeviceProperty_VirtualMainVolume` (`'vmvc'`) on main element.
    VirtualMain,
    /// `kAudioDevicePropertyVolumeScalar` (`'volm'`) on main element (0).
    MainScalar,
    /// Per-channel `kAudioDevicePropertyVolumeScalar` (`'volm'`) preserving L/R balance.
    ChannelScalars(Vec<u32>),
}

/// Internal hardware abstraction so RAII fade + panic-unwind recovery can be unit-tested
/// deterministically without altering the host Mac's live volume.
trait DuckBackend: Send {
    fn get_channel_volumes(&self, device_id: u32, mode: &VolumeControlMode) -> Option<Vec<f32>>;
    fn set_channel_volumes(&self, device_id: u32, mode: &VolumeControlMode, volumes: &[f32])
    -> bool;
    fn get_mute(&self, device_id: u32) -> Option<bool>;
    fn set_mute(&self, device_id: u32, muted: bool) -> bool;
}

#[derive(Debug)]
struct ActiveDuckState {
    device_id: u32,
    volume_mode: Option<VolumeControlMode>,
    saved_volumes: Vec<f32>,
    ducked_volumes: Vec<f32>,
    muted_by_us: bool,
    fade_ms: u64,
}

/// Panic-safe RAII guard that smoothly ducks macOS system output audio while held
/// and **always** restores the exact original volume/mute state on [`Drop`].
///
/// If the active output device does not support scalar volume/mute control (e.g. HDMI or
/// a virtual audio router), or if the system is already muted, `AudioDuckGuard::engage`
/// safely becomes a zero-cost no-op.
pub struct AudioDuckGuard {
    active: Option<ActiveDuckState>,
    backend: Box<dyn DuckBackend>,
    restored: bool,
}

impl std::fmt::Debug for AudioDuckGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioDuckGuard")
            .field("is_active", &self.is_active())
            .field("restored", &self.restored)
            .field("active", &self.active)
            .finish()
    }
}

impl AudioDuckGuard {
    /// Smoothly ducks the default macOS output device to `target_level_percent` (0..=100)
    /// of its current volume using a 60 ms ease-out fade.
    ///
    /// - `100` (or higher): returns an inactive no-op guard.
    /// - `0`: fades volume down and mutes if supported (restoring unmute + exact volume on drop).
    /// - `1..100`: fades volume smoothly to `saved_volume * (target_level_percent / 100.0)`.
    /// - Never panics and never fails hard on HDMI/virtual devices without volume controls.
    pub fn engage(target_level_percent: u8) -> Self {
        Self::engage_with_fade(target_level_percent, DEFAULT_DUCK_FADE_MS)
    }

    /// Like [`AudioDuckGuard::engage`], with a custom fade ramp duration in milliseconds.
    pub fn engage_with_fade(target_level_percent: u8, fade_ms: u64) -> Self {
        #[cfg(target_os = "macos")]
        {
            macos::engage_macos(target_level_percent, fade_ms)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (target_level_percent, fade_ms);
            Self::noop()
        }
    }

    /// Creates an inactive no-op guard.
    pub fn noop() -> Self {
        Self {
            active: None,
            backend: Box::new(NoopBackend),
            restored: true,
        }
    }

    /// Returns `true` if this guard actively ducked or muted an output device and will
    /// restore it upon drop.
    pub fn is_active(&self) -> bool {
        self.active.is_some() && !self.restored
    }

    /// Explicitly restores the saved volume early (otherwise restored automatically on `Drop`).
    pub fn restore(mut self) {
        self.restore_inner();
    }

    fn engage_with_backend(
        device_id: u32,
        volume_mode: Option<VolumeControlMode>,
        mute_settable: bool,
        target_level_percent: u8,
        fade_ms: u64,
        backend: Box<dyn DuckBackend>,
    ) -> Self {
        if target_level_percent >= 100 {
            debug!("Audio ducking skipped (target_level_percent={target_level_percent})");
            return Self {
                active: None,
                backend,
                restored: true,
            };
        }

        // Respect user's intentional mute: never unmute or alter volume if already muted.
        if backend.get_mute(device_id) == Some(true) {
            debug!(
                device_id,
                "Audio ducking skipped because default output is already muted"
            );
            return Self {
                active: None,
                backend,
                restored: true,
            };
        }

        let ratio = (target_level_percent as f32 / 100.0).clamp(0.0, 1.0);

        let saved_volumes = volume_mode
            .as_ref()
            .and_then(|mode| backend.get_channel_volumes(device_id, mode))
            .unwrap_or_default();

        let has_volume_control = volume_mode.is_some() && !saved_volumes.is_empty();
        let max_saved = saved_volumes.iter().copied().fold(0.0f32, f32::max);

        // If device has neither usable scalar volume nor mute control (e.g. HDMI/virtual),
        // gracefully no-op with a debug log.
        if !has_volume_control && !(target_level_percent == 0 && mute_settable) {
            debug!(
                device_id,
                "Default output device does not support settable volume/mute; ducking is a no-op"
            );
            return Self {
                active: None,
                backend,
                restored: true,
            };
        }

        // If output is already effectively at zero volume and not requesting mute, nothing to duck.
        if has_volume_control && max_saved <= 0.001 && target_level_percent > 0 {
            debug!(
                device_id,
                "Default output volume is already ~0.0; skipping ducking"
            );
            return Self {
                active: None,
                backend,
                restored: true,
            };
        }

        let ducked_volumes: Vec<f32> = saved_volumes
            .iter()
            .map(|&v| (v * ratio).clamp(0.0, 1.0))
            .collect();

        // Smoothly ramp volume down before engaging mute (if target == 0).
        if let Some(mode) = &volume_mode
            && !saved_volumes.is_empty()
        {
            ramp_volumes(
                backend.as_ref(),
                device_id,
                mode,
                &saved_volumes,
                &ducked_volumes,
                fade_ms,
            );
        }

        let mut muted_by_us = false;
        if target_level_percent == 0 && mute_settable {
            if backend.set_mute(device_id, true) {
                muted_by_us = true;
            } else {
                warn!(device_id, "Failed to engage output mute during ducking");
            }
        }

        debug!(
            device_id,
            target_level_percent,
            ?saved_volumes,
            ?ducked_volumes,
            muted_by_us,
            "Engaged CoreAudio output ducking"
        );

        Self {
            active: Some(ActiveDuckState {
                device_id,
                volume_mode,
                saved_volumes,
                ducked_volumes,
                muted_by_us,
                fade_ms,
            }),
            backend,
            restored: false,
        }
    }

    fn restore_inner(&mut self) {
        if self.restored {
            return;
        }
        self.restored = true;

        let Some(state) = self.active.take() else {
            return;
        };

        if state.muted_by_us
            && !self.backend.set_mute(state.device_id, false)
        {
            debug!(
                device_id = state.device_id,
                "Failed to unmute output during duck restore (device may have disconnected)"
            );
        }

        if let Some(mode) = &state.volume_mode
            && !state.saved_volumes.is_empty()
        {
            ramp_volumes(
                self.backend.as_ref(),
                state.device_id,
                mode,
                &state.ducked_volumes,
                &state.saved_volumes,
                state.fade_ms,
            );
        }

        debug!(
            device_id = state.device_id,
            saved_volumes = ?state.saved_volumes,
            "Restored CoreAudio output volume"
        );
    }
}

impl Drop for AudioDuckGuard {
    fn drop(&mut self) {
        self.restore_inner();
    }
}

/// Ramps output channel volumes smoothly from `from` to `to` over `fade_ms` using a
/// smoothstep curve, always ending with an exact write of `to`.
fn ramp_volumes(
    backend: &dyn DuckBackend,
    device_id: u32,
    mode: &VolumeControlMode,
    from: &[f32],
    to: &[f32],
    fade_ms: u64,
) {
    if from.len() != to.len() || to.is_empty() {
        return;
    }

    let steps: usize = if fade_ms == 0 {
        1
    } else {
        ((fade_ms / 10).clamp(2, 16)) as usize
    };
    let step_delay = if steps > 1 {
        Duration::from_millis((fade_ms / (steps as u64)).max(1))
    } else {
        Duration::ZERO
    };

    let mut scratch = vec![0.0f32; to.len()];
    for step in 1..=steps {
        let t = (step as f32) / (steps as f32);
        // Smoothstep ease-in-out curve for click-free perceptual transitions.
        let eased = t * t * (3.0 - 2.0 * t);

        if step == steps {
            scratch.copy_from_slice(to);
        } else {
            for i in 0..to.len() {
                scratch[i] = (from[i] + (to[i] - from[i]) * eased).clamp(0.0, 1.0);
            }
        }

        if !backend.set_channel_volumes(device_id, mode, &scratch) {
            trace!(
                device_id,
                step, "Stopping volume ramp early (device rejected write)"
            );
            return;
        }

        if step < steps && !step_delay.is_zero() {
            thread::sleep(step_delay);
        }
    }
}

struct NoopBackend;

impl DuckBackend for NoopBackend {
    fn get_channel_volumes(&self, _device_id: u32, _mode: &VolumeControlMode) -> Option<Vec<f32>> {
        None
    }
    fn set_channel_volumes(
        &self,
        _device_id: u32,
        _mode: &VolumeControlMode,
        _volumes: &[f32],
    ) -> bool {
        false
    }
    fn get_mute(&self, _device_id: u32) -> Option<bool> {
        None
    }
    fn set_mute(&self, _device_id: u32, _muted: bool) -> bool {
        false
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr;

    use tracing::debug;

    use super::{
        AudioDuckGuard, DuckBackend, OutputTransport, OutputVolumeState, VolumeControlMode,
    };
    use crate::AudioError;

    type AudioObjectID = u32;
    type AudioObjectPropertySelector = u32;
    type AudioObjectPropertyScope = u32;
    type AudioObjectPropertyElement = u32;
    type OSStatus = i32;

    const K_AUDIO_OBJECT_UNKNOWN: AudioObjectID = 0;
    const K_AUDIO_OBJECT_SYSTEM_OBJECT: AudioObjectID = 1;
    const K_AUDIO_HARDWARE_NO_ERROR: OSStatus = 0;

    const fn fourcc(bytes: &[u8; 4]) -> u32 {
        u32::from_be_bytes(*bytes)
    }

    const K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL: AudioObjectPropertyScope = fourcc(b"glob");
    const K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT: AudioObjectPropertyScope = fourcc(b"outp");
    const K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN: AudioObjectPropertyElement = 0;

    const K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE: AudioObjectPropertySelector =
        fourcc(b"dOut");
    const K_AUDIO_HARDWARE_SERVICE_DEVICE_PROPERTY_VIRTUAL_MAIN_VOLUME:
        AudioObjectPropertySelector = fourcc(b"vmvc");
    const K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR: AudioObjectPropertySelector = fourcc(b"volm");
    const K_AUDIO_DEVICE_PROPERTY_MUTE: AudioObjectPropertySelector = fourcc(b"mute");
    const K_AUDIO_DEVICE_PROPERTY_TRANSPORT_TYPE: AudioObjectPropertySelector = fourcc(b"tran");
    const K_AUDIO_DEVICE_PROPERTY_DATA_SOURCE: AudioObjectPropertySelector = fourcc(b"ssrc");
    const K_AUDIO_DEVICE_PROPERTY_PREFERRED_CHANNELS_FOR_STEREO: AudioObjectPropertySelector =
        fourcc(b"dch2");

    // Common CoreAudio transport type FourCCs (from CoreAudio/AudioHardwareBase.h)
    const TRANSPORT_BUILTIN: u32 = fourcc(b"bltn");
    const TRANSPORT_VIRTUAL: u32 = fourcc(b"virt");
    const TRANSPORT_USB: u32 = fourcc(b"usb ");
    const TRANSPORT_BLUETOOTH: u32 = fourcc(b"blue");
    const TRANSPORT_BLUETOOTH_LE: u32 = fourcc(b"blea");
    const TRANSPORT_HDMI: u32 = fourcc(b"hdmi");
    const TRANSPORT_DISPLAYPORT: u32 = fourcc(b"dprt");
    const TRANSPORT_AIRPLAY: u32 = fourcc(b"airp");

    // Common Apple Built-in Output data source FourCCs
    const DATA_SOURCE_INTERNAL_SPEAKER: u32 = fourcc(b"ispk");
    const DATA_SOURCE_HEADPHONES: u32 = fourcc(b"hdpn");

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct AudioObjectPropertyAddress {
        m_selector: AudioObjectPropertySelector,
        m_scope: AudioObjectPropertyScope,
        m_element: AudioObjectPropertyElement,
    }

    unsafe extern "C" {
        fn AudioObjectHasProperty(
            in_object_id: AudioObjectID,
            in_address: *const AudioObjectPropertyAddress,
        ) -> u8;

        fn AudioObjectIsPropertySettable(
            in_object_id: AudioObjectID,
            in_address: *const AudioObjectPropertyAddress,
            out_is_settable: *mut u8,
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
    }

    fn has_property(object_id: AudioObjectID, addr: &AudioObjectPropertyAddress) -> bool {
        // SAFETY: `addr` points to a valid `AudioObjectPropertyAddress`.
        unsafe { AudioObjectHasProperty(object_id, addr) != 0 }
    }

    fn is_property_settable(object_id: AudioObjectID, addr: &AudioObjectPropertyAddress) -> bool {
        if !has_property(object_id, addr) {
            return false;
        }
        let mut settable: u8 = 0;
        // SAFETY: `addr` and `settable` are valid pointers with matching types.
        let status = unsafe { AudioObjectIsPropertySettable(object_id, addr, &mut settable) };
        status == K_AUDIO_HARDWARE_NO_ERROR && settable != 0
    }

    fn get_property<T: Copy>(
        object_id: AudioObjectID,
        addr: &AudioObjectPropertyAddress,
    ) -> Result<T, OSStatus> {
        if !has_property(object_id, addr) {
            return Err(-1);
        }
        let mut value = std::mem::MaybeUninit::<T>::uninit();
        let mut size = size_of::<T>() as u32;
        // SAFETY: `out_data` has size `size_of::<T>()` and is valid for writes.
        let status = unsafe {
            AudioObjectGetPropertyData(
                object_id,
                addr,
                0,
                ptr::null(),
                &mut size,
                value.as_mut_ptr().cast::<c_void>(),
            )
        };
        if status == K_AUDIO_HARDWARE_NO_ERROR && size as usize == size_of::<T>() {
            // SAFETY: CoreAudio wrote a complete `T` value and reported `noErr`.
            Ok(unsafe { value.assume_init() })
        } else {
            Err(status)
        }
    }

    fn set_property<T: Copy>(
        object_id: AudioObjectID,
        addr: &AudioObjectPropertyAddress,
        value: T,
    ) -> Result<(), OSStatus> {
        let size = size_of::<T>() as u32;
        // SAFETY: `value` is a valid stack value of size `size_of::<T>()`.
        let status = unsafe {
            AudioObjectSetPropertyData(
                object_id,
                addr,
                0,
                ptr::null(),
                size,
                (&value as *const T).cast::<c_void>(),
            )
        };
        if status == K_AUDIO_HARDWARE_NO_ERROR {
            Ok(())
        } else {
            Err(status)
        }
    }

    fn default_output_device_id() -> Result<AudioObjectID, AudioError> {
        let addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        let device_id: AudioObjectID = get_property(K_AUDIO_OBJECT_SYSTEM_OBJECT, &addr).map_err(
            |status| AudioError::CoreAudio {
                context: "failed to query default output device".into(),
                status,
            },
        )?;
        if device_id == K_AUDIO_OBJECT_UNKNOWN {
            return Err(AudioError::NoOutputDevice);
        }
        Ok(device_id)
    }

    fn query_transport(device_id: AudioObjectID) -> OutputTransport {
        let addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_DEVICE_PROPERTY_TRANSPORT_TYPE,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        let raw = get_property::<u32>(device_id, &addr).unwrap_or(0);
        match raw {
            TRANSPORT_BUILTIN => {
                let src_addr = AudioObjectPropertyAddress {
                    m_selector: K_AUDIO_DEVICE_PROPERTY_DATA_SOURCE,
                    m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                    m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
                };
                match get_property::<u32>(device_id, &src_addr) {
                    Ok(DATA_SOURCE_INTERNAL_SPEAKER) => OutputTransport::BuiltInSpeaker,
                    Ok(DATA_SOURCE_HEADPHONES) => OutputTransport::BuiltInHeadphones,
                    _ => OutputTransport::BuiltInOther,
                }
            }
            TRANSPORT_BLUETOOTH | TRANSPORT_BLUETOOTH_LE => OutputTransport::Bluetooth,
            TRANSPORT_USB => OutputTransport::Usb,
            TRANSPORT_HDMI => OutputTransport::Hdmi,
            TRANSPORT_DISPLAYPORT => OutputTransport::DisplayPort,
            TRANSPORT_AIRPLAY => OutputTransport::AirPlay,
            TRANSPORT_VIRTUAL => OutputTransport::Virtual,
            other => OutputTransport::Other(other),
        }
    }

    fn detect_volume_control(device_id: AudioObjectID) -> (Option<VolumeControlMode>, bool) {
        // 1. Prefer VirtualMainVolume ('vmvc') — best support across Apple Silicon speakers,
        //    AirPods/Bluetooth, and USB DACs while maintaining relative L/R balance.
        let vmvc = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_HARDWARE_SERVICE_DEVICE_PROPERTY_VIRTUAL_MAIN_VOLUME,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        if has_property(device_id, &vmvc) {
            let settable = is_property_settable(device_id, &vmvc);
            return (Some(VolumeControlMode::VirtualMain), settable);
        }

        // 2. Fallback to main-element VolumeScalar ('volm', element 0).
        let main_vol = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        if has_property(device_id, &main_vol) {
            let settable = is_property_settable(device_id, &main_vol);
            return (Some(VolumeControlMode::MainScalar), settable);
        }

        // 3. Fallback to preferred stereo pair (or channels [1, 2]) scalar controls.
        let stereo_addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_DEVICE_PROPERTY_PREFERRED_CHANNELS_FOR_STEREO,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        let candidates: Vec<u32> = get_property::<[u32; 2]>(device_id, &stereo_addr)
            .map(|pair| {
                if pair[0] == pair[1] {
                    vec![pair[0]]
                } else {
                    vec![pair[0], pair[1]]
                }
            })
            .unwrap_or_else(|_| vec![1, 2]);

        let available: Vec<u32> = candidates
            .into_iter()
            .filter(|&ch| {
                let addr = AudioObjectPropertyAddress {
                    m_selector: K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR,
                    m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                    m_element: ch,
                };
                has_property(device_id, &addr)
            })
            .collect();

        if !available.is_empty() {
            let all_settable = available.iter().all(|&ch| {
                let addr = AudioObjectPropertyAddress {
                    m_selector: K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR,
                    m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                    m_element: ch,
                };
                is_property_settable(device_id, &addr)
            });
            return (Some(VolumeControlMode::ChannelScalars(available)), all_settable);
        }

        (None, false)
    }

    fn mute_elements(device_id: AudioObjectID) -> Vec<u32> {
        let main = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_DEVICE_PROPERTY_MUTE,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        if has_property(device_id, &main) {
            return vec![K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN];
        }
        let mut chs = Vec::new();
        for ch in [1u32, 2u32] {
            let addr = AudioObjectPropertyAddress {
                m_selector: K_AUDIO_DEVICE_PROPERTY_MUTE,
                m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                m_element: ch,
            };
            if has_property(device_id, &addr) {
                chs.push(ch);
            }
        }
        chs
    }

    fn is_mute_settable(device_id: AudioObjectID) -> bool {
        let elements = mute_elements(device_id);
        !elements.is_empty()
            && elements.iter().all(|&el| {
                let addr = AudioObjectPropertyAddress {
                    m_selector: K_AUDIO_DEVICE_PROPERTY_MUTE,
                    m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                    m_element: el,
                };
                is_property_settable(device_id, &addr)
            })
    }

    struct CoreAudioBackend;

    impl DuckBackend for CoreAudioBackend {
        fn get_channel_volumes(
            &self,
            device_id: u32,
            mode: &VolumeControlMode,
        ) -> Option<Vec<f32>> {
            match mode {
                VolumeControlMode::VirtualMain => {
                    let addr = AudioObjectPropertyAddress {
                        m_selector: K_AUDIO_HARDWARE_SERVICE_DEVICE_PROPERTY_VIRTUAL_MAIN_VOLUME,
                        m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                        m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
                    };
                    get_property::<f32>(device_id, &addr)
                        .ok()
                        .map(|v| vec![v.clamp(0.0, 1.0)])
                }
                VolumeControlMode::MainScalar => {
                    let addr = AudioObjectPropertyAddress {
                        m_selector: K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR,
                        m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                        m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
                    };
                    get_property::<f32>(device_id, &addr)
                        .ok()
                        .map(|v| vec![v.clamp(0.0, 1.0)])
                }
                VolumeControlMode::ChannelScalars(channels) => {
                    let mut out = Vec::with_capacity(channels.len());
                    for &ch in channels {
                        let addr = AudioObjectPropertyAddress {
                            m_selector: K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR,
                            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                            m_element: ch,
                        };
                        let v = get_property::<f32>(device_id, &addr).ok()?;
                        out.push(v.clamp(0.0, 1.0));
                    }
                    Some(out)
                }
            }
        }

        fn set_channel_volumes(
            &self,
            device_id: u32,
            mode: &VolumeControlMode,
            volumes: &[f32],
        ) -> bool {
            match mode {
                VolumeControlMode::VirtualMain => {
                    let Some(&v) = volumes.first() else {
                        return false;
                    };
                    let addr = AudioObjectPropertyAddress {
                        m_selector: K_AUDIO_HARDWARE_SERVICE_DEVICE_PROPERTY_VIRTUAL_MAIN_VOLUME,
                        m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                        m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
                    };
                    set_property::<f32>(device_id, &addr, v.clamp(0.0, 1.0)).is_ok()
                }
                VolumeControlMode::MainScalar => {
                    let Some(&v) = volumes.first() else {
                        return false;
                    };
                    let addr = AudioObjectPropertyAddress {
                        m_selector: K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR,
                        m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                        m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
                    };
                    set_property::<f32>(device_id, &addr, v.clamp(0.0, 1.0)).is_ok()
                }
                VolumeControlMode::ChannelScalars(channels) => {
                    if channels.len() != volumes.len() {
                        return false;
                    }
                    let mut all_ok = true;
                    for (&ch, &v) in channels.iter().zip(volumes.iter()) {
                        let addr = AudioObjectPropertyAddress {
                            m_selector: K_AUDIO_DEVICE_PROPERTY_VOLUME_SCALAR,
                            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                            m_element: ch,
                        };
                        if set_property::<f32>(device_id, &addr, v.clamp(0.0, 1.0)).is_err() {
                            all_ok = false;
                        }
                    }
                    all_ok
                }
            }
        }

        fn get_mute(&self, device_id: u32) -> Option<bool> {
            let elements = mute_elements(device_id);
            if elements.is_empty() {
                return None;
            }
            let mut any_muted = false;
            let mut read_any = false;
            for el in elements {
                let addr = AudioObjectPropertyAddress {
                    m_selector: K_AUDIO_DEVICE_PROPERTY_MUTE,
                    m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                    m_element: el,
                };
                if let Ok(val) = get_property::<u32>(device_id, &addr) {
                    read_any = true;
                    if val != 0 {
                        any_muted = true;
                    }
                }
            }
            read_any.then_some(any_muted)
        }

        fn set_mute(&self, device_id: u32, muted: bool) -> bool {
            let elements = mute_elements(device_id);
            if elements.is_empty() {
                return false;
            }
            let val: u32 = if muted { 1 } else { 0 };
            let mut all_ok = true;
            for el in elements {
                let addr = AudioObjectPropertyAddress {
                    m_selector: K_AUDIO_DEVICE_PROPERTY_MUTE,
                    m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
                    m_element: el,
                };
                if set_property::<u32>(device_id, &addr, val).is_err() {
                    all_ok = false;
                }
            }
            all_ok
        }
    }

    pub(super) fn query_default_output_state_impl() -> Result<OutputVolumeState, AudioError> {
        let device_id = default_output_device_id()?;
        let transport = query_transport(device_id);
        let (mode, volume_settable) = detect_volume_control(device_id);
        let backend = CoreAudioBackend;

        let volume = mode.as_ref().and_then(|m| {
            let vals = backend.get_channel_volumes(device_id, m)?;
            if vals.is_empty() {
                None
            } else {
                Some(vals.iter().sum::<f32>() / (vals.len() as f32))
            }
        });
        let is_muted = backend.get_mute(device_id);
        let mute_settable = is_mute_settable(device_id);

        Ok(OutputVolumeState {
            device_id,
            volume,
            is_muted,
            volume_settable,
            mute_settable,
            transport,
        })
    }

    pub(super) fn engage_macos(target_level_percent: u8, fade_ms: u64) -> AudioDuckGuard {
        let device_id = match default_output_device_id() {
            Ok(id) => id,
            Err(e) => {
                debug!("CoreAudio default output unavailable for ducking: {e}");
                return AudioDuckGuard::noop();
            }
        };

        let (mode, volume_settable) = detect_volume_control(device_id);
        let usable_mode = if volume_settable { mode } else { None };
        let mute_settable = is_mute_settable(device_id);

        AudioDuckGuard::engage_with_backend(
            device_id,
            usable_mode,
            mute_settable,
            target_level_percent,
            fade_ms,
            Box::new(CoreAudioBackend),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::*;

    #[derive(Debug, Default)]
    struct MockState {
        volumes: Vec<f32>,
        muted: Option<bool>,
        volume_writes: Vec<Vec<f32>>,
        mute_writes: Vec<bool>,
        reject_writes: bool,
    }

    struct MockBackend {
        state: Arc<Mutex<MockState>>,
    }

    impl DuckBackend for MockBackend {
        fn get_channel_volumes(
            &self,
            _device_id: u32,
            _mode: &VolumeControlMode,
        ) -> Option<Vec<f32>> {
            let s = self.state.lock();
            if s.volumes.is_empty() {
                None
            } else {
                Some(s.volumes.clone())
            }
        }

        fn set_channel_volumes(
            &self,
            _device_id: u32,
            _mode: &VolumeControlMode,
            volumes: &[f32],
        ) -> bool {
            let mut s = self.state.lock();
            if s.reject_writes {
                return false;
            }
            s.volumes = volumes.to_vec();
            s.volume_writes.push(volumes.to_vec());
            true
        }

        fn get_mute(&self, _device_id: u32) -> Option<bool> {
            self.state.lock().muted
        }

        fn set_mute(&self, _device_id: u32, muted: bool) -> bool {
            let mut s = self.state.lock();
            if s.reject_writes {
                return false;
            }
            s.muted = Some(muted);
            s.mute_writes.push(muted);
            true
        }
    }

    #[test]
    fn mock_duck_ramps_down_and_restores_exact_volume_on_drop() {
        let state = Arc::new(Mutex::new(MockState {
            volumes: vec![0.80],
            muted: Some(false),
            ..Default::default()
        }));

        {
            let guard = AudioDuckGuard::engage_with_backend(
                42,
                Some(VolumeControlMode::VirtualMain),
                true,
                25, // duck to 25% of 0.80 => 0.20
                20, // fast 20ms ramp for test
                Box::new(MockBackend {
                    state: Arc::clone(&state),
                }),
            );
            assert!(guard.is_active());
            let s = state.lock();
            assert!((s.volumes[0] - 0.20).abs() < 1e-5);
            assert!(s.volume_writes.len() >= 2, "expected smooth multi-step ramp");
            assert_eq!(s.muted, Some(false));
        }

        // After Drop, exact original volume 0.80 must be restored.
        let s = state.lock();
        assert!((s.volumes[0] - 0.80).abs() < 1e-6);
        assert_eq!(s.muted, Some(false));
    }

    #[test]
    fn mock_duck_restores_exact_volume_even_on_panic_unwind() {
        let state = Arc::new(Mutex::new(MockState {
            volumes: vec![0.75, 0.50], // asymmetric L/R stereo balance
            muted: Some(false),
            ..Default::default()
        }));

        let state_ref = Arc::clone(&state);
        let state_check = Arc::clone(&state);
        let res = catch_unwind(AssertUnwindSafe(move || {
            let _guard = AudioDuckGuard::engage_with_backend(
                7,
                Some(VolumeControlMode::ChannelScalars(vec![1, 2])),
                true,
                0, // duck to 0% + mute
                10,
                Box::new(MockBackend { state: state_ref }),
            );
            assert_eq!(state_check.lock().muted, Some(true));
            panic!("simulated dictation pipeline panic");
        }));
        assert!(res.is_err());

        let s = state.lock();
        assert_eq!(s.muted, Some(false), "must unmute during unwind");
        assert!((s.volumes[0] - 0.75).abs() < 1e-6);
        assert!((s.volumes[1] - 0.50).abs() < 1e-6);
    }

    #[test]
    fn mock_duck_skips_if_already_muted_or_unsupported_device() {
        // Already muted -> must remain muted and untouched.
        let muted_state = Arc::new(Mutex::new(MockState {
            volumes: vec![0.60],
            muted: Some(true),
            ..Default::default()
        }));
        {
            let guard = AudioDuckGuard::engage_with_backend(
                10,
                Some(VolumeControlMode::VirtualMain),
                true,
                20,
                10,
                Box::new(MockBackend {
                    state: Arc::clone(&muted_state),
                }),
            );
            assert!(!guard.is_active());
        }
        assert_eq!(muted_state.lock().muted, Some(true));
        assert!(muted_state.lock().volume_writes.is_empty());

        // Unsupported HDMI/virtual device -> graceful no-op.
        let hdmi_state = Arc::new(Mutex::new(MockState::default()));
        {
            let guard = AudioDuckGuard::engage_with_backend(
                11,
                None,
                false,
                20,
                10,
                Box::new(MockBackend {
                    state: Arc::clone(&hdmi_state),
                }),
            );
            assert!(!guard.is_active());
        }
        assert!(hdmi_state.lock().volume_writes.is_empty());
    }
}
