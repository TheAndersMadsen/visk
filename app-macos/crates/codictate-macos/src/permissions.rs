//! macOS Permissions Doctor & System Settings Deep-Link Launchers.
//!
//! Queries native macOS TCC / Quartz / AVFoundation permission APIs without spawning
//! subprocesses and provides exact `x-apple.systempreferences:` deep links for
//! Accessibility, Input Monitoring, Microphone, and Automation panes.

use serde::{Deserialize, Serialize};

use crate::MacosError;

/// Active macOS system microphone DSP mode (`AVCaptureDevice.activeMicrophoneMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MacosMicMode {
    #[default]
    Standard,
    WideSpectrum,
    VoiceIsolation,
    Unknown,
}

impl MacosMicMode {
    pub const fn from_raw(raw: isize) -> Self {
        match raw {
            0 => Self::Standard,
            1 => Self::WideSpectrum,
            2 => Self::VoiceIsolation,
            _ => Self::Unknown,
        }
    }

    pub const fn is_voice_isolation(self) -> bool {
        matches!(self, Self::VoiceIsolation)
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::WideSpectrum => "Wide Spectrum",
            Self::VoiceIsolation => "Voice Isolation",
            Self::Unknown => "Unknown",
        }
    }
}

/// Authorization state for macOS Microphone access (`AVAuthorizationStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicAuthStatus {
    NotDetermined,
    Restricted,
    Denied,
    Authorized,
    Unknown,
}

impl MicAuthStatus {
    /// Returns `true` only when microphone capture is explicitly authorized.
    pub fn is_authorized(self) -> bool {
        matches!(self, Self::Authorized)
    }

    fn from_raw(status: isize) -> Self {
        match status {
            0 => Self::NotDetermined,
            1 => Self::Restricted,
            2 => Self::Denied,
            3 => Self::Authorized,
            _ => Self::Unknown,
        }
    }
}

/// Snapshot of all macOS privacy permissions required by Codictate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionStatus {
    /// Accessibility trust (`AXIsProcessTrusted`) — required for on-screen context,
    /// direct AX insertion, post-paste observation, and synthetic `Cmd+V`.
    pub accessibility: bool,
    /// Input Monitoring trust (`CGPreflightListenEventAccess`) — required for the
    /// listen-only global `CGEventTap` hotkey engine.
    pub input_monitoring: bool,
    /// Microphone permission (`AVCaptureDevice.authorizationStatusForMediaType(.audio)`).
    pub microphone: MicAuthStatus,
}

impl PermissionStatus {
    /// Performs a fast, read-only, non-prompting check of all required macOS permissions.
    pub fn check() -> Self {
        Self {
            accessibility: check_accessibility(false),
            input_monitoring: check_input_monitoring(),
            microphone: check_microphone(),
        }
    }

    /// Returns `true` when Accessibility, Input Monitoring, and Microphone are all granted.
    pub fn all_granted(&self) -> bool {
        self.accessibility && self.input_monitoring && self.microphone.is_authorized()
    }

    /// Lists System Settings panes corresponding to any currently missing permissions.
    pub fn missing_panes(&self) -> Vec<PermissionPane> {
        let mut missing = Vec::new();
        if !self.accessibility {
            missing.push(PermissionPane::Accessibility);
        }
        if !self.input_monitoring {
            missing.push(PermissionPane::InputMonitoring);
        }
        if !self.microphone.is_authorized() {
            missing.push(PermissionPane::Microphone);
        }
        missing
    }
}

/// macOS Privacy & Security System Settings panes that Codictate can deep-link to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionPane {
    Accessibility,
    InputMonitoring,
    Microphone,
    Automation,
}

impl PermissionPane {
    /// Exact `x-apple.systempreferences:` deep-link URL for macOS System Settings.
    pub const fn settings_url(self) -> &'static str {
        match self {
            Self::Accessibility => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
            }
            Self::InputMonitoring => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
            }
            Self::Microphone => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
            }
            Self::Automation => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Automation"
            }
        }
    }

    /// Human-readable pane label suitable for onboarding / diagnostics UI.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Accessibility => "Accessibility",
            Self::InputMonitoring => "Input Monitoring",
            Self::Microphone => "Microphone",
            Self::Automation => "Automation",
        }
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::*;
    use block2::RcBlock;
    use core_foundation::base::TCFType;
    use core_foundation::boolean::CFBoolean;
    use core_foundation::dictionary::{CFDictionary, CFDictionaryRef};
    use core_foundation::string::{CFString, CFStringRef};
    use objc2::rc::autoreleasepool;
    use objc2::runtime::{AnyClass, Bool};
    use objc2::{msg_send, sel};
    use objc2_app_kit::NSWorkspace;
    use objc2_foundation::{NSString, NSURL};
    use parking_lot::Mutex;

    unsafe extern "C" {
        static kAXTrustedCheckOptionPrompt: CFStringRef;
        fn AXIsProcessTrusted() -> u8;
        fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> u8;

        fn CGPreflightListenEventAccess() -> bool;
        fn CGRequestListenEventAccess() -> bool;
        fn CGPreflightPostEventAccess() -> bool;

        static AVMediaTypeAudio: *const NSString;
    }

    pub fn check_accessibility(prompt: bool) -> bool {
        if !prompt {
            return unsafe { AXIsProcessTrusted() != 0 };
        }

        unsafe {
            let key_ref = kAXTrustedCheckOptionPrompt;
            if key_ref.is_null() {
                return AXIsProcessTrusted() != 0;
            }
            let key = CFString::wrap_under_get_rule(key_ref);
            let value = CFBoolean::true_value();
            let options = CFDictionary::from_CFType_pairs(&[(key, value)]);
            AXIsProcessTrustedWithOptions(options.as_concrete_TypeRef()) != 0
        }
    }

    pub fn check_input_monitoring() -> bool {
        unsafe { CGPreflightListenEventAccess() }
    }

    pub fn request_input_monitoring() -> bool {
        unsafe { CGRequestListenEventAccess() }
    }

    pub fn check_post_event_access() -> bool {
        unsafe { CGPreflightPostEventAccess() }
    }

    fn audio_media_type_ref() -> Option<&'static NSString> {
        unsafe { AVMediaTypeAudio.as_ref() }
    }

    pub fn check_microphone() -> MicAuthStatus {
        autoreleasepool(|_| {
            let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
                tracing::warn!("AVCaptureDevice class unavailable");
                return MicAuthStatus::Unknown;
            };

            let fallback;
            let media_type: &NSString = match audio_media_type_ref() {
                Some(mt) => mt,
                None => {
                    fallback = NSString::from_str("soun");
                    &fallback
                }
            };

            let raw_status: isize =
                unsafe { msg_send![cls, authorizationStatusForMediaType: media_type] };
            MicAuthStatus::from_raw(raw_status)
        })
    }

    pub fn request_microphone<F>(on_complete: F) -> bool
    where
        F: FnOnce(bool) + Send + 'static,
    {
        autoreleasepool(|_| {
            let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
                tracing::warn!("AVCaptureDevice class unavailable");
                return false;
            };

            let fallback;
            let media_type: &NSString = match audio_media_type_ref() {
                Some(mt) => mt,
                None => {
                    fallback = NSString::from_str("soun");
                    &fallback
                }
            };

            let cb_slot = Mutex::new(Some(on_complete));
            let block = RcBlock::new(move |granted: Bool| {
                if let Some(cb) = cb_slot.lock().take() {
                    cb(granted.as_bool());
                }
            });

            unsafe {
                let _: () = msg_send![
                    cls,
                    requestAccessForMediaType: media_type,
                    completionHandler: &*block
                ];
            }
            true
        })
    }

    pub fn active_microphone_mode() -> MacosMicMode {
        autoreleasepool(|_| {
            let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
                return MacosMicMode::Unknown;
            };
            let responds: Bool =
                unsafe { msg_send![cls, respondsToSelector: sel!(activeMicrophoneMode)] };
            if !responds.as_bool() {
                return MacosMicMode::Unknown;
            }
            let raw: isize = unsafe { msg_send![cls, activeMicrophoneMode] };
            MacosMicMode::from_raw(raw)
        })
    }

    pub fn show_microphone_mode_picker() -> bool {
        let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
            return false;
        };
        let responds: Bool =
            unsafe { msg_send![cls, respondsToSelector: sel!(showSystemUserInterface:)] };
        if !responds.as_bool() {
            return false;
        }
        // AVCaptureSystemUserInterfaceMicrophoneModes = 2 (non-blocking Apple system UI).
        dispatch2::DispatchQueue::main().exec_async(move || {
            autoreleasepool(|_| {
                if let Some(c) = AnyClass::get(c"AVCaptureDevice") {
                    unsafe {
                        let _: () = msg_send![c, showSystemUserInterface: 2isize];
                    }
                }
            });
        });
        true
    }

    pub fn open_system_settings(pane: PermissionPane) -> Result<(), MacosError> {
        let url_str = pane.settings_url();
        autoreleasepool(|_| {
            let ns_url_str = NSString::from_str(url_str);
            let Some(url) = NSURL::URLWithString(&ns_url_str) else {
                return Err(MacosError::OpenSettingsFailed(url_str.to_string()));
            };
            let workspace = NSWorkspace::sharedWorkspace();
            if workspace.openURL(&url) {
                Ok(())
            } else {
                Err(MacosError::OpenSettingsFailed(url_str.to_string()))
            }
        })
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::*;

    pub fn check_accessibility(_prompt: bool) -> bool {
        false
    }

    pub fn check_input_monitoring() -> bool {
        false
    }

    pub fn request_input_monitoring() -> bool {
        false
    }

    pub fn check_post_event_access() -> bool {
        false
    }

    pub fn check_microphone() -> MicAuthStatus {
        MicAuthStatus::Unknown
    }

    pub fn request_microphone<F>(_on_complete: F) -> bool
    where
        F: FnOnce(bool) + Send + 'static,
    {
        false
    }

    pub fn active_microphone_mode() -> MacosMicMode {
        MacosMicMode::Unknown
    }

    pub fn show_microphone_mode_picker() -> bool {
        false
    }

    pub fn open_system_settings(_pane: PermissionPane) -> Result<(), MacosError> {
        Err(MacosError::UnsupportedPlatform)
    }
}

/// Checks whether the current process is trusted for macOS Accessibility (`AXIsProcessTrusted`).
///
/// When `prompt` is `true`, uses `AXIsProcessTrustedWithOptions` with `kAXTrustedCheckOptionPrompt`
/// to trigger the macOS Accessibility prompt if not already granted.
pub fn check_accessibility(prompt: bool) -> bool {
    imp::check_accessibility(prompt)
}

/// Checks whether the current process has Input Monitoring access (`CGPreflightListenEventAccess`).
pub fn check_input_monitoring() -> bool {
    imp::check_input_monitoring()
}

/// Requests Input Monitoring access (`CGRequestListenEventAccess`), potentially prompting the user.
pub fn request_input_monitoring() -> bool {
    imp::request_input_monitoring()
}

/// Checks whether the current process has event posting access (`CGPreflightPostEventAccess`).
pub fn check_post_event_access() -> bool {
    imp::check_post_event_access()
}

/// Checks current Microphone authorization status via `AVCaptureDevice`.
pub fn check_microphone() -> MicAuthStatus {
    imp::check_microphone()
}

/// Requests Microphone permission asynchronously via `AVCaptureDevice`.
///
/// Returns `true` if the OS request was dispatched to AVFoundation.
pub fn request_microphone<F>(on_complete: F) -> bool
where
    F: FnOnce(bool) + Send + 'static,
{
    imp::request_microphone(on_complete)
}

/// Queries the active macOS system microphone DSP mode (`[AVCaptureDevice activeMicrophoneMode]`).
pub fn active_microphone_mode() -> MacosMicMode {
    imp::active_microphone_mode()
}

/// Presents Apple's native macOS Microphone Modes picker (`[AVCaptureDevice showSystemUserInterface:2]`),
/// letting the user switch from Voice Isolation to Standard or Wide Spectrum in one click.
pub fn show_microphone_mode_picker() -> bool {
    imp::show_microphone_mode_picker()
}

/// Opens macOS System Settings directly to the given privacy permission pane.
pub fn open_system_settings(pane: PermissionPane) -> Result<(), MacosError> {
    imp::open_system_settings(pane)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_urls_match_apple_privacy_anchors() {
        assert_eq!(
            PermissionPane::Accessibility.settings_url(),
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
        );
        assert_eq!(
            PermissionPane::InputMonitoring.settings_url(),
            "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
        );
        assert_eq!(
            PermissionPane::Microphone.settings_url(),
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
        );
        assert_eq!(
            PermissionPane::Automation.settings_url(),
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Automation"
        );
    }

    #[test]
    fn permission_status_missing_panes_logic() {
        let none = PermissionStatus {
            accessibility: false,
            input_monitoring: false,
            microphone: MicAuthStatus::Denied,
        };
        assert!(!none.all_granted());
        assert_eq!(
            none.missing_panes(),
            vec![
                PermissionPane::Accessibility,
                PermissionPane::InputMonitoring,
                PermissionPane::Microphone,
            ]
        );

        let all = PermissionStatus {
            accessibility: true,
            input_monitoring: true,
            microphone: MicAuthStatus::Authorized,
        };
        assert!(all.all_granted());
        assert!(all.missing_panes().is_empty());
    }

    #[test]
    fn mic_auth_status_raw_conversion() {
        assert_eq!(MicAuthStatus::from_raw(0), MicAuthStatus::NotDetermined);
        assert_eq!(MicAuthStatus::from_raw(1), MicAuthStatus::Restricted);
        assert_eq!(MicAuthStatus::from_raw(2), MicAuthStatus::Denied);
        assert_eq!(MicAuthStatus::from_raw(3), MicAuthStatus::Authorized);
        assert_eq!(MicAuthStatus::from_raw(99), MicAuthStatus::Unknown);
        assert!(MicAuthStatus::Authorized.is_authorized());
        assert!(!MicAuthStatus::Denied.is_authorized());
    }

    #[test]
    fn macos_mic_mode_raw_conversion_and_live_query() {
        assert_eq!(MacosMicMode::from_raw(0), MacosMicMode::Standard);
        assert_eq!(MacosMicMode::from_raw(1), MacosMicMode::WideSpectrum);
        assert_eq!(MacosMicMode::from_raw(2), MacosMicMode::VoiceIsolation);
        assert_eq!(MacosMicMode::from_raw(99), MacosMicMode::Unknown);
        assert!(MacosMicMode::VoiceIsolation.is_voice_isolation());
        assert!(!MacosMicMode::Standard.is_voice_isolation());
        assert!(!MacosMicMode::WideSpectrum.is_voice_isolation());

        let live_mode = active_microphone_mode();
        eprintln!("[live macOS active_microphone_mode()] {:?}", live_mode);
    }

    #[test]
    fn live_macos_permission_check_smoke_test() {
        // Strictly read-only, non-prompting live OS smoke test.
        let status = PermissionStatus::check();
        let post_access = check_post_event_access();
        // Verify JSON serialization works cleanly and never panics.
        let json = serde_json::to_string(&status).expect("serialize PermissionStatus");
        assert!(json.contains("accessibility"));
        assert!(json.contains("input_monitoring"));
        assert!(json.contains("microphone"));
        eprintln!(
            "[live macOS PermissionStatus::check()] accessibility={} input_monitoring={} post_event={} microphone={:?}",
            status.accessibility, status.input_monitoring, post_access, status.microphone
        );
    }
}
