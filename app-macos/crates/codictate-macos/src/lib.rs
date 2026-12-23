//! Native macOS system integration layer for Codictate.
//!
//! Provides zero-Electron, Apple Silicon native implementations of:
//! - [`permissions`]: Accessibility, Input Monitoring, and Microphone permission checks & Settings deep links.
//! - [`accessibility`]: 100% local in-RAM on-screen & cursor context reader with strict 50ms AX timeouts and privacy guardrails.
//! - [`haptics`]: Native Force Touch trackpad haptics lifecycle for start/finish/cancel feedback.
//! - [`hotkey`]: Native `CGEventTap` global hotkey engine (hold-to-talk, double-tap hands-free, command mode, escape cancel) with a pure testable state machine.
//! - [`injector`]: Clipboard-preserving smart text injector (direct AX fast path + full multi-type `NSPasteboard` snapshot/restore + `Cmd+V`).
//! - [`observer`]: Post-paste edit observer for auto-learning user corrections.

use thiserror::Error;

pub mod accessibility;
pub mod haptics;
pub mod hotkey;
pub mod injector;
pub mod observer;
pub mod permissions;
pub mod ui;

/// Errors produced by `codictate-macos` system APIs.
#[derive(Debug, Error)]
pub enum MacosError {
    #[error("this operation is only supported on macOS")]
    UnsupportedPlatform,

    #[error("accessibility permission is not granted")]
    AccessibilityPermissionDenied,

    #[error("input monitoring permission is not granted")]
    InputMonitoringPermissionDenied,

    #[error("failed to create CGEventTap (ensure Input Monitoring / Accessibility permissions are enabled)")]
    EventTapCreateFailed,

    #[error("failed to create CoreFoundation run loop source")]
    RunLoopSourceCreateFailed,

    #[error("failed to open System Settings URL: {0}")]
    OpenSettingsFailed(String),

    #[error("failed to create synthetic CGEvent or CGEventSource")]
    EventSynthesisFailed,

    #[error("no frontmost application available")]
    NoFrontmostApplication,

    #[error("accessibility API error (AXError={0})")]
    AccessibilityError(i32),

    #[error("pasteboard operation failed: {0}")]
    PasteboardError(String),

    #[error("injection aborted: {0}")]
    InjectionAborted(String),

    #[error("background worker thread failed: {0}")]
    ThreadError(String),
}

pub use accessibility::{
    FrontmostApp, RawScreenContext, capture_screen_context, check_privacy_block,
    extract_cursor_window, frontmost_application,
};
pub use haptics::{HapticPattern, TrackpadHaptics};
pub use hotkey::{
    EventDispatch, HotkeyConfig, HotkeyEvent, HotkeyListener, HotkeyStateMachine, HotkeyTrigger,
    RawKeyEvent, RawKeyEventKind,
};
pub use injector::{
    InjectionMethod, InjectionResult, InjectionTarget, InjectorConfig, PasteboardItemSnapshot,
    PasteboardSnapshot, SmartInjector,
};
pub use observer::{
    ObservedEdit, ObserverConfig, PostPasteObserver, detect_observed_edit, diff_single_correction,
    extract_anchored_span,
};
pub use permissions::{
    MacosMicMode, MicAuthStatus, PermissionPane, PermissionStatus, active_microphone_mode,
    check_accessibility, check_input_monitoring, check_microphone, check_post_event_access,
    open_system_settings, request_input_monitoring, request_microphone,
    show_microphone_mode_picker,
};
