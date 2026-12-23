//! Native `CGEventTap` Global Hotkey Engine & Pure State Machine.
//!
//! Features:
//! - Hold `Fn / Globe` (`0x800000`, keycode `63`): press -> `StartDictation`, release >= 220ms -> `StopDictation`
//! - Double-tap `Fn / Globe` (< 350ms apart): locks into hands-free `StartHandsFree`; next single tap -> `StopDictation`
//! - `Option + Fn` or `Shift + Fn`: triggers `StartDictation { command_mode: true }` (Command Mode)
//! - `Escape` while recording (hold or hands-free): emits `CancelDictation`
//! - Accidental short taps (< 120ms / < min_hold_duration) & MacBook `Fn + Arrow/Delete/F-key` chords: safely cancelled
//! - Configurable custom modifier or key-combo triggers
//! - Automatic re-enabling on `kCGEventTapDisabledByTimeout` / `kCGEventTapDisabledByUserInput`

use std::time::{Duration, Instant};

use crossbeam_channel::Receiver;
use serde::{Deserialize, Serialize};

use crate::MacosError;

/// `CGEventFlags` bitmask constants (matching Apple CoreGraphics / IOLLEvent.h).
pub const FLAG_SHIFT: u64 = 0x0002_0000;
pub const FLAG_CONTROL: u64 = 0x0004_0000;
pub const FLAG_OPTION: u64 = 0x0008_0000;
pub const FLAG_COMMAND: u64 = 0x0010_0000;
pub const FLAG_FN: u64 = 0x0080_0000;
/// Device-specific modifier masks (`NX_DEVICELALTKEYMASK` / `NX_DEVICERALTKEYMASK`).
pub const FLAG_DEV_LEFT_OPTION: u64 = 0x0000_0020;
pub const FLAG_DEV_RIGHT_OPTION: u64 = 0x0000_0040;

/// Virtual keycodes (Carbon `HIToolbox/Events.h`).
pub const KEYCODE_ESCAPE: u16 = 0x35; // 53
pub const KEYCODE_RIGHT_COMMAND: u16 = 0x36; // 54
pub const KEYCODE_RIGHT_OPTION: u16 = 0x3D; // 61
pub const KEYCODE_FN: u16 = 0x3F; // 63
/// Alternate Globe keycode emitted by some Apple Magic / Touch ID keyboards.
pub const KEYCODE_GLOBE_ALT: u16 = 179;

/// High-level semantic dictation hotkey events emitted to the application controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HotkeyEvent {
    /// User initiated push-to-talk dictation (`command_mode = true` for `Option+Fn` / `Shift+Fn`).
    StartDictation { command_mode: bool },
    /// User double-tapped the trigger to lock into hands-free dictation.
    StartHandsFree,
    /// User finished dictating (released hold >= threshold, or tapped trigger to exit hands-free).
    StopDictation,
    /// User cancelled dictation (pressed Escape, accidental <120ms tap, or `Fn+<key>` chord).
    CancelDictation,
}

/// Configurable global hotkey trigger binding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HotkeyTrigger {
    /// Apple `Fn / Globe` key (default; `CGEventFlagSecondaryFn` / keycode 63).
    #[default]
    FnGlobe,
    /// Right `Option` key (keycode 61).
    RightOption,
    /// Right `Command` key (keycode 54).
    RightCommand,
    /// Any custom modifier key (`keycode` + `CGEventFlags` bit).
    CustomModifier { keycode: u16, flag_mask: u64 },
    /// Any custom non-modifier key combo (e.g. `Option + Space`).
    CustomKeyCombo { keycode: u16, required_modifiers: u64 },
}

/// Tuning parameters for [`HotkeyStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotkeyConfig {
    pub trigger: HotkeyTrigger,
    /// Minimum hold time before releasing emits `StopDictation` (default: 220ms).
    pub min_hold_duration: Duration,
    /// Upper bound for an accidental tap brush (default: 120ms). Releases below `min_hold_duration`
    /// cancel instead of transcribing and may arm double-tap hands-free.
    pub accidental_tap_duration: Duration,
    /// Maximum gap between two quick taps to enter hands-free mode (default: 350ms).
    pub double_tap_window: Duration,
    /// Modifier mask that switches a hold press into Command Mode (default: `Option | Shift`).
    pub command_mode_modifiers: u64,
    /// Whether double-tapping the trigger locks hands-free dictation (default: `true`).
    pub enable_double_tap_hands_free: bool,
    /// Whether pressing `Escape` cancels an active recording (default: `true`).
    pub enable_escape_cancel: bool,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            trigger: HotkeyTrigger::FnGlobe,
            min_hold_duration: Duration::from_millis(220),
            accidental_tap_duration: Duration::from_millis(120),
            double_tap_window: Duration::from_millis(350),
            command_mode_modifiers: FLAG_OPTION | FLAG_SHIFT,
            enable_double_tap_hands_free: true,
            enable_escape_cancel: true,
        }
    }
}

/// Low-level keyboard event kind fed into [`HotkeyStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawKeyEventKind {
    KeyDown,
    KeyUp,
    FlagsChanged,
}

/// OS-independent representation of a keyboard/modifier event for deterministic testing & tap dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawKeyEvent {
    pub kind: RawKeyEventKind,
    pub keycode: u16,
    pub flags: u64,
    pub is_autorepeat: bool,
}

/// Output of [`HotkeyStateMachine::handle_event_with_disposition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventDispatch {
    pub event: Option<HotkeyEvent>,
    /// When `true` and the event tap has Accessibility trust, suppress this event so it
    /// does not leak into the foreground app (used solely for the cancelling `Escape` press/release).
    pub consume: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MachineState {
    Idle,
    Holding {
        pressed_at: Instant,
        command_mode: bool,
    },
    HandsFree {
        /// `true` while the second tap of the double-tap gesture is still physically held down.
        awaiting_second_tap_release: bool,
    },
    /// Active session was cancelled (Escape / chord / hands-free stop press); ignore events until trigger releases.
    SuppressedUntilRelease,
}

/// Deterministic, 100% unit-testable state machine for Codictate's global hotkeys.
#[derive(Debug, Clone)]
pub struct HotkeyStateMachine {
    config: HotkeyConfig,
    state: MachineState,
    trigger_is_down: bool,
    last_quick_tap_release: Option<Instant>,
    consuming_escape: bool,
}

impl HotkeyStateMachine {
    pub fn new(config: HotkeyConfig) -> Self {
        Self {
            config,
            state: MachineState::Idle,
            trigger_is_down: false,
            last_quick_tap_release: None,
            consuming_escape: false,
        }
    }

    pub fn config(&self) -> HotkeyConfig {
        self.config
    }

    /// Returns `true` when dictation is currently active (either Hold-to-Talk or Hands-Free).
    pub fn is_recording(&self) -> bool {
        matches!(
            self.state,
            MachineState::Holding { .. } | MachineState::HandsFree { .. }
        )
    }

    /// Returns `true` when locked in Hands-Free mode.
    pub fn is_hands_free(&self) -> bool {
        matches!(self.state, MachineState::HandsFree { .. })
    }

    /// Resets the machine cleanly to `Idle` (e.g., if recording was stopped externally via UI).
    pub fn reset(&mut self) {
        self.state = MachineState::Idle;
        self.last_quick_tap_release = None;
        self.consuming_escape = false;
    }

    /// Cancels any active session and clears trigger-down tracking (used on secure-input entry
    /// or `CGEventTapDisabled*` recovery so no hold ever sticks).
    pub fn reset_and_cancel(&mut self) -> Option<HotkeyEvent> {
        let was_recording = self.is_recording();
        self.state = MachineState::Idle;
        self.trigger_is_down = false;
        self.last_quick_tap_release = None;
        self.consuming_escape = false;
        was_recording.then_some(HotkeyEvent::CancelDictation)
    }

    /// Processes a raw keyboard event at timestamp `now` and returns a semantic [`HotkeyEvent`] if triggered.
    pub fn handle_event(&mut self, ev: RawKeyEvent, now: Instant) -> Option<HotkeyEvent> {
        self.handle_event_with_disposition(ev, now).event
    }

    /// Processes a raw keyboard event and reports both any semantic [`HotkeyEvent`] and whether
    /// an active `CGEventTap` should swallow the event (only the cancelling `Escape` press/release).
    pub fn handle_event_with_disposition(
        &mut self,
        ev: RawKeyEvent,
        now: Instant,
    ) -> EventDispatch {
        // 1. Escape cancels any active dictation session and suppresses only that Escape keyDown/keyUp.
        if self.config.enable_escape_cancel && ev.keycode == KEYCODE_ESCAPE {
            if ev.kind == RawKeyEventKind::KeyUp {
                let consume = self.consuming_escape;
                self.consuming_escape = false;
                return EventDispatch {
                    event: None,
                    consume,
                };
            }
            if ev.kind == RawKeyEventKind::KeyDown {
                if ev.is_autorepeat {
                    return EventDispatch {
                        event: None,
                        consume: self.consuming_escape,
                    };
                }
                if self.is_recording() {
                    self.last_quick_tap_release = None;
                    self.state = if self.trigger_is_down {
                        MachineState::SuppressedUntilRelease
                    } else {
                        MachineState::Idle
                    };
                    self.consuming_escape = true;
                    return EventDispatch {
                        event: Some(HotkeyEvent::CancelDictation),
                        consume: true,
                    };
                }
                self.consuming_escape = false;
                return EventDispatch {
                    event: None,
                    consume: false,
                };
            }
        }

        // 2. Check if this event transitions the configured trigger down or up.
        if let Some(now_down) = self.detect_trigger_transition(ev) {
            if now_down == self.trigger_is_down {
                return EventDispatch {
                    event: None,
                    consume: false,
                };
            }
            self.trigger_is_down = now_down;
            let event = if now_down {
                self.on_trigger_down(ev.flags, now)
            } else {
                self.on_trigger_up(now)
            };
            return EventDispatch {
                event,
                consume: false,
            };
        }

        // 3. Chord protection: while holding a modifier trigger (such as `Fn`), pressing any other
        //    non-modifier key (e.g. `Fn + Delete`, `Fn + LeftArrow`, `Fn + F5`) aborts dictation.
        if ev.kind == RawKeyEventKind::KeyDown
            && !ev.is_autorepeat
            && self.is_modifier_trigger()
            && matches!(self.state, MachineState::Holding { .. })
        {
            self.last_quick_tap_release = None;
            self.state = MachineState::SuppressedUntilRelease;
            return EventDispatch {
                event: Some(HotkeyEvent::CancelDictation),
                consume: false,
            };
        }

        EventDispatch {
            event: None,
            consume: false,
        }
    }

    fn is_modifier_trigger(&self) -> bool {
        !matches!(self.config.trigger, HotkeyTrigger::CustomKeyCombo { .. })
    }

    fn trigger_own_flag_mask(&self) -> u64 {
        match self.config.trigger {
            HotkeyTrigger::FnGlobe => FLAG_FN,
            HotkeyTrigger::RightOption => FLAG_OPTION,
            HotkeyTrigger::RightCommand => FLAG_COMMAND,
            HotkeyTrigger::CustomModifier { flag_mask, .. } => flag_mask,
            HotkeyTrigger::CustomKeyCombo {
                required_modifiers, ..
            } => required_modifiers,
        }
    }

    fn detect_trigger_transition(&self, ev: RawKeyEvent) -> Option<bool> {
        match self.config.trigger {
            HotkeyTrigger::FnGlobe => {
                if ev.kind != RawKeyEventKind::FlagsChanged {
                    return None;
                }
                let fn_flag_set = (ev.flags & FLAG_FN) != 0;
                // Accept Fn/Globe keycodes (63, 179) or any FlagsChanged where the Fn bit itself toggled
                // (some virtual/external keyboards emit keycode 0 for Globe FlagsChanged).
                if ev.keycode == KEYCODE_FN
                    || ev.keycode == KEYCODE_GLOBE_ALT
                    || fn_flag_set != self.trigger_is_down
                {
                    Some(fn_flag_set)
                } else {
                    None
                }
            }
            HotkeyTrigger::RightOption => {
                if ev.kind != RawKeyEventKind::FlagsChanged {
                    return None;
                }
                if ev.keycode != KEYCODE_RIGHT_OPTION {
                    // Recover cleanly if another modifier was released after a missed Option keyUp.
                    if self.trigger_is_down && (ev.flags & FLAG_OPTION) == 0 {
                        return Some(false);
                    }
                    return None;
                }
                let left = (ev.flags & FLAG_DEV_LEFT_OPTION) != 0;
                let right = (ev.flags & FLAG_DEV_RIGHT_OPTION) != 0;
                let either_side = left || right;
                // Prefer device-specific Right Option bit when the driver provides it; fall back to
                // generic FLAG_OPTION only on keycode 61 when neither side bit is set.
                let down = right || (!either_side && (ev.flags & FLAG_OPTION) != 0);
                if down && !self.trigger_is_down && left {
                    // Reject Left+Right Option chords as a fresh Right Option activation.
                    return None;
                }
                Some(down)
            }
            HotkeyTrigger::RightCommand => {
                if ev.kind == RawKeyEventKind::FlagsChanged && ev.keycode == KEYCODE_RIGHT_COMMAND {
                    Some((ev.flags & FLAG_COMMAND) != 0)
                } else {
                    None
                }
            }
            HotkeyTrigger::CustomModifier { keycode, flag_mask } => {
                if ev.kind == RawKeyEventKind::FlagsChanged && ev.keycode == keycode {
                    Some((ev.flags & flag_mask) != 0)
                } else {
                    None
                }
            }
            HotkeyTrigger::CustomKeyCombo {
                keycode,
                required_modifiers,
            } => match ev.kind {
                RawKeyEventKind::KeyDown if !ev.is_autorepeat && ev.keycode == keycode => {
                    if (ev.flags & required_modifiers) == required_modifiers {
                        Some(true)
                    } else {
                        None
                    }
                }
                RawKeyEventKind::KeyUp if ev.keycode == keycode && self.trigger_is_down => {
                    Some(false)
                }
                _ => None,
            },
        }
    }

    fn on_trigger_down(&mut self, flags: u64, now: Instant) -> Option<HotkeyEvent> {
        // Mask out the trigger's own modifier flag so e.g. RightOption doesn't falsely trigger Command Mode.
        let effective_cmd_mask = self.config.command_mode_modifiers & !self.trigger_own_flag_mask();
        let command_mode = (flags & effective_cmd_mask) != 0;

        match self.state {
            MachineState::Idle => {
                // Check for double-tap Hands-Free (plain trigger without command-mode modifier).
                if self.config.enable_double_tap_hands_free && !command_mode {
                    if let Some(prev_release) = self.last_quick_tap_release.take()
                        && now.saturating_duration_since(prev_release)
                            <= self.config.double_tap_window
                    {
                        self.state = MachineState::HandsFree {
                            awaiting_second_tap_release: true,
                        };
                        return Some(HotkeyEvent::StartHandsFree);
                    }
                } else {
                    self.last_quick_tap_release = None;
                }

                self.state = MachineState::Holding {
                    pressed_at: now,
                    command_mode,
                };
                Some(HotkeyEvent::StartDictation { command_mode })
            }
            MachineState::HandsFree {
                awaiting_second_tap_release: false,
            } => {
                // Single tap while locked in hands-free mode stops dictation.
                self.last_quick_tap_release = None;
                self.state = MachineState::SuppressedUntilRelease;
                Some(HotkeyEvent::StopDictation)
            }
            MachineState::HandsFree {
                awaiting_second_tap_release: true,
            }
            | MachineState::Holding { .. }
            | MachineState::SuppressedUntilRelease => None,
        }
    }

    fn on_trigger_up(&mut self, now: Instant) -> Option<HotkeyEvent> {
        match self.state {
            MachineState::Holding {
                pressed_at,
                command_mode,
            } => {
                let held = now.saturating_duration_since(pressed_at);
                self.state = MachineState::Idle;

                if held >= self.config.min_hold_duration {
                    self.last_quick_tap_release = None;
                    Some(HotkeyEvent::StopDictation)
                } else {
                    // Quick release (< 220ms, including accidental < 120ms brushes):
                    // Cancel the speculative recording so nothing is transcribed or pasted.
                    // Arm double-tap detection for plain (non-command-mode) quick taps.
                    if self.config.enable_double_tap_hands_free && !command_mode {
                        self.last_quick_tap_release = Some(now);
                    } else {
                        self.last_quick_tap_release = None;
                    }
                    Some(HotkeyEvent::CancelDictation)
                }
            }
            MachineState::HandsFree {
                awaiting_second_tap_release: true,
            } => {
                self.state = MachineState::HandsFree {
                    awaiting_second_tap_release: false,
                };
                None
            }
            MachineState::HandsFree {
                awaiting_second_tap_release: false,
            } => None,
            MachineState::SuppressedUntilRelease => {
                self.state = MachineState::Idle;
                None
            }
            MachineState::Idle => None,
        }
    }
}

/// Running native `CGEventTap` global hotkey listener backed by a dedicated `CFRunLoop` thread.
///
/// Automatically stops the run loop, invalidates the mach port, and joins the worker thread on drop.
pub struct HotkeyListener {
    events: Receiver<HotkeyEvent>,
    #[cfg(target_os = "macos")]
    inner: Option<macos_tap::TapHandle>,
}

impl HotkeyListener {
    /// Starts the global macOS `CGEventTap` on a dedicated `CFRunLoop` thread.
    ///
    /// Uses an active tap (`.defaultTap`) when Accessibility is granted solely to suppress the
    /// cancelling `Escape` press/release, and falls back to `.listenOnly` otherwise.
    pub fn start(config: HotkeyConfig) -> Result<Self, MacosError> {
        #[cfg(target_os = "macos")]
        {
            let (tx, rx) = crossbeam_channel::bounded(64);
            let handle = macos_tap::start_event_tap(config, tx)?;
            Ok(Self {
                events: rx,
                inner: Some(handle),
            })
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = config;
            Err(MacosError::UnsupportedPlatform)
        }
    }

    /// Channel receiving [`HotkeyEvent`]s emitted by the event tap.
    pub fn events(&self) -> &Receiver<HotkeyEvent> {
        &self.events
    }

    /// Stops the `CGEventTap` cleanly and joins its background thread.
    pub fn stop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(handle) = self.inner.take() {
            handle.stop();
        }
    }
}

impl Drop for HotkeyListener {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(target_os = "macos")]
mod macos_tap {
    use super::*;
    use core_foundation::base::{CFRelease, kCFAllocatorDefault};
    use core_foundation::mach_port::{CFMachPortCreateRunLoopSource, CFMachPortInvalidate, CFMachPortRef};
    use core_foundation::runloop::{
        CFRunLoop, CFRunLoopAddSource, CFRunLoopGetCurrent, CFRunLoopRemoveSource,
        CFRunLoopRunInMode, CFRunLoopSourceRef, kCFRunLoopCommonModes, kCFRunLoopDefaultMode,
    };
    use crossbeam_channel::Sender;
    use std::ffi::c_void;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::ptr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
    use std::thread::{self, JoinHandle};

    type CGEventTapProxy = *mut c_void;
    type CGEventRef = *mut c_void;
    type CGEventMask = u64;

    const K_CG_SESSION_EVENT_TAP: u32 = 1;
    const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_DEFAULT: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 1;

    const K_CG_EVENT_KEY_DOWN: u32 = 10;
    const K_CG_EVENT_KEY_UP: u32 = 11;
    const K_CG_EVENT_FLAGS_CHANGED: u32 = 12;
    const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
    const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;

    const K_CG_KEYBOARD_EVENT_AUTOREPEAT: u32 = 8;
    const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;

    type CGEventTapCallBack = unsafe extern "C" fn(
        proxy: CGEventTapProxy,
        event_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef;

    #[link(name = "Carbon", kind = "framework")]
    unsafe extern "C" {
        fn IsSecureEventInputEnabled() -> u8;
    }

    unsafe extern "C" {
        fn CGEventTapCreate(
            tap: u32,
            place: u32,
            options: u32,
            events_of_interest: CGEventMask,
            callback: CGEventTapCallBack,
            user_info: *mut c_void,
        ) -> CFMachPortRef;
        fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
        fn CGEventGetFlags(event: CGEventRef) -> u64;
        fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
    }

    struct TapCallbackContext {
        state_machine: HotkeyStateMachine,
        tx: Sender<HotkeyEvent>,
        tap_port: Arc<AtomicPtr<c_void>>,
        can_consume: bool,
    }

    unsafe extern "C" fn event_tap_callback(
        _proxy: CGEventTapProxy,
        event_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef {
        if user_info.is_null() {
            return event;
        }

        let consume = catch_unwind(AssertUnwindSafe(|| {
            let ctx = unsafe { &mut *(user_info as *mut TapCallbackContext) };

            if event_type == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT
                || event_type == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT
            {
                if let Some(ev) = ctx.state_machine.reset_and_cancel() {
                    let _ = ctx.tx.try_send(ev);
                }
                let port = ctx.tap_port.load(Ordering::Acquire) as CFMachPortRef;
                if !port.is_null() {
                    tracing::warn!(
                        event_type,
                        "CGEventTap was disabled by macOS; re-enabling immediately"
                    );
                    unsafe { CGEventTapEnable(port, true) };
                }
                return false;
            }

            // Never record or trigger hotkeys while macOS Secure Event Input is active.
            if unsafe { IsSecureEventInputEnabled() != 0 } {
                if let Some(ev) = ctx.state_machine.reset_and_cancel() {
                    let _ = ctx.tx.try_send(ev);
                }
                return false;
            }

            let kind = match event_type {
                K_CG_EVENT_KEY_DOWN => RawKeyEventKind::KeyDown,
                K_CG_EVENT_KEY_UP => RawKeyEventKind::KeyUp,
                K_CG_EVENT_FLAGS_CHANGED => RawKeyEventKind::FlagsChanged,
                _ => return false,
            };

            if event.is_null() {
                return false;
            }

            let flags = unsafe { CGEventGetFlags(event) };
            let keycode = unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) }
                .clamp(0, u16::MAX as i64) as u16;
            let is_autorepeat =
                unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_AUTOREPEAT) != 0 };

            let raw = RawKeyEvent {
                kind,
                keycode,
                flags,
                is_autorepeat,
            };

            let dispatch = ctx
                .state_machine
                .handle_event_with_disposition(raw, Instant::now());
            if let Some(ev) = dispatch.event
                && let Err(err) = ctx.tx.try_send(ev)
            {
                tracing::warn!(?err, "dropping HotkeyEvent because receiver queue is full/closed");
            }
            ctx.can_consume && dispatch.consume
        }))
        .unwrap_or(false);

        if consume {
            ptr::null_mut()
        } else {
            event
        }
    }

    pub(super) struct TapHandle {
        run_loop: CFRunLoop,
        stop_requested: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl TapHandle {
        pub(super) fn stop(mut self) {
            self.stop_requested.store(true, Ordering::Release);
            self.run_loop.stop();
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }

    pub(super) fn start_event_tap(
        config: HotkeyConfig,
        tx: Sender<HotkeyEvent>,
    ) -> Result<TapHandle, MacosError> {
        let (init_tx, init_rx) = crossbeam_channel::bounded::<Result<CFRunLoop, MacosError>>(1);
        let stop_requested = Arc::new(AtomicBool::new(false));
        let stop_for_thread = Arc::clone(&stop_requested);

        let thread = thread::Builder::new()
            .name("codictate-hotkey-tap".to_string())
            .spawn(move || {
                let trusted = crate::permissions::check_accessibility(false);
                let tap_port_local = Arc::new(AtomicPtr::new(ptr::null_mut()));
                let ctx_box = Box::new(TapCallbackContext {
                    state_machine: HotkeyStateMachine::new(config),
                    tx,
                    tap_port: Arc::clone(&tap_port_local),
                    can_consume: trusted,
                });
                let ctx_ptr = Box::into_raw(ctx_box);

                let mask: CGEventMask = (1u64 << K_CG_EVENT_KEY_DOWN)
                    | (1u64 << K_CG_EVENT_KEY_UP)
                    | (1u64 << K_CG_EVENT_FLAGS_CHANGED);

                let mut tap_port = unsafe {
                    CGEventTapCreate(
                        K_CG_SESSION_EVENT_TAP,
                        K_CG_HEAD_INSERT_EVENT_TAP,
                        if trusted {
                            K_CG_EVENT_TAP_OPTION_DEFAULT
                        } else {
                            K_CG_EVENT_TAP_OPTION_LISTEN_ONLY
                        },
                        mask,
                        event_tap_callback,
                        ctx_ptr.cast::<c_void>(),
                    )
                };
                if tap_port.is_null() && trusted {
                    unsafe { (*ctx_ptr).can_consume = false };
                    tap_port = unsafe {
                        CGEventTapCreate(
                            K_CG_SESSION_EVENT_TAP,
                            K_CG_HEAD_INSERT_EVENT_TAP,
                            K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                            mask,
                            event_tap_callback,
                            ctx_ptr.cast::<c_void>(),
                        )
                    };
                }

                if tap_port.is_null() {
                    // Safe to reclaim immediately because no tap exists.
                    unsafe { drop(Box::from_raw(ctx_ptr)) };
                    let _ = init_tx.send(Err(MacosError::EventTapCreateFailed));
                    return;
                }

                let source: CFRunLoopSourceRef =
                    unsafe { CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap_port, 0) };
                if source.is_null() {
                    unsafe {
                        CFMachPortInvalidate(tap_port);
                        CFRelease(tap_port.cast::<c_void>());
                        drop(Box::from_raw(ctx_ptr));
                    }
                    let _ = init_tx.send(Err(MacosError::RunLoopSourceCreateFailed));
                    return;
                }

                tap_port_local.store(tap_port.cast::<c_void>(), Ordering::Release);

                let current_rl = CFRunLoop::get_current();
                unsafe {
                    let rl_ref = CFRunLoopGetCurrent();
                    CFRunLoopAddSource(rl_ref, source, kCFRunLoopCommonModes);
                    CGEventTapEnable(tap_port, true);
                }

                let _ = init_tx.send(Ok(current_rl));

                // Race-free run loop: exits immediately on `CFRunLoopStop`, and even if `stop()`
                // arrived before the first `CFRunLoopRunInMode`, the atomic check prevents hang.
                while !stop_for_thread.load(Ordering::Acquire) {
                    unsafe {
                        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.25, 0);
                    }
                }

                // Deterministic, single-thread, leak-free teardown.
                tap_port_local.store(ptr::null_mut(), Ordering::Release);
                unsafe {
                    CGEventTapEnable(tap_port, false);
                    let rl_ref = CFRunLoopGetCurrent();
                    CFRunLoopRemoveSource(rl_ref, source, kCFRunLoopCommonModes);
                    CFMachPortInvalidate(tap_port);
                    CFRelease(source.cast::<c_void>());
                    CFRelease(tap_port.cast::<c_void>());
                    drop(Box::from_raw(ctx_ptr));
                }
            })
            .map_err(|e| MacosError::ThreadError(e.to_string()))?;

        match init_rx.recv() {
            Ok(Ok(run_loop)) => Ok(TapHandle {
                run_loop,
                stop_requested,
                thread: Some(thread),
            }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(_) => {
                let _ = thread.join();
                Err(MacosError::ThreadError(
                    "hotkey tap worker exited before initialization".to_string(),
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fn_flags_event(flags: u64) -> RawKeyEvent {
        RawKeyEvent {
            kind: RawKeyEventKind::FlagsChanged,
            keycode: KEYCODE_FN,
            flags,
            is_autorepeat: false,
        }
    }

    fn key_down(keycode: u16, flags: u64) -> RawKeyEvent {
        RawKeyEvent {
            kind: RawKeyEventKind::KeyDown,
            keycode,
            flags,
            is_autorepeat: false,
        }
    }

    fn key_up(keycode: u16, flags: u64) -> RawKeyEvent {
        RawKeyEvent {
            kind: RawKeyEventKind::KeyUp,
            keycode,
            flags,
            is_autorepeat: false,
        }
    }

    #[test]
    fn hold_fn_starts_immediately_and_stops_after_220ms() {
        let mut sm = HotkeyStateMachine::new(HotkeyConfig::default());
        let t0 = Instant::now();

        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t0),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );
        assert!(sm.is_recording());
        assert!(!sm.is_hands_free());

        // Release after 300ms (>= 220ms threshold) => StopDictation
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t0 + Duration::from_millis(300)),
            Some(HotkeyEvent::StopDictation)
        );
        assert!(!sm.is_recording());
    }

    #[test]
    fn accidental_short_tap_under_120ms_is_cancelled_not_transcribed() {
        let mut sm = HotkeyStateMachine::new(HotkeyConfig::default());
        let t0 = Instant::now();

        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t0),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );
        // Accidental 80ms tap (< 120ms and < 220ms) cancels instead of emitting StopDictation.
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t0 + Duration::from_millis(80)),
            Some(HotkeyEvent::CancelDictation)
        );
        assert!(!sm.is_recording());

        // After double-tap window expires (> 350ms), a normal hold works cleanly again.
        let t_later = t0 + Duration::from_millis(600);
        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t_later),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t_later + Duration::from_millis(250)),
            Some(HotkeyEvent::StopDictation)
        );
    }

    #[test]
    fn double_tap_fn_locks_hands_free_and_next_tap_stops() {
        let mut sm = HotkeyStateMachine::new(HotkeyConfig::default());
        let t0 = Instant::now();

        // First tap: 0ms..70ms
        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t0),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t0 + Duration::from_millis(70)),
            Some(HotkeyEvent::CancelDictation)
        );

        // Second tap press at 220ms (150ms after first release < 350ms) => Hands-Free!
        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t0 + Duration::from_millis(220)),
            Some(HotkeyEvent::StartHandsFree)
        );
        assert!(sm.is_recording());
        assert!(sm.is_hands_free());

        // Releasing second tap keeps hands-free running!
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t0 + Duration::from_millis(290)),
            None
        );
        assert!(sm.is_hands_free());

        // Next single tap 4 seconds later stops hands-free!
        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t0 + Duration::from_millis(4200)),
            Some(HotkeyEvent::StopDictation)
        );
        assert!(!sm.is_recording());
        // Releasing that stop-tap emits nothing.
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t0 + Duration::from_millis(4280)),
            None
        );
    }

    #[test]
    fn option_plus_fn_and_shift_plus_fn_trigger_command_mode() {
        let mut sm = HotkeyStateMachine::new(HotkeyConfig::default());
        let t0 = Instant::now();

        // Option + Fn
        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_OPTION | FLAG_FN), t0),
            Some(HotkeyEvent::StartDictation { command_mode: true })
        );
        // Even if Option is released first while Fn stays held, dictation continues until Fn releases.
        assert_eq!(
            sm.handle_event(
                RawKeyEvent {
                    kind: RawKeyEventKind::FlagsChanged,
                    keycode: 58,
                    flags: FLAG_FN,
                    is_autorepeat: false,
                },
                t0 + Duration::from_millis(180),
            ),
            None
        );
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t0 + Duration::from_millis(320)),
            Some(HotkeyEvent::StopDictation)
        );

        // Shift + Fn
        let t1 = t0 + Duration::from_millis(1000);
        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_SHIFT | FLAG_FN), t1),
            Some(HotkeyEvent::StartDictation { command_mode: true })
        );
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t1 + Duration::from_millis(300)),
            Some(HotkeyEvent::StopDictation)
        );
    }

    #[test]
    fn escape_cancels_both_hold_and_hands_free_dictation() {
        let mut sm = HotkeyStateMachine::new(HotkeyConfig::default());
        let t0 = Instant::now();

        // Escape while idle does nothing.
        assert_eq!(sm.handle_event(key_down(KEYCODE_ESCAPE, 0), t0), None);

        // 1. Escape during hold-to-talk
        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t0 + Duration::from_millis(10)),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );
        assert_eq!(
            sm.handle_event(
                key_down(KEYCODE_ESCAPE, FLAG_FN),
                t0 + Duration::from_millis(150),
            ),
            Some(HotkeyEvent::CancelDictation)
        );
        assert!(!sm.is_recording());
        // Releasing Fn after Escape must NOT emit StopDictation.
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t0 + Duration::from_millis(400)),
            None
        );

        // 2. Escape during hands-free
        let t1 = t0 + Duration::from_millis(1000);
        sm.handle_event(fn_flags_event(FLAG_FN), t1);
        sm.handle_event(fn_flags_event(0), t1 + Duration::from_millis(60));
        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t1 + Duration::from_millis(160)),
            Some(HotkeyEvent::StartHandsFree)
        );
        sm.handle_event(fn_flags_event(0), t1 + Duration::from_millis(220));
        assert_eq!(
            sm.handle_event(key_down(KEYCODE_ESCAPE, 0), t1 + Duration::from_millis(900)),
            Some(HotkeyEvent::CancelDictation)
        );
        assert!(!sm.is_recording());
    }

    #[test]
    fn fn_plus_arrow_or_delete_chord_cancels_instead_of_dictating() {
        let mut sm = HotkeyStateMachine::new(HotkeyConfig::default());
        let t0 = Instant::now();

        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t0),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );
        // User presses Delete while holding Fn (MacBook Forward Delete chord).
        assert_eq!(
            sm.handle_event(key_down(0x33, FLAG_FN), t0 + Duration::from_millis(40)),
            Some(HotkeyEvent::CancelDictation)
        );
        // Releasing Fn after 400ms must NOT emit StopDictation.
        assert_eq!(
            sm.handle_event(fn_flags_event(0), t0 + Duration::from_millis(400)),
            None
        );
    }

    #[test]
    fn custom_key_combo_and_right_option_fallback_work() {
        // Custom combo: Option + Space (keycode 0x31)
        let cfg = HotkeyConfig {
            trigger: HotkeyTrigger::CustomKeyCombo {
                keycode: 0x31,
                required_modifiers: FLAG_OPTION,
            },
            ..HotkeyConfig::default()
        };
        let mut sm = HotkeyStateMachine::new(cfg);
        let t0 = Instant::now();

        // Bare Space should not trigger.
        assert_eq!(sm.handle_event(key_down(0x31, 0), t0), None);
        // Option + Space triggers StartDictation (command_mode = false because Option is part of trigger).
        assert_eq!(
            sm.handle_event(key_down(0x31, FLAG_OPTION), t0 + Duration::from_millis(10)),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );
        // Autorepeat keydown is ignored.
        assert_eq!(
            sm.handle_event(
                RawKeyEvent {
                    kind: RawKeyEventKind::KeyDown,
                    keycode: 0x31,
                    flags: FLAG_OPTION,
                    is_autorepeat: true,
                },
                t0 + Duration::from_millis(150),
            ),
            None
        );
        // KeyUp after 300ms emits StopDictation.
        assert_eq!(
            sm.handle_event(key_up(0x31, FLAG_OPTION), t0 + Duration::from_millis(310)),
            Some(HotkeyEvent::StopDictation)
        );

        // RightOption trigger should NOT falsely report command_mode=true when Option is pressed alone.
        let ro_cfg = HotkeyConfig {
            trigger: HotkeyTrigger::RightOption,
            ..HotkeyConfig::default()
        };
        let mut ro_sm = HotkeyStateMachine::new(ro_cfg);
        assert_eq!(
            ro_sm.handle_event(
                RawKeyEvent {
                    kind: RawKeyEventKind::FlagsChanged,
                    keycode: KEYCODE_RIGHT_OPTION,
                    flags: FLAG_OPTION,
                    is_autorepeat: false,
                },
                t0,
            ),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );
    }

    #[test]
    fn cancelling_escape_consumes_keydown_autorepeat_and_matching_keyup_only() {
        let mut sm = HotkeyStateMachine::new(HotkeyConfig::default());
        let t0 = Instant::now();

        // Escape while idle is passed straight through.
        assert_eq!(
            sm.handle_event_with_disposition(key_down(KEYCODE_ESCAPE, 0), t0),
            EventDispatch {
                event: None,
                consume: false,
            }
        );

        sm.handle_event(fn_flags_event(FLAG_FN), t0 + Duration::from_millis(10));
        // First Escape while recording cancels AND is consumed.
        assert_eq!(
            sm.handle_event_with_disposition(
                key_down(KEYCODE_ESCAPE, FLAG_FN),
                t0 + Duration::from_millis(50),
            ),
            EventDispatch {
                event: Some(HotkeyEvent::CancelDictation),
                consume: true,
            }
        );
        // Autorepeat Escape is also swallowed while key is held.
        assert_eq!(
            sm.handle_event_with_disposition(
                RawKeyEvent {
                    kind: RawKeyEventKind::KeyDown,
                    keycode: KEYCODE_ESCAPE,
                    flags: FLAG_FN,
                    is_autorepeat: true,
                },
                t0 + Duration::from_millis(150),
            ),
            EventDispatch {
                event: None,
                consume: true,
            }
        );
        // Matching KeyUp is swallowed once, then subsequent Escapes pass through.
        assert_eq!(
            sm.handle_event_with_disposition(
                key_up(KEYCODE_ESCAPE, FLAG_FN),
                t0 + Duration::from_millis(190),
            ),
            EventDispatch {
                event: None,
                consume: true,
            }
        );
        assert_eq!(
            sm.handle_event_with_disposition(
                key_down(KEYCODE_ESCAPE, 0),
                t0 + Duration::from_millis(300),
            ),
            EventDispatch {
                event: None,
                consume: false,
            }
        );
    }

    #[test]
    fn right_option_uses_device_bits_and_recovers_from_missed_release() {
        let ro_cfg = HotkeyConfig {
            trigger: HotkeyTrigger::RightOption,
            ..HotkeyConfig::default()
        };
        let mut sm = HotkeyStateMachine::new(ro_cfg);
        let t0 = Instant::now();

        // Left Option bit alone on keycode 61 must NOT start dictation.
        assert_eq!(
            sm.handle_event(
                RawKeyEvent {
                    kind: RawKeyEventKind::FlagsChanged,
                    keycode: KEYCODE_RIGHT_OPTION,
                    flags: FLAG_OPTION | FLAG_DEV_LEFT_OPTION,
                    is_autorepeat: false,
                },
                t0,
            ),
            None
        );

        // Left + Right Option chord must NOT start dictation.
        assert_eq!(
            sm.handle_event(
                RawKeyEvent {
                    kind: RawKeyEventKind::FlagsChanged,
                    keycode: KEYCODE_RIGHT_OPTION,
                    flags: FLAG_OPTION | FLAG_DEV_LEFT_OPTION | FLAG_DEV_RIGHT_OPTION,
                    is_autorepeat: false,
                },
                t0 + Duration::from_millis(20),
            ),
            None
        );

        // Clean Right Option starts dictation.
        assert_eq!(
            sm.handle_event(
                RawKeyEvent {
                    kind: RawKeyEventKind::FlagsChanged,
                    keycode: KEYCODE_RIGHT_OPTION,
                    flags: FLAG_OPTION | FLAG_DEV_RIGHT_OPTION,
                    is_autorepeat: false,
                },
                t0 + Duration::from_millis(100),
            ),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );

        // Missed Right Option up: another modifier event arrives with Option cleared => Stop/Cancel cleanly.
        assert_eq!(
            sm.handle_event(
                RawKeyEvent {
                    kind: RawKeyEventKind::FlagsChanged,
                    keycode: 56, // Shift
                    flags: 0,
                    is_autorepeat: false,
                },
                t0 + Duration::from_millis(400),
            ),
            Some(HotkeyEvent::StopDictation)
        );
        assert!(!sm.is_recording());
    }

    #[test]
    fn reset_and_cancel_clears_active_hold_and_trigger_state() {
        let mut sm = HotkeyStateMachine::new(HotkeyConfig::default());
        let t0 = Instant::now();

        assert_eq!(sm.reset_and_cancel(), None);
        sm.handle_event(fn_flags_event(FLAG_FN), t0);
        assert!(sm.is_recording());
        assert_eq!(sm.reset_and_cancel(), Some(HotkeyEvent::CancelDictation));
        assert!(!sm.is_recording());
        // Fresh press works immediately without needing a synthetic release first.
        assert_eq!(
            sm.handle_event(fn_flags_event(FLAG_FN), t0 + Duration::from_millis(50)),
            Some(HotkeyEvent::StartDictation {
                command_mode: false
            })
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_macos_event_tap_starts_and_stops_cleanly() {
        let start = Instant::now();
        match HotkeyListener::start(HotkeyConfig::default()) {
            Ok(mut listener) => {
                // Immediately stop and verify race-free CFRunLoop teardown.
                listener.stop();
                assert!(
                    start.elapsed() < Duration::from_secs(2),
                    "CGEventTap stop took unexpectedly long: {:?}",
                    start.elapsed()
                );
                eprintln!(
                    "[live macOS HotkeyListener] started and stopped CGEventTap cleanly in {:?}",
                    start.elapsed()
                );
            }
            Err(MacosError::EventTapCreateFailed) => {
                // Expected if running in a session without Input Monitoring trust.
                assert!(
                    !crate::permissions::check_input_monitoring(),
                    "CGEventTapCreate failed despite Input Monitoring being granted"
                );
            }
            Err(other) => panic!("unexpected HotkeyListener error: {other}"),
        }
    }
}
