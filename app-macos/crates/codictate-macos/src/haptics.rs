//! Native macOS Force Touch trackpad haptics lifecycle (ported from Speechless's `TrackpadHaptics.swift`).
//!
//! Feedback belongs to a single user-initiated dictation take. AppKit decides whether the
//! current trackpad and system settings actually play each tap:
//! - [`TrackpadHaptics::ready`]: `Generic` when capture is live.
//! - [`TrackpadHaptics::finish`]: `Alignment` when a live take finishes.
//! - [`TrackpadHaptics::cancelled`]: double `Alignment` tap (90 ms apart) when cancelled.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use parking_lot::Mutex;

/// Spacing between the two alignment taps on cancellation.
pub const CANCEL_SECOND_TAP_DELAY: Duration = Duration::from_millis(90);

/// High-level AppKit haptic pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HapticPattern {
    /// Subtle tap (`NSHapticFeedbackPatternGeneric`) — used when capture begins.
    Generic,
    /// Crisp detent (`NSHapticFeedbackPatternAlignment`) — used on finish / cancel.
    Alignment,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Waiting,
    Recording,
}

struct Inner {
    generation: AtomicU64,
    perform: Arc<dyn Fn(HapticPattern) + Send + Sync>,
    cancel_tap_delay: Duration,
}

/// Thread-safe trackpad haptic controller scoped to one dictation take at a time.
#[derive(Clone)]
pub struct TrackpadHaptics {
    inner: Arc<Inner>,
    state: Arc<Mutex<Phase>>,
    enabled_flag: Arc<Mutex<bool>>,
}

impl Default for TrackpadHaptics {
    fn default() -> Self {
        Self::new(true)
    }
}

impl TrackpadHaptics {
    /// Creates a controller backed by macOS `NSHapticFeedbackManager::defaultPerformer`.
    pub fn new(enabled: bool) -> Self {
        Self::new_with_performer(enabled, default_performer, CANCEL_SECOND_TAP_DELAY)
    }

    /// Creates a controller with a custom performer callback and cancel-tap delay (for unit tests).
    pub fn new_with_performer(
        enabled: bool,
        perform: impl Fn(HapticPattern) + Send + Sync + 'static,
        cancel_tap_delay: Duration,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                generation: AtomicU64::new(0),
                perform: Arc::new(perform),
                cancel_tap_delay,
            }),
            state: Arc::new(Mutex::new(Phase::Idle)),
            enabled_flag: Arc::new(Mutex::new(enabled)),
        }
    }

    /// Returns whether haptics are currently enabled.
    pub fn is_enabled(&self) -> bool {
        *self.enabled_flag.lock()
    }

    /// Enables or disables haptics. Disabling cancels any pending delayed tap and resets phase.
    pub fn set_enabled(&self, enabled: bool) {
        *self.enabled_flag.lock() = enabled;
        if !enabled {
            self.reset();
        }
    }

    /// Marks the start of a user-initiated dictation take (waiting for capture readiness).
    pub fn begin(&self) {
        self.reset();
        if self.is_enabled() {
            *self.state.lock() = Phase::Waiting;
        }
    }

    /// Signals that capture is live; fires `Generic` once if preceded by [`Self::begin`].
    pub fn ready(&self) {
        let should_fire = {
            let mut phase = self.state.lock();
            if *phase == Phase::Waiting {
                *phase = Phase::Recording;
                true
            } else {
                false
            }
        };
        if should_fire && self.is_enabled() {
            (self.inner.perform)(HapticPattern::Generic);
        }
    }

    /// Finishes an active take; fires `Alignment` only if [`Self::ready`] had transitioned it to recording.
    pub fn finish(&self) {
        let recorded = {
            let mut phase = self.state.lock();
            let was_recording = *phase == Phase::Recording;
            *phase = Phase::Idle;
            was_recording
        };
        self.inner.generation.fetch_add(1, Ordering::AcqRel);
        if recorded && self.is_enabled() {
            (self.inner.perform)(HapticPattern::Alignment);
        }
    }

    /// Cancels a take (or post-release refinement via Escape) with a double `Alignment` tap.
    pub fn cancelled(&self) {
        let generation = self.reset_inner();
        if !self.is_enabled() {
            return;
        }
        (self.inner.perform)(HapticPattern::Alignment);

        let delay = self.inner.cancel_tap_delay;
        let inner = Arc::clone(&self.inner);
        let enabled_flag = Arc::clone(&self.enabled_flag);
        let _ = thread::Builder::new()
            .name("visk-haptic-cancel".to_string())
            .spawn(move || {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                if inner.generation.load(Ordering::Acquire) == generation && *enabled_flag.lock() {
                    (inner.perform)(HapticPattern::Alignment);
                }
            });
    }

    /// Resets phase to `Idle` and invalidates any pending delayed second cancel tap.
    pub fn reset(&self) {
        let _ = self.reset_inner();
    }

    fn reset_inner(&self) -> u64 {
        *self.state.lock() = Phase::Idle;
        self.inner.generation.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Plays a single `Generic` preview tap when idle and enabled.
    pub fn preview(&self) {
        if self.is_enabled() && *self.state.lock() == Phase::Idle {
            (self.inner.perform)(HapticPattern::Generic);
        }
    }
}

#[cfg(target_os = "macos")]
fn default_performer(pattern: HapticPattern) {
    use dispatch2::DispatchQueue;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyClass, AnyObject};

    // NSHapticFeedbackPattern: Generic = 0, Alignment = 1
    // NSHapticFeedbackPerformanceTime: Now = 1
    let raw_pattern: isize = match pattern {
        HapticPattern::Generic => 0,
        HapticPattern::Alignment => 1,
    };

    DispatchQueue::main().exec_async(move || {
        let Some(cls) = AnyClass::get(c"NSHapticFeedbackManager") else {
            return;
        };
        let performer: Option<Retained<AnyObject>> = unsafe { msg_send![cls, defaultPerformer] };
        if let Some(performer) = performer {
            let _: () = unsafe {
                msg_send![
                    &*performer,
                    performFeedbackPattern: raw_pattern,
                    performanceTime: 1isize
                ]
            };
        }
    });
}

#[cfg(not(target_os = "macos"))]
fn default_performer(_pattern: HapticPattern) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn recorder() -> (TrackpadHaptics, Arc<Mutex<Vec<HapticPattern>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let log_clone = Arc::clone(&log);
        let haptics = TrackpadHaptics::new_with_performer(
            true,
            move |pattern| log_clone.lock().push(pattern),
            Duration::from_millis(30),
        );
        (haptics, log)
    }

    #[test]
    fn begin_ready_finish_plays_generic_then_alignment() {
        let (haptics, log) = recorder();

        // ready/finish while idle are no-ops.
        haptics.ready();
        haptics.finish();
        assert!(log.lock().is_empty());

        haptics.begin();
        // finish before ready does not play alignment.
        haptics.finish();
        assert!(log.lock().is_empty());

        haptics.begin();
        haptics.ready();
        // Duplicate ready is ignored.
        haptics.ready();
        haptics.finish();
        assert_eq!(
            *log.lock(),
            vec![HapticPattern::Generic, HapticPattern::Alignment]
        );
    }

    #[test]
    fn cancelled_plays_two_alignment_taps_and_reset_cancels_second() {
        let (haptics, log) = recorder();

        haptics.cancelled();
        assert_eq!(*log.lock(), vec![HapticPattern::Alignment]);
        thread::sleep(Duration::from_millis(70));
        assert_eq!(
            *log.lock(),
            vec![HapticPattern::Alignment, HapticPattern::Alignment]
        );

        log.lock().clear();
        haptics.cancelled();
        haptics.reset();
        thread::sleep(Duration::from_millis(70));
        assert_eq!(*log.lock(), vec![HapticPattern::Alignment]);
    }

    #[test]
    fn disabled_haptics_emit_nothing_and_preview_only_fires_when_idle() {
        let (haptics, log) = recorder();

        haptics.preview();
        assert_eq!(*log.lock(), vec![HapticPattern::Generic]);

        log.lock().clear();
        haptics.begin();
        haptics.preview();
        assert!(log.lock().is_empty());

        haptics.set_enabled(false);
        haptics.begin();
        haptics.ready();
        haptics.finish();
        haptics.cancelled();
        haptics.preview();
        assert!(log.lock().is_empty());
    }
}
