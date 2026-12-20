//! Post-Paste Correction Auto-Learn Observer.
//!
//! After Codictate pastes text into an app, spawns a lightweight, immediately cancellable
//! watcher that polls `AXValue` around the insertion span for up to 12 seconds (at 1.5s
//! intervals, 0% CPU when idle). If the user fixes a misheard proper noun, technical term,
//! or short phrase, emits an [`ObservedEdit`] so `codictate-core` can auto-learn it.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};

use crate::accessibility::{ax, frontmost_application};

/// Maximum words allowed on either side of an auto-learned single-phrase correction.
const MAX_CORRECTION_WORDS: usize = 3;

/// Maximum character length allowed for either side of an auto-learned correction.
const MAX_CORRECTION_CHARS: usize = 48;

/// Minimum character length (avoids learning noisy single-letter edits like `"a"` -> `"I"`).
const MIN_CORRECTION_CHARS: usize = 2;

/// Number of surrounding anchor characters recorded before/after the inserted span.
const ANCHOR_CHARS: usize = 32;

/// A single-word or short-phrase manual correction detected shortly after paste.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedEdit {
    pub from: String,
    pub to: String,
    pub pid: i32,
    pub bundle_id: Option<String>,
}

/// Configuration for [`PostPasteObserver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObserverConfig {
    /// Delay after paste before reading the initial anchored text snapshot (default: 150ms).
    pub initial_settle_delay: Duration,
    /// Interval between AX polls while observing (default: 1.5s).
    pub poll_interval: Duration,
    /// Total observation window before stopping cleanly (default: 12s).
    pub max_duration: Duration,
}

impl Default for ObserverConfig {
    fn default() -> Self {
        Self {
            initial_settle_delay: Duration::from_millis(150),
            poll_interval: Duration::from_millis(1500),
            max_duration: Duration::from_secs(12),
        }
    }
}

/// Surrounding text anchors used to relocate the pasted span inside a larger document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanAnchors {
    pub prefix: String,
    pub suffix: String,
}

impl SpanAnchors {
    /// Locates `inserted` inside `full_text` (preferring the last occurrence, since dictation
    /// typically inserts near the active end) and captures up to 32 surrounding characters.
    pub fn locate(full_text: &str, inserted: &str) -> Option<Self> {
        if inserted.is_empty() {
            return None;
        }
        let start = full_text.rfind(inserted)?;
        let end = start + inserted.len();
        let before = &full_text[..start];
        let after = &full_text[end..];

        let prefix_start = before
            .char_indices()
            .rev()
            .nth(ANCHOR_CHARS.saturating_sub(1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let suffix_end = after
            .char_indices()
            .nth(ANCHOR_CHARS)
            .map(|(i, _)| i)
            .unwrap_or(after.len());

        Some(Self {
            prefix: before[prefix_start..].to_string(),
            suffix: after[..suffix_end].to_string(),
        })
    }
}

/// Extracts the current text slice sitting between `anchors.prefix` and `anchors.suffix`.
pub fn extract_anchored_span(
    full_text: &str,
    anchors: &SpanAnchors,
    original_inserted_len: usize,
) -> Option<String> {
    let max_span_bytes = original_inserted_len
        .saturating_mul(3)
        .saturating_add(128);

    if anchors.prefix.is_empty() && anchors.suffix.is_empty() {
        return (full_text.len() <= max_span_bytes).then(|| full_text.to_string());
    }

    let span_start = if anchors.prefix.is_empty() {
        0
    } else {
        let idx = full_text.rfind(&anchors.prefix)?;
        idx + anchors.prefix.len()
    };

    let tail = &full_text[span_start..];
    let span_end = if anchors.suffix.is_empty() {
        full_text.len()
    } else {
        let rel = tail.find(&anchors.suffix)?;
        span_start + rel
    };

    if span_end < span_start {
        return None;
    }

    let candidate = &full_text[span_start..span_end];
    if candidate.len() > max_span_bytes {
        return None;
    }
    Some(candidate.to_string())
}

fn trim_outer_punctuation(s: &str) -> &str {
    s.trim_matches(|c: char| {
        matches!(
            c,
            '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}'
                | '“' | '”' | '‘' | '’'
        )
    })
}

fn is_whole_word_extension(shorter: &str, longer: &str) -> bool {
    if let Some(rest) = longer.strip_prefix(shorter)
        && let Some(first) = rest.chars().next()
        && (first.is_whitespace() || matches!(first, ',' | '.' | '!' | '?' | ';' | ':'))
    {
        return true;
    }
    if let Some(rest) = longer.strip_suffix(shorter)
        && let Some(last) = rest.chars().last()
        && (last.is_whitespace() || matches!(last, ',' | '.' | '!' | '?' | ';' | ':'))
    {
        return true;
    }
    false
}

/// Computes a clean single-word or short-phrase correction `(from, to)` between `before` and `after`.
///
/// Returns `None` for:
/// - Identical or punctuation-only changes
/// - Pure insertions / deletions (e.g. user kept typing the next sentence)
/// - Multi-region edits (two separate words edited far apart)
/// - Large rewrites (> 3 words or > 48 characters)
/// - Single-character noise
pub fn diff_single_correction(before: &str, after: &str) -> Option<(String, String)> {
    let before_tokens: Vec<&str> = before.split_whitespace().collect();
    let after_tokens: Vec<&str> = after.split_whitespace().collect();

    if before_tokens.is_empty() || after_tokens.is_empty() || before_tokens == after_tokens {
        return None;
    }

    // 1. Strip identical prefix tokens.
    let mut prefix_len = 0usize;
    while prefix_len < before_tokens.len()
        && prefix_len < after_tokens.len()
        && before_tokens[prefix_len] == after_tokens[prefix_len]
    {
        prefix_len += 1;
    }

    // 2. Strip identical suffix tokens without overlapping the prefix.
    let mut suffix_len = 0usize;
    while suffix_len < (before_tokens.len() - prefix_len)
        && suffix_len < (after_tokens.len() - prefix_len)
        && before_tokens[before_tokens.len() - 1 - suffix_len]
            == after_tokens[after_tokens.len() - 1 - suffix_len]
    {
        suffix_len += 1;
    }

    let from_slice = &before_tokens[prefix_len..before_tokens.len() - suffix_len];
    let to_slice = &after_tokens[prefix_len..after_tokens.len() - suffix_len];

    // Reject pure deletions, pure insertions, or multi-word rewrites.
    if from_slice.is_empty()
        || to_slice.is_empty()
        || from_slice.len() > MAX_CORRECTION_WORDS
        || to_slice.len() > MAX_CORRECTION_WORDS
    {
        return None;
    }

    // Reject disconnected multi-region edits where an unchanged anchor word sits strictly inside.
    if from_slice.len() > 1 && to_slice.len() > 1 {
        let has_shared_interior = from_slice.iter().any(|ft| {
            let ft_clean = trim_outer_punctuation(ft);
            !ft_clean.is_empty()
                && to_slice
                    .iter()
                    .any(|tt| trim_outer_punctuation(tt) == ft_clean)
        });
        if has_shared_interior {
            return None;
        }
    }

    let from_joined = from_slice.join(" ");
    let to_joined = to_slice.join(" ");
    let from = trim_outer_punctuation(&from_joined).trim().to_string();
    let to = trim_outer_punctuation(&to_joined).trim().to_string();

    if from.is_empty() || to.is_empty() || from == to {
        return None;
    }

    let from_chars = from.chars().count();
    let to_chars = to.chars().count();
    if from_chars < MIN_CORRECTION_CHARS
        || to_chars < MIN_CORRECTION_CHARS
        || from_chars > MAX_CORRECTION_CHARS
        || to_chars > MAX_CORRECTION_CHARS
    {
        return None;
    }

    // Reject cases where the user simply kept typing after the last word (e.g. `"Claus"` -> `"Claus, how are you"`).
    if is_whole_word_extension(&from, &to) || is_whole_word_extension(&to, &from) {
        return None;
    }

    Some((from, to))
}

/// Convenience helper wrapping [`diff_single_correction`] into an [`ObservedEdit`].
pub fn detect_observed_edit(
    before: &str,
    after: &str,
    pid: i32,
    bundle_id: Option<String>,
) -> Option<ObservedEdit> {
    let (from, to) = diff_single_correction(before, after)?;
    Some(ObservedEdit {
        from,
        to,
        pid,
        bundle_id,
    })
}

struct CancelSignal {
    cancelled: Mutex<bool>,
    cvar: Condvar,
}

impl CancelSignal {
    fn new() -> Self {
        Self {
            cancelled: Mutex::new(false),
            cvar: Condvar::new(),
        }
    }

    fn cancel(&self) {
        let mut guard = self.cancelled.lock();
        *guard = true;
        self.cvar.notify_all();
    }

    /// Sleeps for `duration` or wakes immediately if cancelled. Returns `true` if cancelled.
    fn sleep_or_cancelled(&self, duration: Duration) -> bool {
        let mut guard = self.cancelled.lock();
        if *guard {
            return true;
        }
        let _ = self.cvar.wait_for(&mut guard, duration);
        *guard
    }
}

/// Lightweight, cancellable post-paste observer for auto-learning user edits.
///
/// Consumes 0% CPU when idle and automatically cancels any previous watcher when a new
/// paste occurs or when dropped.
pub struct PostPasteObserver {
    config: ObserverConfig,
    active: Mutex<Option<Arc<CancelSignal>>>,
}

impl Default for PostPasteObserver {
    fn default() -> Self {
        Self::new(ObserverConfig::default())
    }
}

impl PostPasteObserver {
    pub fn new(config: ObserverConfig) -> Self {
        Self {
            config,
            active: Mutex::new(None),
        }
    }

    /// Immediately cancels any in-flight observation window.
    pub fn cancel(&self) {
        if let Some(sig) = self.active.lock().take() {
            sig.cancel();
        }
    }

    /// Starts observing `pid`'s focused AX text element after pasting `inserted_text`.
    ///
    /// Cancels any previous watcher automatically and invokes `on_edit` at most once when a
    /// stabilized single-word/phrase correction is detected within `config.max_duration`.
    pub fn observe_after_paste<F>(
        &self,
        pid: i32,
        bundle_id: Option<String>,
        inserted_text: String,
        on_edit: F,
    ) where
        F: FnOnce(ObservedEdit) + Send + 'static,
    {
        self.observe_with_reader(
            pid,
            bundle_id,
            inserted_text,
            move || {
                // Stop observing cleanly if the user switched away to another application.
                if let Some(front) = frontmost_application()
                    && front.pid != pid
                {
                    return PollRead::AppSwitched;
                }
                match ax::read_focused_value_for_pid(pid) {
                    Some(v) => PollRead::Value(v),
                    None => PollRead::Unavailable,
                }
            },
            on_edit,
        );
    }

    pub(crate) fn observe_with_reader<R, F>(
        &self,
        pid: i32,
        bundle_id: Option<String>,
        inserted_text: String,
        reader: R,
        on_edit: F,
    ) where
        R: Fn() -> PollRead + Send + 'static,
        F: FnOnce(ObservedEdit) + Send + 'static,
    {
        // Cancel any previously active watcher first.
        let signal = Arc::new(CancelSignal::new());
        if let Some(prev) = self.active.lock().replace(Arc::clone(&signal)) {
            prev.cancel();
        }

        if inserted_text.trim().is_empty() {
            return;
        }

        let config = self.config;
        let _ = thread::Builder::new()
            .name("codictate-post-paste-observer".to_string())
            .spawn(move || {
                if signal.sleep_or_cancelled(config.initial_settle_delay) {
                    return;
                }

                let initial_full = match reader() {
                    PollRead::Value(v) => v,
                    PollRead::Unavailable | PollRead::AppSwitched => return,
                };

                let Some(anchors) = SpanAnchors::locate(&initial_full, &inserted_text) else {
                    return;
                };

                let started = Instant::now();
                let mut last_seen_span = inserted_text.clone();
                let mut pending_candidate: Option<String> = None;

                while started.elapsed() < config.max_duration {
                    let remaining = config.max_duration.saturating_sub(started.elapsed());
                    let wait_for = config.poll_interval.min(remaining);
                    if wait_for.is_zero() || signal.sleep_or_cancelled(wait_for) {
                        return;
                    }

                    match reader() {
                        PollRead::AppSwitched => {
                            // User finished editing and switched apps — flush any pending edit!
                            if let Some(cand) = pending_candidate.take()
                                && let Some(edit) = detect_observed_edit(
                                    &inserted_text,
                                    &cand,
                                    pid,
                                    bundle_id,
                                )
                            {
                                on_edit(edit);
                            }
                            return;
                        }
                        PollRead::Unavailable => {
                            return;
                        }
                        PollRead::Value(current_full) => {
                            let Some(current_span) =
                                extract_anchored_span(&current_full, &anchors, inserted_text.len())
                            else {
                                return;
                            };

                            if current_span == inserted_text {
                                pending_candidate = None;
                                last_seen_span = current_span;
                                continue;
                            }

                            if current_span == last_seen_span {
                                // Stabilized across two consecutive polls -> emit correction!
                                if let Some(edit) = detect_observed_edit(
                                    &inserted_text,
                                    &current_span,
                                    pid,
                                    bundle_id,
                                ) {
                                    on_edit(edit);
                                }
                                return;
                            }

                            // Still changing (user may be mid-typing); record candidate and wait one interval.
                            last_seen_span = current_span.clone();
                            pending_candidate = Some(current_span);
                        }
                    }
                }

                // Window expired: if we observed a changed span at the final poll, flush it once.
                if let Some(cand) = pending_candidate
                    && let Some(edit) =
                        detect_observed_edit(&inserted_text, &cand, pid, bundle_id)
                {
                    on_edit(edit);
                }
            });
    }
}

impl Drop for PostPasteObserver {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PollRead {
    Value(String),
    Unavailable,
    AppSwitched,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn diff_detects_single_word_and_proper_noun_corrections() {
        assert_eq!(
            diff_single_correction(
                "Please check with Claus about the deployment.",
                "Please check with Klaus about the deployment."
            ),
            Some(("Claus".to_string(), "Klaus".to_string()))
        );

        // Strips shared trailing punctuation cleanly.
        assert_eq!(
            diff_single_correction("Send this to Jon, please.", "Send this to John, please."),
            Some(("Jon".to_string(), "John".to_string()))
        );

        // Brand / casing correction.
        assert_eq!(
            diff_single_correction("Push the branch to github now.", "Push the branch to GitHub now."),
            Some(("github".to_string(), "GitHub".to_string()))
        );
    }

    #[test]
    fn diff_detects_short_phrase_and_hyphenated_identifier_corrections() {
        assert_eq!(
            diff_single_correction(
                "We are replacing whisper flow with our native engine.",
                "We are replacing Wispr Flow with our native engine."
            ),
            Some(("whisper flow".to_string(), "Wispr Flow".to_string()))
        );

        assert_eq!(
            diff_single_correction(
                "Open codictate core and check lib.rs.",
                "Open codictate-core and check lib.rs."
            ),
            Some(("codictate core".to_string(), "codictate-core".to_string()))
        );
    }

    #[test]
    fn diff_rejects_appends_deletions_punctuation_only_and_multi_region_edits() {
        // Identical
        assert_eq!(diff_single_correction("Hello world.", "Hello world."), None);

        // Pure append after pasted text (including comma attached to final word)
        assert_eq!(
            diff_single_correction("Hello Claus", "Hello Claus, how are you doing?"),
            None
        );
        assert_eq!(
            diff_single_correction("Hello world", "Hello world again"),
            None
        );

        // Pure deletion
        assert_eq!(
            diff_single_correction("Hello wonderful world", "Hello world"),
            None
        );

        // Punctuation-only tweak
        assert_eq!(
            diff_single_correction("Hello world", "Hello, world"),
            None
        );

        // Two disconnected edits separated by unchanged words
        assert_eq!(
            diff_single_correction(
                "Send to Jon about the rust project",
                "Send to John about the Rust project"
            ),
            None
        );

        // Too-large full rewrite
        assert_eq!(
            diff_single_correction(
                "This is the first sentence.",
                "Completely different paragraph written from scratch."
            ),
            None
        );
    }

    #[test]
    fn anchored_span_relocates_pasted_region_in_larger_document() {
        let inserted = "Let's ask Claus about the PR.";
        let initial = format!("Intro paragraph.\n\n{inserted}\n\nThanks,\nAnders");
        let anchors = SpanAnchors::locate(&initial, inserted).expect("anchors located");

        let edited = "Intro paragraph.\n\nLet's ask Klaus about the PR.\n\nThanks,\nAnders";
        let extracted =
            extract_anchored_span(edited, &anchors, inserted.len()).expect("span extracted");
        assert_eq!(extracted, "Let's ask Klaus about the PR.");
        assert_eq!(
            diff_single_correction(inserted, &extracted),
            Some(("Claus".to_string(), "Klaus".to_string()))
        );
    }

    #[test]
    fn observer_waits_for_stabilized_edit_and_supports_instant_cancel() {
        let observer = PostPasteObserver::new(ObserverConfig {
            initial_settle_delay: Duration::from_millis(5),
            poll_interval: Duration::from_millis(20),
            max_duration: Duration::from_millis(500),
        });

        let step = Arc::new(AtomicUsize::new(0));
        let step_reader = Arc::clone(&step);
        let (tx, rx) = crossbeam_channel::bounded(1);

        observer.observe_with_reader(
            1234,
            Some("com.tinyspeck.slackmacgap".to_string()),
            "Ping Claus on Slack.".to_string(),
            move || {
                let n = step_reader.fetch_add(1, Ordering::SeqCst);
                match n {
                    0 => PollRead::Value("Header: Ping Claus on Slack. Footer".to_string()),
                    1 => PollRead::Value("Header: Ping Kl on Slack. Footer".to_string()), // mid-edit
                    2 => PollRead::Value("Header: Ping Klaus on Slack. Footer".to_string()), // finished
                    _ => PollRead::Value("Header: Ping Klaus on Slack. Footer".to_string()), // stabilized
                }
            },
            move |edit| {
                let _ = tx.send(edit);
            },
        );

        let edit = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("should receive stabilized ObservedEdit");
        assert_eq!(edit.from, "Claus");
        assert_eq!(edit.to, "Klaus");
        assert_eq!(edit.pid, 1234);
        assert_eq!(edit.bundle_id.as_deref(), Some("com.tinyspeck.slackmacgap"));

        // Verify instant cancellation prevents emitting edits.
        let (tx2, rx2) = crossbeam_channel::bounded(1);
        observer.observe_with_reader(
            1234,
            None,
            "Ping Claus".to_string(),
            || PollRead::Value("Ping Klaus".to_string()),
            move |edit| {
                let _ = tx2.send(edit);
            },
        );
        observer.cancel();
        assert!(rx2.recv_timeout(Duration::from_millis(80)).is_err());
    }
}
