//! Native macOS Dotspeak UI (`objc2-app-kit` + `objc2-quartz-core` / CoreAnimation).
//!
//! Zero WebView, ~16 MB total footprint, 120fps ProMotion GPU-composited `CALayer` dot matrix,
//! and a strictly thread-safe [`UiHandle`] contract using `dispatch_async_f` / GCD main queue
//! so `codictate-app` can safely drive every surface from any background thread.

pub mod fix_window;
pub mod hud;
pub mod main_window;
pub mod status_item;
pub mod theme;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use crossbeam_channel::{Receiver, Sender};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

type TerminationHook = Box<dyn FnOnce() + Send + 'static>;
static TERMINATION_HOOK: OnceLock<Mutex<Option<TerminationHook>>> = OnceLock::new();

/// Registers a one-shot cleanup callback invoked from `NSApplicationDelegate::applicationWillTerminate:`
/// (and idempotent if already executed during graceful controller shutdown), guaranteeing
/// Bluetooth AirPods `btfo=0` restore and child `llama-server` teardown on macOS Quit / Logout.
pub fn register_termination_hook(hook: impl FnOnce() + Send + 'static) {
    let slot = TERMINATION_HOOK.get_or_init(|| Mutex::new(None));
    *slot.lock() = Some(Box::new(hook));
}

/// Runs and clears the registered termination hook, if any (safe to call multiple times).
pub fn run_termination_hook_once() {
    if let Some(slot) = TERMINATION_HOOK.get()
        && let Some(hook) = slot.lock().take()
    {
        hook();
    }
}

use crate::permissions::{MicAuthStatus, PermissionPane, PermissionStatus};

/// Seven Dotspeak LED Accent swatches (default: [`AccentColor::Amber`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccentColor {
    #[default]
    Amber,
    Coral,
    Violet,
    Blue,
    Pink,
    Mint,
    Paper,
}

impl AccentColor {
    /// Ordered list of all 7 Dotspeak accent swatches.
    pub const fn all() -> [Self; 7] {
        [
            Self::Amber,
            Self::Coral,
            Self::Violet,
            Self::Blue,
            Self::Pink,
            Self::Mint,
            Self::Paper,
        ]
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Amber => "Amber",
            Self::Coral => "Coral",
            Self::Violet => "Violet",
            Self::Blue => "Blue",
            Self::Pink => "Pink",
            Self::Mint => "Mint",
            Self::Paper => "Paper",
        }
    }

    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "coral" => Self::Coral,
            "violet" | "purple" => Self::Violet,
            "blue" => Self::Blue,
            "pink" => Self::Pink,
            "mint" | "green" => Self::Mint,
            "paper" | "white" | "ink" => Self::Paper,
            _ => Self::Amber,
        }
    }
}

/// Real-time visual state pushed into the floating 120fps HUD pill/panel.
#[derive(Debug, Clone, PartialEq)]
pub enum HudState {
    Hidden,
    Starting,
    Listening {
        hands_free: bool,
        command_mode: bool,
        whisper_boost: bool,
        context_badge: String,
        private_shielded: bool,
        elapsed_ms: u64,
        bands: [f32; 16],
        preview_text: String,
    },
    Processing {
        context_badge: String,
    },
    Done {
        latency_ms: u64,
        summary: String,
    },
    Error(String),
}

/// Single dictation entry rendered in the Home pane history list.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiHistoryItem {
    pub id: String,
    pub timestamp_label: String,
    pub day_group: String,
    pub app_name: String,
    pub mode: String,
    pub lang: String,
    pub raw_text: String,
    pub formatted_text: String,
    pub asr_ms: u64,
    pub format_ms: u64,
    pub total_ms: u64,
}

/// Model catalog row rendered in the Models pane and Menu Bar Switch Model submenu.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiModelItem {
    pub id: String,
    pub name: String,
    pub subtitle: String,
    pub size_label: String,
    pub installed: bool,
    pub active: bool,
    pub warm: bool,
    pub is_remote: bool,
}

/// Dictionary replacement or fuzzy-term entry rendered in the Dictionary pane.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiDictEntry {
    pub kind: String,
    pub from: Option<String>,
    pub text: String,
    pub source: String,
}

/// Voice expansion snippet rendered in Dictionary -> Snippets.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiSnippetItem {
    pub trigger: String,
    pub expansion: String,
    pub enabled: bool,
}

/// Drop-to-transcribe audio/video recording item rendered in the Recordings pane.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UiRecordingItem {
    pub id: String,
    pub filename: String,
    pub duration_label: String,
    pub status: String,
    pub progress: f32,
    pub transcript: String,
    pub srt: String,
}

/// Complete immutable snapshot of application state pushed to the native macOS UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiAppSnapshot {
    pub active_model_id: String,
    pub active_model_name: String,
    pub asr_warm: bool,
    pub formatter_warm: bool,
    pub formatting_enabled: bool,
    pub local_context_enabled: bool,
    pub audio_ducking_level: u8,
    pub sound_style: String,
    pub whisper_mode: String,
    pub mic_whisper_tip: Option<String>,
    pub mic_sample_rate_hz: u32,
    pub voice_isolation_active: bool,
    pub prefer_builtin_mic: bool,
    pub airpods_hfp_mode: String,
    pub airpods_hfp_status_label: String,
    pub airpods_hfp_status_kind: String,
    pub accent: AccentColor,
    pub dark_mode: bool,
    pub hotkey_label: String,
    pub mic_name: String,
    pub total_words: u64,
    pub avg_latency_ms: u64,
    pub avg_wpm: u64,
    pub server_enabled: bool,
    pub server_url: String,
    pub mcp_command: String,
    pub permissions: PermissionStatus,
    pub history: Vec<UiHistoryItem>,
    pub models: Vec<UiModelItem>,
    pub dictionary: Vec<UiDictEntry>,
    pub snippets: Vec<UiSnippetItem>,
    pub auto_learn_candidates: Vec<(String, String)>,
    pub recordings: Vec<UiRecordingItem>,
}

impl Default for UiAppSnapshot {
    fn default() -> Self {
        Self {
            active_model_id: String::new(),
            active_model_name: "Danglish Turbo".to_string(),
            asr_warm: false,
            formatter_warm: false,
            formatting_enabled: true,
            local_context_enabled: true,
            audio_ducking_level: 15,
            sound_style: "subtle_glass".to_string(),
            whisper_mode: "auto".to_string(),
            mic_whisper_tip: None,
            mic_sample_rate_hz: 48_000,
            voice_isolation_active: false,
            prefer_builtin_mic: false,
            airpods_hfp_mode: "high_stereo_instant_mic".to_string(),
            airpods_hfp_status_label: "No AirPods Connected".to_string(),
            airpods_hfp_status_kind: "idle".to_string(),
            accent: AccentColor::Amber,
            dark_mode: true,
            hotkey_label: "HOLD FN".to_string(),
            mic_name: "Mac's Choice".to_string(),
            total_words: 0,
            avg_latency_ms: 0,
            avg_wpm: 0,
            server_enabled: false,
            server_url: "http://127.0.0.1:5123".to_string(),
            mcp_command:
                "claude mcp add --transport http visk http://127.0.0.1:5123/mcp".to_string(),
            permissions: PermissionStatus {
                accessibility: false,
                input_monitoring: false,
                microphone: MicAuthStatus::NotDetermined,
            },
            history: Vec::new(),
            models: Vec::new(),
            dictionary: Vec::new(),
            snippets: Vec::new(),
            auto_learn_candidates: Vec::new(),
            recordings: Vec::new(),
        }
    }
}

/// User actions emitted from any native macOS UI surface back to `codictate-app`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiCommand {
    OpenMainWindow,
    ShowFixLast {
        raw: String,
        formatted: String,
        candidates: Vec<(String, String)>,
    },
    ShowCommandWindow {
        selected_text: String,
    },
    SelectModel(String),
    ToggleFormatting(bool),
    ToggleLocalContext(bool),
    SetDuckingLevel(u8),
    SetSoundStyle(String),
    SetWhisperMode(String),
    SetAirpodsHfpMode(String),
    TogglePreferBuiltinMic(bool),
    OpenMicModePicker,
    SetAccent(AccentColor),
    ToggleDarkMode(bool),
    ToggleServer(bool),
    AddDictEntry {
        kind: String,
        from: Option<String>,
        text: String,
    },
    RemoveDictEntry {
        text: String,
    },
    ApproveAutoLearn {
        from: String,
        to: String,
    },
    DismissAutoLearn {
        from: String,
    },
    AddSnippet {
        trigger: String,
        expansion: String,
    },
    RemoveSnippet(String),
    CopyText(String),
    DeleteHistory(String),
    DropAudioFiles(Vec<PathBuf>),
    SubmitFixEdit {
        new_text: String,
        accepted_terms: Vec<(String, String)>,
    },
    SubmitCommandInstruction {
        selected_text: String,
        instruction: String,
    },
    OpenPermissionSettings(PermissionPane),
    Quit,
}

/// Internal inbound UI updates marshaled from any worker thread onto the macOS main queue.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum UiInbound {
    UpdateHud(HudState),
    UpdateSnapshot(Box<UiAppSnapshot>),
    ShowMainWindow,
    SelectTab(usize),
    CaptureWindowPng {
        target: String,
        path: PathBuf,
    },
    ShowFixWindow {
        raw: String,
        formatted: String,
        candidates: Vec<(String, String)>,
    },
    ShowCommandWindow {
        selected_text: String,
    },
    TerminateApp,
}

/// Thread-safe handle allowing `codictate-app` to drive all native AppKit/CoreAnimation surfaces
/// from any background thread and receive [`UiCommand`]s from user interactions.
#[derive(Clone)]
pub struct UiHandle {
    inbound_tx: Sender<UiInbound>,
    cmd_rx: Receiver<UiCommand>,
    dispatch_to_main: bool,
    drain_scheduled: Arc<AtomicBool>,
}

impl UiHandle {
    /// Creates an in-memory headless handle for deterministic unit & integration testing.
    #[cfg(test)]
    pub(crate) fn new_headless() -> (Self, Receiver<UiInbound>, Sender<UiCommand>) {
        let (inbound_tx, inbound_rx) = crossbeam_channel::bounded(256);
        let (cmd_tx, cmd_rx) = crossbeam_channel::bounded(128);
        let handle = Self {
            inbound_tx,
            cmd_rx,
            dispatch_to_main: false,
            drain_scheduled: Arc::new(AtomicBool::new(false)),
        };
        (handle, inbound_rx, cmd_tx)
    }

    fn enqueue(&self, msg: UiInbound) {
        if self.inbound_tx.try_send(msg).is_err() {
            tracing::debug!("UI inbound channel full or closed; dropping update");
            return;
        }
        #[cfg(target_os = "macos")]
        if self.dispatch_to_main
            && self
                .drain_scheduled
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            macos_loop::schedule_main_drain();
        }
    }

    /// Updates the floating 120fps HUD pill/panel state (safe from any thread; coalesces rapid frames).
    pub fn update_hud(&self, state: HudState) {
        self.enqueue(UiInbound::UpdateHud(state));
    }

    /// Pushes a fresh application snapshot to StatusItem, Main Window, HUD theme, and Fix Window.
    pub fn update_snapshot(&self, snapshot: UiAppSnapshot) {
        self.enqueue(UiInbound::UpdateSnapshot(Box::new(snapshot)));
    }

    /// Opens and activates the native `940×640pt` Visk Main Window.
    pub fn show_main_window(&self) {
        self.enqueue(UiInbound::ShowMainWindow);
    }

    /// Switches the active Main Window sidebar tab (`0=Home`, `1=Recordings`, `2=Dictionary`, `3=Models`, `4=Settings`).
    pub fn select_tab(&self, tab_index: usize) {
        self.enqueue(UiInbound::SelectTab(tab_index));
    }

    /// Captures a Retina PNG screenshot of `"main"`, `"hud"`, or `"fix"` directly to `path`
    /// (for automated visual QA without requiring macOS Screen Recording permission).
    pub fn capture_window_png(&self, target: &str, path: PathBuf) {
        self.enqueue(UiInbound::CaptureWindowPng {
            target: target.to_string(),
            path,
        });
    }

    /// Opens the floating `480pt` Fix Last Dictation panel.
    pub fn show_fix_window(
        &self,
        raw: String,
        formatted: String,
        candidates: Vec<(String, String)>,
    ) {
        self.enqueue(UiInbound::ShowFixWindow {
            raw,
            formatted,
            candidates,
        });
    }

    /// Opens the floating `480pt` Command Mode rewrite panel for `selected_text`.
    pub fn show_command_window(&self, selected_text: String) {
        self.enqueue(UiInbound::ShowCommandWindow { selected_text });
    }

    /// Requests clean termination of the native `NSApplication` run loop.
    pub fn quit(&self) {
        self.enqueue(UiInbound::TerminateApp);
    }

    /// Channel yielding user-triggered [`UiCommand`]s from all UI windows and the Menu Bar.
    pub fn commands(&self) -> &Receiver<UiCommand> {
        &self.cmd_rx
    }
}

/// Initializes native macOS `NSApplication` (`Accessory` policy), constructs the Menu Bar
/// `StatusItem`, 120fps `CALayer` HUD, `MainWindow`, and `FixWindow` on the main thread,
/// spawns `on_ready(handle)` on a background thread, and enters `NSApplication::run()`.
pub fn run_app_event_loop(
    initial_snapshot: UiAppSnapshot,
    on_ready: impl FnOnce(UiHandle) + Send + 'static,
) -> anyhow::Result<()> {
    #[cfg(target_os = "macos")]
    {
        macos_loop::run_app_event_loop(initial_snapshot, on_ready)
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = (initial_snapshot, on_ready);
        anyhow::bail!("native macOS UI event loop is only supported on macOS")
    }
}

#[cfg(target_os = "macos")]
mod macos_loop {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::thread;

    use dispatch2::DispatchQueue;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2::{MainThreadMarker, MainThreadOnly, define_class, msg_send};
    use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy, NSApplicationDelegate};
    use objc2_foundation::{NSNotification, NSObject, NSObjectProtocol};

    struct ViskAppDelegateIvars;

    define_class!(
        #[unsafe(super(NSObject))]
        #[thread_kind = MainThreadOnly]
        #[name = "ViskAppDelegate"]
        #[ivars = ViskAppDelegateIvars]
        struct ViskAppDelegate;

        unsafe impl NSObjectProtocol for ViskAppDelegate {}

        unsafe impl NSApplicationDelegate for ViskAppDelegate {
            #[unsafe(method(applicationShouldHandleReopen:hasVisibleWindows:))]
            fn application_should_handle_reopen(
                &self,
                _sender: &NSApplication,
                _has_visible_windows: bool,
            ) -> bool {
                if let Some(mtm) = MainThreadMarker::new() {
                    UI_STATE.with(|slot| {
                        if let Some(ui) = slot.borrow().as_ref() {
                            ui.main_window.borrow().show(mtm, &ui.main_window);
                        }
                    });
                }
                true
            }

            #[unsafe(method(applicationShouldTerminateAfterLastWindowClosed:))]
            fn application_should_terminate_after_last_window_closed(
                &self,
                _sender: &NSApplication,
            ) -> bool {
                false
            }

            #[unsafe(method(applicationWillTerminate:))]
            fn application_will_terminate(&self, _notification: &NSNotification) {
                run_termination_hook_once();
            }
        }
    );

    impl ViskAppDelegate {
        fn new(mtm: MainThreadMarker) -> Retained<Self> {
            let this = mtm.alloc::<Self>().set_ivars(ViskAppDelegateIvars);
            unsafe { msg_send![super(this), init] }
        }
    }

    use crate::ui::fix_window::native::FixWindowController;
    use crate::ui::hud::native::HudController;
    use crate::ui::main_window::native::MainWindowController;
    use crate::ui::status_item::native::StatusItemController;

    struct MainThreadUi {
        hud: HudController,
        status_item: StatusItemController,
        fix_window: FixWindowController,
        main_window: Rc<RefCell<MainWindowController>>,
        inbound_rx: Receiver<UiInbound>,
        drain_scheduled: Arc<AtomicBool>,
    }

    thread_local! {
        static UI_STATE: RefCell<Option<MainThreadUi>> = const { RefCell::new(None) };
    }

    pub(super) fn schedule_main_drain() {
        DispatchQueue::main().exec_async(|| {
            drain_on_main_thread();
        });
    }

    fn drain_on_main_thread() {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };

        UI_STATE.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let Some(ui) = borrow.as_mut() else {
                return;
            };

            // Reset scheduled flag BEFORE draining so concurrent producers will reschedule cleanly.
            ui.drain_scheduled.store(false, Ordering::Release);

            // Coalesce high-frequency 120Hz HUD updates & snapshots within a single main-loop turn.
            struct PendingFix {
                raw: String,
                formatted: String,
                candidates: Vec<(String, String)>,
            }
            let mut latest_hud: Option<HudState> = None;
            let mut latest_snapshot: Option<UiAppSnapshot> = None;
            let mut open_main = false;
            let mut select_tab: Option<usize> = None;
            let mut captures: Vec<(String, PathBuf)> = Vec::new();
            let mut show_fix: Option<PendingFix> = None;
            let mut show_cmd: Option<String> = None;
            let mut should_terminate = false;

            while let Ok(msg) = ui.inbound_rx.try_recv() {
                match msg {
                    UiInbound::UpdateHud(h) => latest_hud = Some(h),
                    UiInbound::UpdateSnapshot(s) => latest_snapshot = Some(*s),
                    UiInbound::ShowMainWindow => open_main = true,
                    UiInbound::SelectTab(idx) => select_tab = Some(idx),
                    UiInbound::CaptureWindowPng { target, path } => {
                        captures.push((target, path));
                    }
                    UiInbound::ShowFixWindow {
                        raw,
                        formatted,
                        candidates,
                    } => {
                        show_fix = Some(PendingFix {
                            raw,
                            formatted,
                            candidates,
                        });
                    }
                    UiInbound::ShowCommandWindow { selected_text } => {
                        show_cmd = Some(selected_text);
                    }
                    UiInbound::TerminateApp => should_terminate = true,
                }
            }

            if let Some(snap) = latest_snapshot {
                ui.hud.set_theme(snap.accent, snap.dark_mode);
                ui.fix_window.set_theme(snap.accent, snap.dark_mode);
                ui.status_item.update_snapshot(mtm, &snap);
                ui.main_window
                    .borrow()
                    .update_snapshot(mtm, snap, &ui.main_window);
            }

            if let Some(hud_state) = latest_hud {
                ui.status_item.update_for_hud(mtm, &hud_state);
                ui.hud.update(mtm, hud_state);
            }

            if open_main {
                ui.main_window.borrow().show(mtm, &ui.main_window);
            }

            if let Some(tab_idx) = select_tab {
                ui.main_window
                    .borrow()
                    .select_tab(mtm, tab_idx, &ui.main_window);
            }

            if let Some(fix) = show_fix {
                ui.fix_window
                    .show_fix(mtm, fix.raw, fix.formatted, fix.candidates);
            }

            if let Some(selected_text) = show_cmd {
                ui.fix_window.show_command(mtm, selected_text);
            }

            for (target, path) in captures {
                let ok = match target.as_str() {
                    "main" => {
                        let view = ui.main_window.borrow().content_view();
                        crate::ui::theme::cocoa::capture_view_to_png(&view, &path)
                    }
                    "hud" => ui.hud.capture_png(&path),
                    "fix" => ui
                        .fix_window
                        .content_view()
                        .map(|v| crate::ui::theme::cocoa::capture_view_to_png(&v, &path))
                        .unwrap_or(false),
                    _ => false,
                };
                tracing::debug!(target, ?path, ok, "captured UI window PNG");
            }

            if should_terminate {
                let app = NSApplication::sharedApplication(mtm);
                app.terminate(None);
            }
        });
    }

    pub(super) fn run_app_event_loop(
        initial_snapshot: UiAppSnapshot,
        on_ready: impl FnOnce(UiHandle) + Send + 'static,
    ) -> anyhow::Result<()> {
        let Some(mtm) = MainThreadMarker::new() else {
            anyhow::bail!("run_app_event_loop must be invoked on the macOS main thread");
        };

        let app = NSApplication::sharedApplication(mtm);
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
        let app_delegate = ViskAppDelegate::new(mtm);
        let proto_delegate: &ProtocolObject<dyn NSApplicationDelegate> =
            ProtocolObject::from_ref(&*app_delegate);
        app.setDelegate(Some(proto_delegate));

        let (inbound_tx, inbound_rx) = crossbeam_channel::bounded(256);
        let (cmd_tx, cmd_rx) = crossbeam_channel::bounded(128);
        let drain_scheduled = Arc::new(AtomicBool::new(false));

        let hud = HudController::new(mtm, initial_snapshot.accent, initial_snapshot.dark_mode);
        let status_item = StatusItemController::new(mtm, &initial_snapshot, cmd_tx.clone());
        let fix_window = FixWindowController::new(
            mtm,
            initial_snapshot.accent,
            initial_snapshot.dark_mode,
            cmd_tx.clone(),
        );
        let main_window = MainWindowController::new(mtm, initial_snapshot, cmd_tx);

        UI_STATE.with(|slot| {
            *slot.borrow_mut() = Some(MainThreadUi {
                hud,
                status_item,
                fix_window,
                main_window,
                inbound_rx,
                drain_scheduled: Arc::clone(&drain_scheduled),
            });
        });

        let handle = UiHandle {
            inbound_tx,
            cmd_rx,
            dispatch_to_main: true,
            drain_scheduled,
        };

        thread::Builder::new()
            .name("visk-app-controller".to_string())
            .spawn(move || on_ready(handle))
            .map_err(|e| anyhow::anyhow!("failed to spawn app controller thread: {e}"))?;

        app.run();
        app.setDelegate(None);
        drop(app_delegate);

        UI_STATE.with(|slot| {
            *slot.borrow_mut() = None;
        });

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_handle_channel_round_trip_is_thread_safe_and_preserves_payloads() {
        let (handle, inbound_rx, cmd_tx) = UiHandle::new_headless();

        // Spawn a background thread simulating codictate-app pushing HUD + Snapshot updates.
        let bg = handle.clone();
        let worker = std::thread::spawn(move || {
            bg.update_hud(HudState::Listening {
                hands_free: false,
                command_mode: true,
                whisper_boost: true,
                context_badge: "Danglish · Cursor".into(),
                private_shielded: false,
                elapsed_ms: 2_300,
                bands: [0.6; 16],
                preview_text: "Gør den kortere".into(),
            });
            bg.update_snapshot(UiAppSnapshot {
                accent: AccentColor::Coral,
                total_words: 1420,
                avg_latency_ms: 140,
                ..UiAppSnapshot::default()
            });
            bg.show_main_window();
            bg.select_tab(4);
            bg.capture_window_png("main", PathBuf::from("/tmp/visk-settings.png"));
            bg.show_fix_window(
                "hej claus".into(),
                "Hej Claus.".into(),
                vec![("Claus".into(), "Klaus".into())],
            );
            bg.show_command_window("Selected sentence.".into());
        });
        worker.join().expect("worker finished cleanly");

        assert!(matches!(
            inbound_rx.try_recv().unwrap(),
            UiInbound::UpdateHud(HudState::Listening {
                command_mode: true,
                ..
            })
        ));
        match inbound_rx.try_recv().unwrap() {
            UiInbound::UpdateSnapshot(snap) => {
                assert_eq!(snap.accent, AccentColor::Coral);
                assert_eq!(snap.total_words, 1420);
                assert_eq!(snap.avg_latency_ms, 140);
            }
            other => panic!("unexpected inbound: {other:?}"),
        }
        assert_eq!(inbound_rx.try_recv().unwrap(), UiInbound::ShowMainWindow);
        assert_eq!(inbound_rx.try_recv().unwrap(), UiInbound::SelectTab(4));
        assert_eq!(
            inbound_rx.try_recv().unwrap(),
            UiInbound::CaptureWindowPng {
                target: "main".into(),
                path: PathBuf::from("/tmp/visk-settings.png"),
            }
        );
        assert!(matches!(
            inbound_rx.try_recv().unwrap(),
            UiInbound::ShowFixWindow { .. }
        ));
        assert!(matches!(
            inbound_rx.try_recv().unwrap(),
            UiInbound::ShowCommandWindow { .. }
        ));

        // Verify UI -> App commands channel round-trip.
        cmd_tx
            .send(UiCommand::SetAccent(AccentColor::Mint))
            .unwrap();
        cmd_tx
            .send(UiCommand::SubmitCommandInstruction {
                selected_text: "Hello".into(),
                instruction: "Shorter".into(),
            })
            .unwrap();
        cmd_tx
            .send(UiCommand::OpenPermissionSettings(
                PermissionPane::Accessibility,
            ))
            .unwrap();

        assert_eq!(
            handle.commands().try_recv().unwrap(),
            UiCommand::SetAccent(AccentColor::Mint)
        );
        assert!(matches!(
            handle.commands().try_recv().unwrap(),
            UiCommand::SubmitCommandInstruction { .. }
        ));
        assert_eq!(
            handle.commands().try_recv().unwrap(),
            UiCommand::OpenPermissionSettings(PermissionPane::Accessibility)
        );
    }

    #[test]
    fn accent_color_parsing_and_enumeration_covers_all_seven_swatches() {
        assert_eq!(AccentColor::all().len(), 7);
        assert_eq!(AccentColor::default(), AccentColor::Amber);
        assert_eq!(AccentColor::from_name("coral"), AccentColor::Coral);
        assert_eq!(AccentColor::from_name("PAPER"), AccentColor::Paper);
        assert_eq!(AccentColor::from_name("unknown"), AccentColor::Amber);
    }
}
