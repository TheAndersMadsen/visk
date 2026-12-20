//! Pure Native `940×640pt` AppKit + CoreAnimation Main Window for Visk (ZERO WebView, ~16 MB RAM).
//!
//! Crafted with Matte Obsidian continuous squircle bento cards (`#101113` -> `#16171A` -> `#1E1F23` -> `#26282D`),
//! glowing `Dots.wave` + `DotFont` **`VISK`** wordmark, SF Symbol sidebar navigation, bottom Engine Status Card,
//! custom animated `DotSwitch` toggles, dashed `CAShapeLayer` media dropzone, 7 live Accent LED swatches,
//! Dark/Light segmented pill control, and Permissions Doctor + Local OpenAI/MCP card.

use std::path::Path;

/// Main Window dimensions & sidebar width.
pub const MAIN_WINDOW_W: f64 = 940.0;
pub const MAIN_WINDOW_H: f64 = 640.0;
pub const MAIN_WINDOW_MIN_W: f64 = 760.0;
pub const MAIN_WINDOW_MIN_H: f64 = 520.0;
pub const SIDEBAR_W: f64 = 224.0;

/// Supported audio & video extensions for drop-to-transcribe (`Recordings`).
const SUPPORTED_MEDIA_EXTS: &[&str] = &[
    "m4a", "mp3", "wav", "aiff", "aif", "caf", "flac", "mp4", "mov", "mkv", "webm", "ogg", "opus",
];

/// Returns `true` if `path` has a supported audio/video media extension.
pub fn is_supported_media_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            let lower = ext.to_ascii_lowercase();
            SUPPORTED_MEDIA_EXTS.iter().any(|&ok| ok == lower)
        })
        .unwrap_or(false)
}

/// Active primary navigation tab in the Main Window sidebar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MainTab {
    Home,
    Recordings,
    Dictionary,
    Models,
    Settings,
}

impl MainTab {
    pub const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::Recordings,
            2 => Self::Dictionary,
            3 => Self::Models,
            4 => Self::Settings,
            _ => Self::Home,
        }
    }
}

/// Active sub-tab inside the Dictionary pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictSubTab {
    Replacements,
    Fuzzy,
    Snippets,
    AutoLearn,
}

#[cfg(target_os = "macos")]
pub(crate) mod native {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::path::PathBuf;
    use std::rc::Rc;

    use crossbeam_channel::Sender;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2::{DeclaredClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
    use objc2_app_kit::{
        NSAppearanceCustomization, NSApplication, NSApplicationActivationPolicy,
        NSAutoresizingMaskOptions, NSBackingStoreType, NSButton, NSButtonType, NSDragOperation,
        NSDraggingDestination, NSDraggingInfo, NSFontWeightMedium, NSModalResponseOK, NSOpenPanel,
        NSPasteboardTypeFileURL, NSSavePanel, NSScrollView, NSSlider, NSTextAlignment, NSView,
        NSWindow, NSWindowDelegate, NSWindowStyleMask, NSWindowTitleVisibility,
    };
    use objc2_core_foundation::{CGPoint, CGSize};
    use objc2_foundation::{
        NSArray, NSNotification, NSObject, NSObjectProtocol, NSRect, NSString, NSURL,
    };

    use crate::permissions::PermissionPane;
    use crate::ui::theme::{
        Rgba, ThemePalette,
        cocoa::{
            DotSwitch, FlippedView, SafeActionTarget, add_dashed_border, add_dot_switch_row,
            add_hairline, appearance_for, apply_led_glow, font_medium, font_mono,
            font_mono_semibold, font_regular, font_semibold, make_badge_pill, make_card_view,
            make_glowing_dot_image_view, make_label, make_padded_input_field, make_pill_button,
            make_quiet_button, make_sf_symbol_view, make_status_lamp, make_wrapping_label,
            style_button_title, style_circle_layer, style_layer,
        },
        render_dot_progress_bar, render_dot_text, render_wave_emblem,
    };
    use crate::ui::{AccentColor, UiAppSnapshot, UiCommand};

    /// Window delegate returning Visk to `.accessory` (menu bar only) when Main Window closes.
    struct MainWindowDelegateIvars;

    define_class!(
        #[unsafe(super(NSObject))]
        #[thread_kind = MainThreadOnly]
        #[name = "ViskMainWindowDelegate"]
        #[ivars = MainWindowDelegateIvars]
        struct MainWindowDelegate;

        unsafe impl NSObjectProtocol for MainWindowDelegate {}

        unsafe impl NSWindowDelegate for MainWindowDelegate {
            #[unsafe(method(windowWillClose:))]
            fn window_will_close(&self, _notification: &NSNotification) {
                if let Some(mtm) = MainThreadMarker::new() {
                    let app = NSApplication::sharedApplication(mtm);
                    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
                }
            }
        }
    );

    impl MainWindowDelegate {
        fn new(mtm: MainThreadMarker) -> Retained<Self> {
            let this = mtm.alloc::<Self>().set_ivars(MainWindowDelegateIvars);
            unsafe { msg_send![super(this), init] }
        }
    }

    type DropCallback = Box<dyn Fn(Vec<PathBuf>)>;

    /// Whole-window flipped root view implementing `NSDraggingDestination` for audio/video drops.
    struct DropHostIvars {
        on_drop: RefCell<Option<DropCallback>>,
        accent: Cell<Rgba>,
    }

    define_class!(
        #[unsafe(super(NSView))]
        #[thread_kind = MainThreadOnly]
        #[name = "ViskDropHostView"]
        #[ivars = DropHostIvars]
        struct DropHostView;

        unsafe impl NSObjectProtocol for DropHostView {}

        unsafe impl NSDraggingDestination for DropHostView {
            #[unsafe(method(draggingEntered:))]
            fn dragging_entered(
                &self,
                sender: &ProtocolObject<dyn NSDraggingInfo>,
            ) -> NSDragOperation {
                let paths = extract_dropped_media_paths(sender);
                if paths.is_empty() {
                    return NSDragOperation::None;
                }
                if let Some(layer) = self.layer() {
                    layer.setBorderWidth(2.0);
                    layer.setCornerRadius(12.0);
                    let cg = self.ivars().accent.get().with_alpha(0.95).to_cg_color();
                    layer.setBorderColor(Some(&cg));
                }
                NSDragOperation::Copy
            }

            #[unsafe(method(draggingExited:))]
            fn dragging_exited(&self, _sender: Option<&ProtocolObject<dyn NSDraggingInfo>>) {
                if let Some(layer) = self.layer() {
                    layer.setBorderWidth(0.0);
                }
            }

            #[unsafe(method(performDragOperation:))]
            fn perform_drag_operation(
                &self,
                sender: &ProtocolObject<dyn NSDraggingInfo>,
            ) -> bool {
                if let Some(layer) = self.layer() {
                    layer.setBorderWidth(0.0);
                }
                let paths = extract_dropped_media_paths(sender);
                if paths.is_empty() {
                    false
                } else {
                    if let Some(ref cb) = *self.ivars().on_drop.borrow() {
                        cb(paths);
                    }
                    true
                }
            }
        }

        impl DropHostView {
            #[unsafe(method(isFlipped))]
            fn is_flipped(&self) -> bool {
                true
            }
        }
    );

    impl DropHostView {
        fn new(
            mtm: MainThreadMarker,
            frame: NSRect,
            accent: Rgba,
            on_drop: impl Fn(Vec<PathBuf>) + 'static,
        ) -> Retained<Self> {
            let this = mtm.alloc::<Self>().set_ivars(DropHostIvars {
                on_drop: RefCell::new(Some(Box::new(on_drop))),
                accent: Cell::new(accent),
            });
            let view: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
            view.setWantsLayer(true);
            let drag_types = NSArray::from_slice(&[unsafe { NSPasteboardTypeFileURL }]);
            view.registerForDraggedTypes(&drag_types);
            view
        }

        fn set_accent(&self, accent: Rgba) {
            self.ivars().accent.set(accent);
        }
    }

    fn extract_dropped_media_paths(info: &ProtocolObject<dyn NSDraggingInfo>) -> Vec<PathBuf> {
        let pb = info.draggingPasteboard();
        let mut out = Vec::new();
        if let Some(items) = pb.pasteboardItems() {
            for item in items.iter() {
                if let Some(url_str) = item.stringForType(unsafe { NSPasteboardTypeFileURL })
                    && let Some(url) = NSURL::URLWithString(&url_str)
                    && let Some(path_ns) = url.path()
                {
                    let pb_path = PathBuf::from(path_ns.to_string());
                    if is_supported_media_file(&pb_path) {
                        out.push(pb_path);
                    }
                }
            }
        }
        out
    }

    struct SharedState {
        tab: MainTab,
        dict_tab: DictSubTab,
        snapshot: UiAppSnapshot,
    }

    pub(crate) struct MainWindowController {
        window: Retained<NSWindow>,
        _delegate: Retained<MainWindowDelegate>,
        host: Retained<DropHostView>,
        target: Retained<SafeActionTarget>,
        cmd_tx: Sender<UiCommand>,
        state: Rc<RefCell<SharedState>>,
    }

    impl MainWindowController {
        pub(crate) fn new(
            mtm: MainThreadMarker,
            initial: UiAppSnapshot,
            cmd_tx: Sender<UiCommand>,
        ) -> Rc<RefCell<Self>> {
            let palette = ThemePalette::new(initial.accent, initial.dark_mode);
            let style = NSWindowStyleMask::Titled
                | NSWindowStyleMask::Closable
                | NSWindowStyleMask::Miniaturizable
                | NSWindowStyleMask::Resizable
                | NSWindowStyleMask::FullSizeContentView;

            let window = unsafe {
                NSWindow::initWithContentRect_styleMask_backing_defer(
                    mtm.alloc(),
                    NSRect::new(
                        CGPoint::new(0.0, 0.0),
                        CGSize::new(MAIN_WINDOW_W, MAIN_WINDOW_H),
                    ),
                    style,
                    NSBackingStoreType::Buffered,
                    false,
                )
            };
            window.setTitle(&NSString::from_str("Visk"));
            window.setMinSize(CGSize::new(MAIN_WINDOW_MIN_W, MAIN_WINDOW_MIN_H));
            window.setTitleVisibility(NSWindowTitleVisibility::Hidden);
            window.setTitlebarAppearsTransparent(true);
            window.setMovableByWindowBackground(true);
            unsafe { window.setReleasedWhenClosed(false) };
            let bg = palette.bg_card.to_ns_color();
            window.setBackgroundColor(Some(&bg));
            if let Some(app) = appearance_for(initial.dark_mode) {
                window.setAppearance(Some(&app));
            }
            window.center();

            let delegate = MainWindowDelegate::new(mtm);
            let proto_del: &ProtocolObject<dyn NSWindowDelegate> =
                ProtocolObject::from_ref(&*delegate);
            window.setDelegate(Some(proto_del));

            let state = Rc::new(RefCell::new(SharedState {
                tab: MainTab::Home,
                dict_tab: DictSubTab::Replacements,
                snapshot: initial,
            }));

            let target = SafeActionTarget::new(mtm);
            let drop_tx = cmd_tx.clone();
            let drop_state = Rc::clone(&state);

            let weak_slot: Rc<RefCell<Option<std::rc::Weak<RefCell<Self>>>>> =
                Rc::new(RefCell::new(None));
            let weak_for_drop = Rc::clone(&weak_slot);

            let host = DropHostView::new(
                mtm,
                NSRect::new(
                    CGPoint::new(0.0, 0.0),
                    CGSize::new(MAIN_WINDOW_W, MAIN_WINDOW_H),
                ),
                palette.accent,
                move |paths| {
                    drop_state.borrow_mut().tab = MainTab::Recordings;
                    let _ = drop_tx.send(UiCommand::DropAudioFiles(paths));
                    if let Some(mtm_now) = MainThreadMarker::new()
                        && let Some(rc) = weak_for_drop.borrow().as_ref().and_then(|w| w.upgrade())
                    {
                        rc.borrow().rebuild(mtm_now, &rc);
                    }
                },
            );
            host.setAutoresizingMask(
                NSAutoresizingMaskOptions::ViewWidthSizable
                    | NSAutoresizingMaskOptions::ViewHeightSizable,
            );
            window.setContentView(Some(&host));

            let controller = Rc::new(RefCell::new(Self {
                window,
                _delegate: delegate,
                host,
                target,
                cmd_tx,
                state,
            }));
            *weak_slot.borrow_mut() = Some(Rc::downgrade(&controller));
            controller.borrow().rebuild(mtm, &controller);
            controller
        }

        pub(crate) fn content_view(&self) -> Retained<NSView> {
            self.host.clone().into_super()
        }

        pub(crate) fn show(&self, mtm: MainThreadMarker, self_rc: &Rc<RefCell<Self>>) {
            self.rebuild(mtm, self_rc);
            let app = NSApplication::sharedApplication(mtm);
            app.setActivationPolicy(NSApplicationActivationPolicy::Regular);
            #[allow(deprecated)]
            app.activateIgnoringOtherApps(true);
            self.window.makeKeyAndOrderFront(None);
            self.window.orderFrontRegardless();
        }

        pub(crate) fn select_tab(
            &self,
            mtm: MainThreadMarker,
            tab_index: usize,
            self_rc: &Rc<RefCell<Self>>,
        ) {
            self.state.borrow_mut().tab = MainTab::from_index(tab_index);
            self.rebuild(mtm, self_rc);
        }

        pub(crate) fn update_snapshot(
            &self,
            mtm: MainThreadMarker,
            snapshot: UiAppSnapshot,
            self_rc: &Rc<RefCell<Self>>,
        ) {
            self.apply_window_theme(snapshot.accent, snapshot.dark_mode);
            self.state.borrow_mut().snapshot = snapshot;
            if self.window.isVisible() {
                self.rebuild(mtm, self_rc);
            }
        }

        fn apply_window_theme(&self, accent: AccentColor, dark_mode: bool) {
            let palette = ThemePalette::new(accent, dark_mode);
            self.host.set_accent(palette.accent);
            let bg = palette.bg_card.to_ns_color();
            self.window.setBackgroundColor(Some(&bg));
            if let Some(app) = appearance_for(dark_mode) {
                self.window.setAppearance(Some(&app));
            }
        }

        fn rebuild(&self, mtm: MainThreadMarker, self_rc: &Rc<RefCell<Self>>) {
            let old_children = self.host.subviews();
            for child in old_children.iter() {
                child.removeFromSuperview();
            }
            self.target.clear();

            let (tab, dict_tab, snapshot) = {
                let st = self.state.borrow();
                (st.tab, st.dict_tab, st.snapshot.clone())
            };
            let palette = ThemePalette::new(snapshot.accent, snapshot.dark_mode);
            self.apply_window_theme(snapshot.accent, snapshot.dark_mode);

            let bounds = self.host.bounds();
            let total_w = bounds.size.width.max(MAIN_WINDOW_MIN_W);
            let total_h = bounds.size.height.max(MAIN_WINDOW_MIN_H);
            style_layer(&self.host, Some(palette.bg_card), 0.0, 0.0, None);

            // 1. Left Matte Sidebar (224pt, #101113 + 1pt luminous hairline right edge)
            let sidebar = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(SIDEBAR_W, total_h)),
            );
            sidebar.setAutoresizingMask(NSAutoresizingMaskOptions::ViewHeightSizable);
            style_layer(&sidebar, Some(palette.bg_well), 0.0, 0.0, None);
            add_hairline(
                mtm,
                &sidebar,
                NSRect::new(CGPoint::new(SIDEBAR_W - 1.0, 0.0), CGSize::new(1.0, total_h)),
                palette.border_rule,
            );

            self.build_sidebar(mtm, &sidebar, tab, &snapshot, &palette, self_rc);
            self.host.addSubview(&sidebar);

            // 2. Right Scrollable Content Canvas (#16171A)
            let content_w = (total_w - SIDEBAR_W).max(500.0);
            let scroll = NSScrollView::initWithFrame(
                mtm.alloc(),
                NSRect::new(CGPoint::new(SIDEBAR_W, 0.0), CGSize::new(content_w, total_h)),
            );
            scroll.setHasVerticalScroller(true);
            scroll.setDrawsBackground(true);
            let card_ns = palette.bg_card.to_ns_color();
            scroll.setBackgroundColor(&card_ns);
            scroll.setAutoresizingMask(
                NSAutoresizingMaskOptions::ViewWidthSizable
                    | NSAutoresizingMaskOptions::ViewHeightSizable,
            );

            let doc = match tab {
                MainTab::Home => self.build_home_pane(mtm, content_w, &snapshot, &palette),
                MainTab::Recordings => {
                    self.build_recordings_pane(mtm, content_w, &snapshot, &palette)
                }
                MainTab::Dictionary => {
                    self.build_dictionary_pane(mtm, content_w, dict_tab, &snapshot, &palette, self_rc)
                }
                MainTab::Models => self.build_models_pane(mtm, content_w, &snapshot, &palette),
                MainTab::Settings => {
                    self.build_settings_pane(mtm, content_w, &snapshot, &palette, self_rc)
                }
            };
            scroll.setDocumentView(Some(&doc));
            self.host.addSubview(&scroll);
        }

        // ---------------------------------------------------------------------
        // SIDEBAR: Glowing VISK wordmark, SF Symbol pills, bottom Engine Status Card
        // ---------------------------------------------------------------------
        fn build_sidebar(
            &self,
            mtm: MainThreadMarker,
            sidebar: &FlippedView,
            active_tab: MainTab,
            snapshot: &UiAppSnapshot,
            palette: &ThemePalette,
            self_rc: &Rc<RefCell<Self>>,
        ) {
            // Brand header below traffic lights: glowing Dots.wave + DotFont VISK + DANGLISH · METAL 4
            let emblem = render_wave_emblem(2.1, 2.0, palette.accent, Some(palette.dot_unlit_text));
            let emblem_iv =
                make_glowing_dot_image_view(mtm, 16.0, 42.0, &emblem, palette.accent);
            sidebar.addSubview(&emblem_iv);

            let brand_bmp = render_dot_text(
                "VISK",
                0,
                2.2,
                2.0,
                palette.accent,
                Some(palette.dot_unlit_text),
            );
            let brand_iv =
                make_glowing_dot_image_view(mtm, 52.0, 42.0, &brand_bmp, palette.accent);
            sidebar.addSubview(&brand_iv);

            let sub_brand = make_label(
                mtm,
                NSRect::new(CGPoint::new(52.0, 60.0), CGSize::new(156.0, 14.0)),
                "DANGLISH · METAL 4",
                &font_mono(9.5),
                palette.fg_tertiary,
            );
            sidebar.addSubview(&sub_brand);

            add_hairline(
                mtm,
                sidebar,
                NSRect::new(CGPoint::new(14.0, 86.0), CGSize::new(SIDEBAR_W - 28.0, 1.0)),
                palette.border_rule,
            );

            // 5 clean SF Symbol navigation pill buttons
            let dict_count = snapshot.dictionary.len() + snapshot.snippets.len();
            let nav_rows: &[(MainTab, &str, &str, String, bool)] = &[
                (
                    MainTab::Home,
                    "house",
                    "Home",
                    snapshot.history.len().to_string(),
                    false,
                ),
                (
                    MainTab::Recordings,
                    "waveform",
                    "Recordings",
                    snapshot.recordings.len().to_string(),
                    false,
                ),
                (
                    MainTab::Dictionary,
                    "book.closed",
                    "Dictionary",
                    if snapshot.auto_learn_candidates.is_empty() {
                        dict_count.to_string()
                    } else {
                        format!("{dict_count} · +{}", snapshot.auto_learn_candidates.len())
                    },
                    !snapshot.auto_learn_candidates.is_empty(),
                ),
                (
                    MainTab::Models,
                    "cpu",
                    "Models",
                    snapshot.models.len().to_string(),
                    false,
                ),
                (
                    MainTab::Settings,
                    "gearshape",
                    "Settings",
                    String::new(),
                    false,
                ),
            ];

            let mut y = 98.0;
            for (tab_kind, symbol, label, badge, accent_badge) in nav_rows {
                self.add_nav_row(
                    mtm,
                    sidebar,
                    y,
                    *tab_kind,
                    symbol,
                    label,
                    badge,
                    *accent_badge,
                    active_tab == *tab_kind,
                    palette,
                    self_rc,
                );
                y += 38.0;
            }

            // Bottom area: optional Finish Setup pill + Compact Engine Status Card
            let h = sidebar.bounds().size.height.max(MAIN_WINDOW_MIN_H);
            let card_h = 84.0;
            let card_y = h - card_h - 16.0;

            if !snapshot.permissions.all_granted() {
                let tx = self.cmd_tx.clone();
                let st_setup = Rc::clone(&self.state);
                let weak_setup = Rc::downgrade(self_rc);
                let first_missing = snapshot
                    .permissions
                    .missing_panes()
                    .first()
                    .copied()
                    .unwrap_or(PermissionPane::Accessibility);
                let btn_title = format!("Setup: {}", first_missing.display_name());
                let setup_btn = make_pill_button(
                    mtm,
                    NSRect::new(
                        CGPoint::new(12.0, card_y - 36.0),
                        CGSize::new(SIDEBAR_W - 24.0, 26.0),
                    ),
                    &btn_title,
                    palette,
                    &self.target,
                    move |_| {
                        st_setup.borrow_mut().tab = MainTab::Settings;
                        if let Some(mtm_now) = MainThreadMarker::new()
                            && let Some(rc) = weak_setup.upgrade()
                        {
                            rc.borrow().rebuild(mtm_now, &rc);
                        }
                        let _ = tx.send(UiCommand::OpenPermissionSettings(first_missing));
                    },
                );
                sidebar.addSubview(&setup_btn);
            }

            let engine_card = FlippedView::new(
                mtm,
                NSRect::new(
                    CGPoint::new(12.0, card_y),
                    CGSize::new(SIDEBAR_W - 24.0, card_h),
                ),
            );
            let engine_bg = if palette.dark_mode {
                Rgba::hex(0x18191D)
            } else {
                palette.bg_card_top
            };
            style_layer(
                &engine_card,
                Some(engine_bg),
                12.0,
                1.0,
                Some(palette.border_card),
            );

            // Row 1: Whisper Metal 4 lamp
            let asr_col = if snapshot.asr_warm {
                palette.accent
            } else {
                palette.lamp_off
            };
            let asr_lamp = make_status_lamp(mtm, 12.0, 14.0, asr_col, snapshot.asr_warm);
            engine_card.addSubview(&asr_lamp);
            let asr_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(28.0, 11.0), CGSize::new(162.0, 16.0)),
                if snapshot.asr_warm {
                    "Whisper Metal 4 · Warm"
                } else {
                    "Whisper Metal 4 · Idle"
                },
                &font_mono(10.0),
                if snapshot.asr_warm {
                    palette.fg_label
                } else {
                    palette.fg_tertiary
                },
            );
            engine_card.addSubview(&asr_lbl);

            // Row 2: Qwen3-4B Warm lamp
            let llm_col = if snapshot.formatter_warm {
                palette.semantic_green
            } else {
                palette.lamp_off
            };
            let llm_lamp = make_status_lamp(mtm, 12.0, 36.0, llm_col, snapshot.formatter_warm);
            engine_card.addSubview(&llm_lamp);
            let llm_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(28.0, 33.0), CGSize::new(162.0, 16.0)),
                if snapshot.formatter_warm {
                    "Qwen3-4B · Warm"
                } else {
                    "Qwen3-4B · Standby"
                },
                &font_mono(10.0),
                if snapshot.formatter_warm {
                    palette.fg_label
                } else {
                    palette.fg_tertiary
                },
            );
            engine_card.addSubview(&llm_lbl);

            add_hairline(
                mtm,
                &engine_card,
                NSRect::new(CGPoint::new(10.0, 56.0), CGSize::new(SIDEBAR_W - 44.0, 1.0)),
                palette.border_rule,
            );

            let active_name = if snapshot.active_model_name.is_empty() {
                "Danglish Turbo Q8"
            } else {
                &snapshot.active_model_name
            };
            let active_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(12.0, 62.0), CGSize::new(SIDEBAR_W - 44.0, 14.0)),
                active_name,
                &font_medium(10.5),
                palette.fg_secondary,
            );
            engine_card.addSubview(&active_lbl);
            sidebar.addSubview(&engine_card);
        }

        #[allow(clippy::too_many_arguments)]
        fn add_nav_row(
            &self,
            mtm: MainThreadMarker,
            sidebar: &FlippedView,
            y: f64,
            tab_kind: MainTab,
            symbol: &str,
            label: &str,
            right_text: &str,
            accent_right: bool,
            selected: bool,
            palette: &ThemePalette,
            self_rc: &Rc<RefCell<Self>>,
        ) {
            let row_w = SIDEBAR_W - 20.0;
            let row = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(10.0, y), CGSize::new(row_w, 34.0)),
            );
            if selected {
                style_layer(
                    &row,
                    Some(palette.bg_button),
                    10.0,
                    1.0,
                    Some(palette.border_card),
                );
                // Crisp vertical Accent LED pill bar on far left of active row
                let accent_bar = NSView::initWithFrame(
                    mtm.alloc(),
                    NSRect::new(CGPoint::new(3.0, 9.0), CGSize::new(3.0, 16.0)),
                );
                style_layer(&accent_bar, Some(palette.accent), 1.5, 0.0, None);
                if let Some(layer) = accent_bar.layer() {
                    apply_led_glow(&layer, palette.accent, 3.5, 0.70);
                }
                row.addSubview(&accent_bar);
            }

            let icon_tint = if selected {
                palette.accent
            } else {
                palette.fg_secondary
            };
            let icon = make_sf_symbol_view(
                mtm,
                NSRect::new(CGPoint::new(12.0, 8.0), CGSize::new(18.0, 18.0)),
                symbol,
                13.0,
                unsafe { NSFontWeightMedium },
                icon_tint,
            );
            row.addSubview(&icon);

            let lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(38.0, 8.0), CGSize::new(96.0, 18.0)),
                label,
                &font_medium(13.0),
                if selected {
                    palette.fg_text
                } else {
                    palette.fg_label
                },
            );
            row.addSubview(&lbl);

            if !right_text.is_empty() {
                let count_lbl = make_label(
                    mtm,
                    NSRect::new(CGPoint::new(row_w - 86.0, 9.0), CGSize::new(76.0, 16.0)),
                    right_text,
                    &font_mono(10.5),
                    if accent_right {
                        palette.accent
                    } else {
                        palette.fg_tertiary
                    },
                );
                count_lbl.setAlignment(NSTextAlignment::Right);
                row.addSubview(&count_lbl);
            }

            let hit = NSButton::initWithFrame(
                mtm.alloc(),
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(row_w, 34.0)),
            );
            hit.setBordered(false);
            hit.setTitle(&NSString::from_str(""));
            hit.setButtonType(NSButtonType::MomentaryChange);
            let weak_rc = Rc::downgrade(self_rc);
            let st_rc = Rc::clone(&self.state);
            let tag = self.target.register(move |_| {
                st_rc.borrow_mut().tab = tab_kind;
                if let Some(mtm_now) = MainThreadMarker::new()
                    && let Some(rc) = weak_rc.upgrade()
                {
                    rc.borrow().rebuild(mtm_now, &rc);
                }
            });
            self.target.wire_control(&hit, tag);
            row.addSubview(&hit);

            sidebar.addSubview(&row);
        }

        // ---------------------------------------------------------------------
        // Pane 1: HOME (3-Column Bento Hero + Polished History Cards w/ Badges)
        // ---------------------------------------------------------------------
        fn build_home_pane(
            &self,
            mtm: MainThreadMarker,
            pane_w: f64,
            snapshot: &UiAppSnapshot,
            palette: &ThemePalette,
        ) -> Retained<FlippedView> {
            let inset = 24.0;
            let inner_w = (pane_w - inset * 2.0 - 14.0).max(460.0);

            let card_h = 92.0;
            let mut y: f64 = 24.0 + card_h + 24.0 + 30.0;
            let mut row_heights = Vec::with_capacity(snapshot.history.len());
            let mut prev_day = "";
            for item in &snapshot.history {
                if item.day_group != prev_day {
                    y += 26.0;
                    prev_day = &item.day_group;
                }
                let has_diff = !item.raw_text.is_empty()
                    && item.raw_text.trim() != item.formatted_text.trim();
                let rh = if has_diff { 122.0 } else { 86.0 };
                row_heights.push(rh);
                y += rh + 10.0;
            }
            let doc_h = (y + 32.0).max(MAIN_WINDOW_H);
            let doc = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(pane_w - 14.0, doc_h)),
            );
            style_layer(&doc, Some(palette.bg_card), 0.0, 0.0, None);

            // 3-Column Bento Hero Card (92pt, #1E1F23, continuous 16pt squircle)
            let home_card = make_card_view(
                mtm,
                NSRect::new(CGPoint::new(inset, 24.0), CGSize::new(inner_w, card_h)),
                palette,
            );
            let col_w = inner_w / 3.0;

            // Col 1: Tactile Glowing HOLD FN Hero Badge
            let lamp = make_status_lamp(mtm, 18.0, 22.0, palette.accent, true);
            home_card.addSubview(&lamp);
            let hotkey_text = if snapshot.hotkey_label.trim().is_empty() {
                "HOLD FN"
            } else {
                snapshot.hotkey_label.trim()
            };
            let hk_bmp = render_dot_text(
                hotkey_text,
                0,
                2.1,
                2.0,
                palette.accent,
                Some(palette.dot_unlit_text),
            );
            let hk_iv =
                make_glowing_dot_image_view(mtm, 36.0, 20.0, &hk_bmp, palette.accent);
            home_card.addSubview(&hk_iv);
            let c1_sub = make_label(
                mtm,
                NSRect::new(CGPoint::new(18.0, 48.0), CGSize::new(col_w - 22.0, 15.0)),
                "⌥+Fn Command · 2×Fn Hands-Free",
                &font_regular(10.5),
                palette.fg_secondary,
            );
            home_card.addSubview(&c1_sub);
            let c1_hint = make_label(
                mtm,
                NSRect::new(CGPoint::new(18.0, 65.0), CGSize::new(col_w - 22.0, 14.0)),
                "Speak anywhere · Esc cancels",
                &font_mono(10.0),
                palette.fg_tertiary,
            );
            home_card.addSubview(&c1_hint);

            add_hairline(
                mtm,
                &home_card,
                NSRect::new(CGPoint::new(col_w, 16.0), CGSize::new(1.0, card_h - 32.0)),
                palette.border_rule,
            );

            // Col 2: Active Engine & Microphone
            let eng_eyebrow = make_label(
                mtm,
                NSRect::new(CGPoint::new(col_w + 16.0, 14.0), CGSize::new(col_w - 22.0, 14.0)),
                "ACTIVE ENGINE",
                &font_semibold(9.5),
                palette.fg_tertiary,
            );
            home_card.addSubview(&eng_eyebrow);

            let model_name = if snapshot.active_model_name.is_empty() {
                "Danglish Turbo Q8"
            } else {
                &snapshot.active_model_name
            };
            let m_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(col_w + 16.0, 32.0), CGSize::new(col_w - 22.0, 18.0)),
                model_name,
                &font_semibold(12.5),
                palette.fg_text,
            );
            home_card.addSubview(&m_lbl);

            let mic_icon = make_sf_symbol_view(
                mtm,
                NSRect::new(CGPoint::new(col_w + 16.0, 58.0), CGSize::new(13.0, 13.0)),
                "mic.fill",
                11.0,
                unsafe { NSFontWeightMedium },
                palette.accent,
            );
            home_card.addSubview(&mic_icon);
            let mic_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(col_w + 33.0, 56.0), CGSize::new(col_w - 40.0, 16.0)),
                if snapshot.mic_name.is_empty() {
                    "MacBook Pro Mic"
                } else {
                    &snapshot.mic_name
                },
                &font_regular(11.5),
                palette.fg_secondary,
            );
            home_card.addSubview(&mic_lbl);

            add_hairline(
                mtm,
                &home_card,
                NSRect::new(
                    CGPoint::new(col_w * 2.0, 16.0),
                    CGSize::new(1.0, card_h - 32.0),
                ),
                palette.border_rule,
            );

            // Col 3: Tabular SF Mono Speed Showcase (142 ms + Words & WPM)
            let lat_eyebrow = make_label(
                mtm,
                NSRect::new(
                    CGPoint::new(col_w * 2.0 + 18.0, 14.0),
                    CGSize::new(col_w - 24.0, 14.0),
                ),
                "AVG LATENCY",
                &font_semibold(9.5),
                palette.fg_tertiary,
            );
            home_card.addSubview(&lat_eyebrow);

            let lat_str = if snapshot.avg_latency_ms > 0 {
                format!("{} ms", snapshot.avg_latency_ms)
            } else {
                "— ms".to_string()
            };
            let lat_val = make_label(
                mtm,
                NSRect::new(
                    CGPoint::new(col_w * 2.0 + 18.0, 30.0),
                    CGSize::new(col_w - 24.0, 26.0),
                ),
                &lat_str,
                &font_mono_semibold(20.0),
                palette.accent,
            );
            home_card.addSubview(&lat_val);

            let vel_lbl = make_label(
                mtm,
                NSRect::new(
                    CGPoint::new(col_w * 2.0 + 18.0, 60.0),
                    CGSize::new(col_w - 24.0, 16.0),
                ),
                &format!(
                    "{} words · {} wpm",
                    format_with_commas(snapshot.total_words),
                    snapshot.avg_wpm
                ),
                &font_mono(11.0),
                palette.fg_secondary,
            );
            home_card.addSubview(&vel_lbl);
            doc.addSubview(&home_card);

            // Section Header: Recent Dictations
            let mut cy = 24.0 + card_h + 24.0;
            let hdr = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, cy), CGSize::new(160.0, 20.0)),
                "Recent Dictations",
                &font_semibold(15.0),
                palette.fg_text,
            );
            doc.addSubview(&hdr);
            let kept = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset + 148.0, cy + 2.0), CGSize::new(260.0, 17.0)),
                &format!("{} kept · on this Mac only", snapshot.history.len()),
                &font_regular(12.0),
                palette.fg_tertiary,
            );
            doc.addSubview(&kept);
            cy += 30.0;

            if snapshot.history.is_empty() {
                let wave =
                    render_wave_emblem(5.0, 2.0, palette.accent, Some(palette.dot_unlit_text));
                let wx = inset + (inner_w - wave.width_pt) * 0.5;
                let wiv =
                    make_glowing_dot_image_view(mtm, wx, cy + 52.0, &wave, palette.accent);
                doc.addSubview(&wiv);

                let empty_t = make_label(
                    mtm,
                    NSRect::new(CGPoint::new(inset, cy + 134.0), CGSize::new(inner_w, 26.0)),
                    "Ready when you are",
                    &font_semibold(20.0),
                    palette.fg_text,
                );
                empty_t.setAlignment(NSTextAlignment::Center);
                doc.addSubview(&empty_t);

                let empty_s = make_label(
                    mtm,
                    NSRect::new(CGPoint::new(inset, cy + 166.0), CGSize::new(inner_w, 18.0)),
                    "Hold fn in any app and speak — Visk types it cleanly in place.",
                    &font_regular(13.0),
                    palette.fg_secondary,
                );
                empty_s.setAlignment(NSTextAlignment::Center);
                doc.addSubview(&empty_s);
                return doc;
            }

            let mut last_day = String::new();
            for (idx, item) in snapshot.history.iter().enumerate() {
                if item.day_group != last_day {
                    let day_lbl = make_label(
                        mtm,
                        NSRect::new(CGPoint::new(inset + 2.0, cy + 6.0), CGSize::new(inner_w, 14.0)),
                        &item.day_group.to_ascii_uppercase(),
                        &font_semibold(10.0),
                        palette.fg_tertiary,
                    );
                    doc.addSubview(&day_lbl);
                    cy += 26.0;
                    last_day = item.day_group.clone();
                }

                let rh = row_heights[idx];
                let row = FlippedView::new(
                    mtm,
                    NSRect::new(CGPoint::new(inset, cy), CGSize::new(inner_w, rh)),
                );
                style_layer(
                    &row,
                    Some(palette.bg_card_top),
                    12.0,
                    1.0,
                    Some(palette.border_card),
                );

                // Top metadata pill row: Timestamp + App Pill + Mode Pill + Lang Pill + Latency Pill
                let time_lbl = make_label(
                    mtm,
                    NSRect::new(CGPoint::new(14.0, 12.0), CGSize::new(58.0, 16.0)),
                    &item.timestamp_label,
                    &font_mono(10.5),
                    palette.fg_tertiary,
                );
                row.addSubview(&time_lbl);

                let mut bx = 74.0;
                let app_text = if item.app_name.is_empty() {
                    "Desktop"
                } else {
                    &item.app_name
                };
                let (app_pill, aw) = make_badge_pill(
                    mtm,
                    bx,
                    10.0,
                    app_text,
                    palette.bg_button,
                    palette.fg_label,
                    false,
                );
                row.addSubview(&app_pill);
                bx += aw + 6.0;

                if !item.mode.is_empty() {
                    let (mode_pill, mw) = make_badge_pill(
                        mtm,
                        bx,
                        10.0,
                        &item.mode,
                        palette.accent.with_alpha(0.14),
                        palette.accent,
                        false,
                    );
                    row.addSubview(&mode_pill);
                    bx += mw + 6.0;
                }

                if !item.lang.is_empty() {
                    let (lang_pill, lw) = make_badge_pill(
                        mtm,
                        bx,
                        10.0,
                        &item.lang.to_ascii_uppercase(),
                        palette.bg_tile,
                        palette.fg_secondary,
                        true,
                    );
                    row.addSubview(&lang_pill);
                    bx += lw + 6.0;
                }

                let (lat_pill, _) = make_badge_pill(
                    mtm,
                    bx,
                    10.0,
                    &format!("{} ms", item.total_ms),
                    palette.bg_tile,
                    palette.fg_secondary,
                    true,
                );
                row.addSubview(&lat_pill);

                // Action pill buttons on top-right: Copy · Fix · Del
                let copy_text = item.formatted_text.clone();
                let tx_copy = self.cmd_tx.clone();
                let copy_btn = make_quiet_button(
                    mtm,
                    NSRect::new(CGPoint::new(inner_w - 156.0, 9.0), CGSize::new(48.0, 22.0)),
                    "Copy",
                    palette,
                    &self.target,
                    move |_| {
                        let _ = tx_copy.send(UiCommand::CopyText(copy_text.clone()));
                    },
                );
                row.addSubview(&copy_btn);

                let raw_c = item.raw_text.clone();
                let fmt_c = item.formatted_text.clone();
                let tx_fix = self.cmd_tx.clone();
                let fix_btn = make_quiet_button(
                    mtm,
                    NSRect::new(CGPoint::new(inner_w - 102.0, 9.0), CGSize::new(42.0, 22.0)),
                    "Fix",
                    palette,
                    &self.target,
                    move |_| {
                        let _ = tx_fix.send(UiCommand::ShowFixLast {
                            raw: raw_c.clone(),
                            formatted: fmt_c.clone(),
                            candidates: Vec::new(),
                        });
                    },
                );
                row.addSubview(&fix_btn);

                let del_id = item.id.clone();
                let tx_del = self.cmd_tx.clone();
                let del_btn = make_quiet_button(
                    mtm,
                    NSRect::new(CGPoint::new(inner_w - 54.0, 9.0), CGSize::new(42.0, 22.0)),
                    "Del",
                    palette,
                    &self.target,
                    move |_| {
                        let _ = tx_del.send(UiCommand::DeleteHistory(del_id.clone()));
                    },
                );
                row.addSubview(&del_btn);

                // Prominent Polished Dictation Body (flatten multi-line breaks cleanly for 2-line preview)
                let compact_body: String = item
                    .formatted_text
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join(" · ");
                let body = make_wrapping_label(
                    mtm,
                    NSRect::new(CGPoint::new(14.0, 36.0), CGSize::new(inner_w - 28.0, 40.0)),
                    &compact_body,
                    &font_regular(13.0),
                    palette.fg_text,
                    2,
                );
                row.addSubview(&body);

                // Subtle inline Raw ASR diff tile when formatted differs from raw
                if !item.raw_text.is_empty()
                    && item.raw_text.trim() != item.formatted_text.trim()
                {
                    let diff_tile = FlippedView::new(
                        mtm,
                        NSRect::new(CGPoint::new(14.0, 82.0), CGSize::new(inner_w - 28.0, 28.0)),
                    );
                    style_layer(
                        &diff_tile,
                        Some(palette.bg_tile),
                        7.0,
                        1.0,
                        Some(palette.border_rule),
                    );
                    let raw_tag = make_label(
                        mtm,
                        NSRect::new(CGPoint::new(8.0, 7.0), CGSize::new(34.0, 14.0)),
                        "RAW",
                        &font_mono_semibold(9.5),
                        palette.fg_tertiary,
                    );
                    diff_tile.addSubview(&raw_tag);

                    let raw_lbl = make_label(
                        mtm,
                        NSRect::new(
                            CGPoint::new(44.0, 6.0),
                            CGSize::new(inner_w - 178.0, 16.0),
                        ),
                        &item.raw_text,
                        &font_mono(10.5),
                        palette.fg_secondary,
                    );
                    diff_tile.addSubview(&raw_lbl);

                    let timing_lbl = make_label(
                        mtm,
                        NSRect::new(
                            CGPoint::new(inner_w - 156.0, 7.0),
                            CGSize::new(120.0, 14.0),
                        ),
                        &format!("ASR {} · LLM {}", item.asr_ms, item.format_ms),
                        &font_mono(9.5),
                        palette.fg_tertiary,
                    );
                    timing_lbl.setAlignment(NSTextAlignment::Right);
                    diff_tile.addSubview(&timing_lbl);
                    row.addSubview(&diff_tile);
                }

                doc.addSubview(&row);
                cy += rh + 10.0;
            }

            doc
        }

        // ---------------------------------------------------------------------
        // Pane 2: RECORDINGS (Dashed DropCard + DotBar Progress + Export .txt/.srt)
        // ---------------------------------------------------------------------
        fn build_recordings_pane(
            &self,
            mtm: MainThreadMarker,
            pane_w: f64,
            snapshot: &UiAppSnapshot,
            palette: &ThemePalette,
        ) -> Retained<FlippedView> {
            let inset = 24.0;
            let inner_w = (pane_w - inset * 2.0 - 14.0).max(460.0);
            let doc_h =
                (200.0 + snapshot.recordings.len() as f64 * 140.0 + 40.0).max(MAIN_WINDOW_H);
            let doc = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(pane_w - 14.0, doc_h)),
            );
            style_layer(&doc, Some(palette.bg_card), 0.0, 0.0, None);

            // Prominent DropCard (104pt, dashed CAShapeLayer border + glowing Dots.wave)
            let drop_card = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(inset, 24.0), CGSize::new(inner_w, 104.0)),
            );
            style_layer(&drop_card, Some(palette.bg_card_top), 16.0, 0.0, None);
            add_dashed_border(&drop_card, 16.0, palette.accent.with_alpha(0.42), 1.5);

            let wave = render_wave_emblem(3.0, 2.0, palette.accent, Some(palette.dot_unlit_text));
            let wiv = make_glowing_dot_image_view(mtm, 24.0, 32.0, &wave, palette.accent);
            drop_card.addSubview(&wiv);

            let dt = make_label(
                mtm,
                NSRect::new(CGPoint::new(82.0, 30.0), CGSize::new(inner_w - 230.0, 20.0)),
                "Drop audio or video to transcribe",
                &font_semibold(14.5),
                palette.fg_text,
            );
            drop_card.addSubview(&dt);

            let ds = make_label(
                mtm,
                NSRect::new(CGPoint::new(82.0, 54.0), CGSize::new(inner_w - 230.0, 18.0)),
                "Local Metal 4 Whisper (da/en) · .m4a, .mp3, .wav, .mp4, .mov",
                &font_regular(12.0),
                palette.fg_secondary,
            );
            drop_card.addSubview(&ds);

            let tx_choose = self.cmd_tx.clone();
            let choose_btn = make_pill_button(
                mtm,
                NSRect::new(CGPoint::new(inner_w - 138.0, 38.0), CGSize::new(118.0, 28.0)),
                "Choose a File…",
                palette,
                &self.target,
                move |_| {
                    if let Some(mtm_now) = MainThreadMarker::new() {
                        let panel = NSOpenPanel::openPanel(mtm_now);
                        panel.setCanChooseFiles(true);
                        panel.setCanChooseDirectories(false);
                        panel.setAllowsMultipleSelection(true);
                        if panel.runModal() == NSModalResponseOK {
                            let urls = panel.URLs();
                            let mut paths = Vec::new();
                            for url in urls.iter() {
                                if let Some(p) = url.path() {
                                    paths.push(PathBuf::from(p.to_string()));
                                }
                            }
                            if !paths.is_empty() {
                                let _ = tx_choose.send(UiCommand::DropAudioFiles(paths));
                            }
                        }
                    }
                },
            );
            drop_card.addSubview(&choose_btn);
            doc.addSubview(&drop_card);

            let mut cy = 152.0;
            let hdr = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, cy), CGSize::new(120.0, 20.0)),
                "Recordings",
                &font_semibold(15.0),
                palette.fg_text,
            );
            doc.addSubview(&hdr);
            let cnt = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset + 104.0, cy + 2.0), CGSize::new(260.0, 17.0)),
                &format!("{} kept · on this Mac only", snapshot.recordings.len()),
                &font_regular(12.0),
                palette.fg_tertiary,
            );
            doc.addSubview(&cnt);
            cy += 32.0;

            for rec in &snapshot.recordings {
                let card = make_card_view(
                    mtm,
                    NSRect::new(CGPoint::new(inset, cy), CGSize::new(inner_w, 130.0)),
                    palette,
                );
                let title = make_label(
                    mtm,
                    NSRect::new(CGPoint::new(16.0, 14.0), CGSize::new(inner_w - 236.0, 18.0)),
                    &rec.filename,
                    &font_semibold(13.5),
                    palette.fg_text,
                );
                card.addSubview(&title);

                let (dur_pill, dw) = make_badge_pill(
                    mtm,
                    16.0,
                    36.0,
                    &rec.duration_label,
                    palette.bg_tile,
                    palette.fg_secondary,
                    true,
                );
                card.addSubview(&dur_pill);
                let (st_pill, _) = make_badge_pill(
                    mtm,
                    22.0 + dw,
                    36.0,
                    &rec.status,
                    palette.accent.with_alpha(0.14),
                    palette.accent,
                    false,
                );
                card.addSubview(&st_pill);

                if rec.progress < 0.999 {
                    let bar = render_dot_progress_bar(
                        44,
                        3,
                        rec.progress,
                        3.0,
                        2.0,
                        palette.accent,
                        palette.dot_unlit_bar,
                    );
                    let biv = make_glowing_dot_image_view(mtm, 16.0, 72.0, &bar, palette.accent);
                    card.addSubview(&biv);
                    let pct = make_label(
                        mtm,
                        NSRect::new(CGPoint::new(158.0, 68.0), CGSize::new(60.0, 16.0)),
                        &format!("{:.0}%", rec.progress * 100.0),
                        &font_mono_semibold(12.0),
                        palette.accent,
                    );
                    card.addSubview(&pct);
                } else {
                    let tile = FlippedView::new(
                        mtm,
                        NSRect::new(CGPoint::new(16.0, 62.0), CGSize::new(inner_w - 32.0, 56.0)),
                    );
                    style_layer(
                        &tile,
                        Some(palette.bg_tile),
                        8.0,
                        1.0,
                        Some(palette.border_rule),
                    );
                    let preview = make_wrapping_label(
                        mtm,
                        NSRect::new(CGPoint::new(10.0, 7.0), CGSize::new(inner_w - 52.0, 42.0)),
                        &rec.transcript,
                        &font_mono(11.0),
                        palette.fg_label,
                        3,
                    );
                    tile.addSubview(&preview);
                    card.addSubview(&tile);
                }

                // Action pills: Copy · .txt · .srt
                let tx_copy = self.cmd_tx.clone();
                let txt_copy = rec.transcript.clone();
                let copy_btn = make_quiet_button(
                    mtm,
                    NSRect::new(CGPoint::new(inner_w - 196.0, 14.0), CGSize::new(54.0, 24.0)),
                    "Copy",
                    palette,
                    &self.target,
                    move |_| {
                        let _ = tx_copy.send(UiCommand::CopyText(txt_copy.clone()));
                    },
                );
                card.addSubview(&copy_btn);

                let txt_export = rec.transcript.clone();
                let fname_txt = format!("{}.txt", rec.filename);
                let txt_btn = make_quiet_button(
                    mtm,
                    NSRect::new(CGPoint::new(inner_w - 136.0, 14.0), CGSize::new(56.0, 24.0)),
                    ".txt",
                    palette,
                    &self.target,
                    move |_| {
                        save_text_with_panel(&fname_txt, &txt_export);
                    },
                );
                card.addSubview(&txt_btn);

                let srt_export = rec.srt.clone();
                let fname_srt = format!("{}.srt", rec.filename);
                let srt_btn = make_quiet_button(
                    mtm,
                    NSRect::new(CGPoint::new(inner_w - 74.0, 14.0), CGSize::new(56.0, 24.0)),
                    ".srt",
                    palette,
                    &self.target,
                    move |_| {
                        save_text_with_panel(&fname_srt, &srt_export);
                    },
                );
                card.addSubview(&srt_btn);

                doc.addSubview(&card);
                cy += 140.0;
            }

            doc
        }

        // ---------------------------------------------------------------------
        // Pane 3: DICTIONARY (Custom Segmented Pill Bar + Inline Composer + Rows)
        // ---------------------------------------------------------------------
        fn build_dictionary_pane(
            &self,
            mtm: MainThreadMarker,
            pane_w: f64,
            dict_tab: DictSubTab,
            snapshot: &UiAppSnapshot,
            palette: &ThemePalette,
            self_rc: &Rc<RefCell<Self>>,
        ) -> Retained<FlippedView> {
            let inset = 24.0;
            let inner_w = (pane_w - inset * 2.0 - 14.0).max(460.0);

            let row_count = match dict_tab {
                DictSubTab::Replacements => snapshot
                    .dictionary
                    .iter()
                    .filter(|e| e.kind != "fuzzy")
                    .count(),
                DictSubTab::Fuzzy => snapshot
                    .dictionary
                    .iter()
                    .filter(|e| e.kind == "fuzzy")
                    .count(),
                DictSubTab::Snippets => snapshot.snippets.len(),
                DictSubTab::AutoLearn => snapshot.auto_learn_candidates.len(),
            };
            let doc_h = (240.0 + row_count as f64 * 56.0 + 40.0).max(MAIN_WINDOW_H);
            let doc = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(pane_w - 14.0, doc_h)),
            );
            style_layer(&doc, Some(palette.bg_card), 0.0, 0.0, None);

            let title = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, 24.0), CGSize::new(180.0, 26.0)),
                "Dictionary",
                &font_semibold(20.0),
                palette.fg_text,
            );
            doc.addSubview(&title);

            let sub = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, 52.0), CGSize::new(inner_w, 16.0)),
                "Word-boundary-safe names, technical spellings, snippets, and auto-learn queue.",
                &font_regular(12.5),
                palette.fg_secondary,
            );
            doc.addSubview(&sub);

            // Custom matte segmented pill bar (#101113 well + continuous squircle active pill)
            let seg_w = 388.0;
            let seg_well = FlippedView::new(
                mtm,
                NSRect::new(
                    CGPoint::new(inset + inner_w - seg_w, 22.0),
                    CGSize::new(seg_w, 30.0),
                ),
            );
            style_layer(
                &seg_well,
                Some(palette.bg_well),
                10.0,
                1.0,
                Some(palette.border_card),
            );

            let al_label = format!("Auto-Learn ({})", snapshot.auto_learn_candidates.len());
            let tabs = [
                (DictSubTab::Replacements, "Replacements", 104.0),
                (DictSubTab::Fuzzy, "Fuzzy", 68.0),
                (DictSubTab::Snippets, "Snippets", 82.0),
                (DictSubTab::AutoLearn, al_label.as_str(), 124.0),
            ];
            let mut tx_pos = 4.0;
            for (kind, label, w) in tabs {
                let active = dict_tab == kind;
                let btn = NSButton::initWithFrame(
                    mtm.alloc(),
                    NSRect::new(CGPoint::new(tx_pos, 3.0), CGSize::new(w, 24.0)),
                );
                btn.setBordered(false);
                btn.setButtonType(NSButtonType::MomentaryPushIn);
                btn.setTitle(&NSString::from_str(label));
                btn.setAlignment(NSTextAlignment::Center);
                style_button_title(
                    &btn,
                    label,
                    &font_medium(11.5),
                    if active {
                        palette.fg_text
                    } else {
                        palette.fg_secondary
                    },
                );
                if active {
                    style_layer(
                        &btn,
                        Some(palette.bg_button),
                        7.0,
                        1.0,
                        Some(palette.border_card),
                    );
                }
                let st_seg = Rc::clone(&self.state);
                let weak_seg = Rc::downgrade(self_rc);
                let tag = self.target.register(move |_| {
                    st_seg.borrow_mut().dict_tab = kind;
                    if let Some(mtm_now) = MainThreadMarker::new()
                        && let Some(rc) = weak_seg.upgrade()
                    {
                        rc.borrow().rebuild(mtm_now, &rc);
                    }
                });
                self.target.wire_control(&btn, tag);
                seg_well.addSubview(&btn);
                tx_pos += w + 2.0;
            }
            doc.addSubview(&seg_well);

            let mut cy = 84.0;

            match dict_tab {
                DictSubTab::Replacements => {
                    let composer = make_card_view(
                        mtm,
                        NSRect::new(CGPoint::new(inset, cy), CGSize::new(inner_w, 58.0)),
                        palette,
                    );
                    let w1 = (inner_w - 124.0) * 0.48;
                    let (from_box, from_field) = make_padded_input_field(
                        mtm,
                        NSRect::new(CGPoint::new(14.0, 13.0), CGSize::new(w1, 32.0)),
                        "Heard as (e.g. cooper netties)",
                        "",
                        palette,
                        false,
                    );
                    let (to_box, to_field) = make_padded_input_field(
                        mtm,
                        NSRect::new(CGPoint::new(24.0 + w1, 13.0), CGSize::new(w1, 32.0)),
                        "Write as (e.g. Kubernetes)",
                        "",
                        palette,
                        false,
                    );
                    composer.addSubview(&from_box);
                    composer.addSubview(&to_box);

                    let f1 = from_field.clone();
                    let f2 = to_field.clone();
                    let tx = self.cmd_tx.clone();
                    let add_btn = make_pill_button(
                        mtm,
                        NSRect::new(CGPoint::new(inner_w - 86.0, 15.0), CGSize::new(72.0, 28.0)),
                        "+ Add",
                        palette,
                        &self.target,
                        move |_| {
                            let from = f1.stringValue().to_string().trim().to_string();
                            let to = f2.stringValue().to_string().trim().to_string();
                            if !to.is_empty() {
                                let _ = tx.send(UiCommand::AddDictEntry {
                                    kind: "replacement".to_string(),
                                    from: (!from.is_empty()).then_some(from),
                                    text: to,
                                });
                                f1.setStringValue(&NSString::from_str(""));
                                f2.setStringValue(&NSString::from_str(""));
                            }
                        },
                    );
                    composer.addSubview(&add_btn);
                    doc.addSubview(&composer);
                    cy += 74.0;

                    for entry in snapshot.dictionary.iter().filter(|e| e.kind != "fuzzy") {
                        self.add_dict_row(mtm, &doc, inset, cy, inner_w, entry, palette);
                        cy += 54.0;
                    }
                }
                DictSubTab::Fuzzy => {
                    let composer = make_card_view(
                        mtm,
                        NSRect::new(CGPoint::new(inset, cy), CGSize::new(inner_w, 58.0)),
                        palette,
                    );
                    let (term_box, term_field) = make_padded_input_field(
                        mtm,
                        NSRect::new(CGPoint::new(14.0, 13.0), CGSize::new(inner_w - 112.0, 32.0)),
                        "Technical term or proper noun (≥ 7 chars, word-boundary safe)",
                        "",
                        palette,
                        false,
                    );
                    composer.addSubview(&term_box);
                    let tf = term_field.clone();
                    let tx = self.cmd_tx.clone();
                    let add_btn = make_pill_button(
                        mtm,
                        NSRect::new(CGPoint::new(inner_w - 86.0, 15.0), CGSize::new(72.0, 28.0)),
                        "+ Add",
                        palette,
                        &self.target,
                        move |_| {
                            let term = tf.stringValue().to_string().trim().to_string();
                            if !term.is_empty() {
                                let _ = tx.send(UiCommand::AddDictEntry {
                                    kind: "fuzzy".to_string(),
                                    from: None,
                                    text: term,
                                });
                                tf.setStringValue(&NSString::from_str(""));
                            }
                        },
                    );
                    composer.addSubview(&add_btn);
                    doc.addSubview(&composer);
                    cy += 74.0;

                    for entry in snapshot.dictionary.iter().filter(|e| e.kind == "fuzzy") {
                        self.add_dict_row(mtm, &doc, inset, cy, inner_w, entry, palette);
                        cy += 54.0;
                    }
                }
                DictSubTab::Snippets => {
                    let composer = make_card_view(
                        mtm,
                        NSRect::new(CGPoint::new(inset, cy), CGSize::new(inner_w, 58.0)),
                        palette,
                    );
                    let w1 = (inner_w - 124.0) * 0.36;
                    let w2 = (inner_w - 124.0) * 0.64;
                    let (trig_box, trig_field) = make_padded_input_field(
                        mtm,
                        NSRect::new(CGPoint::new(14.0, 13.0), CGSize::new(w1, 32.0)),
                        "What you say (trigger)",
                        "",
                        palette,
                        false,
                    );
                    let (exp_box, exp_field) = make_padded_input_field(
                        mtm,
                        NSRect::new(CGPoint::new(24.0 + w1, 13.0), CGSize::new(w2, 32.0)),
                        "What Visk types (expansion)",
                        "",
                        palette,
                        false,
                    );
                    composer.addSubview(&trig_box);
                    composer.addSubview(&exp_box);

                    let f1 = trig_field.clone();
                    let f2 = exp_field.clone();
                    let tx = self.cmd_tx.clone();
                    let add_btn = make_pill_button(
                        mtm,
                        NSRect::new(CGPoint::new(inner_w - 86.0, 15.0), CGSize::new(72.0, 28.0)),
                        "+ Add",
                        palette,
                        &self.target,
                        move |_| {
                            let trigger = f1.stringValue().to_string().trim().to_string();
                            let expansion = f2.stringValue().to_string().trim().to_string();
                            if !trigger.is_empty() && !expansion.is_empty() {
                                let _ = tx.send(UiCommand::AddSnippet { trigger, expansion });
                                f1.setStringValue(&NSString::from_str(""));
                                f2.setStringValue(&NSString::from_str(""));
                            }
                        },
                    );
                    composer.addSubview(&add_btn);
                    doc.addSubview(&composer);
                    cy += 74.0;

                    for snip in &snapshot.snippets {
                        let row = FlippedView::new(
                            mtm,
                            NSRect::new(CGPoint::new(inset, cy), CGSize::new(inner_w, 48.0)),
                        );
                        style_layer(
                            &row,
                            Some(palette.bg_card_top),
                            10.0,
                            1.0,
                            Some(palette.border_rule),
                        );
                        let t_lbl = make_label(
                            mtm,
                            NSRect::new(CGPoint::new(14.0, 7.0), CGSize::new(inner_w - 80.0, 18.0)),
                            &format!("{}  →", snip.trigger),
                            &font_mono_semibold(12.0),
                            palette.accent,
                        );
                        row.addSubview(&t_lbl);
                        let e_lbl = make_label(
                            mtm,
                            NSRect::new(CGPoint::new(14.0, 25.0), CGSize::new(inner_w - 80.0, 16.0)),
                            &snip.expansion.replace('\n', " ↵ "),
                            &font_regular(11.5),
                            palette.fg_secondary,
                        );
                        row.addSubview(&e_lbl);

                        let trig = snip.trigger.clone();
                        let tx = self.cmd_tx.clone();
                        let rm_btn = make_quiet_button(
                            mtm,
                            NSRect::new(CGPoint::new(inner_w - 44.0, 12.0), CGSize::new(30.0, 24.0)),
                            "×",
                            palette,
                            &self.target,
                            move |_| {
                                let _ = tx.send(UiCommand::RemoveSnippet(trig.clone()));
                            },
                        );
                        row.addSubview(&rm_btn);
                        doc.addSubview(&row);
                        cy += 54.0;
                    }
                }
                DictSubTab::AutoLearn => {
                    if snapshot.auto_learn_candidates.is_empty() {
                        let empty = make_label(
                            mtm,
                            NSRect::new(CGPoint::new(inset, cy + 20.0), CGSize::new(inner_w, 20.0)),
                            "No pending auto-learn corrections. Edit a pasted word and Visk learns it safely.",
                            &font_regular(12.5),
                            palette.fg_secondary,
                        );
                        doc.addSubview(&empty);
                    } else {
                        for (from, to) in &snapshot.auto_learn_candidates {
                            let row = make_card_view(
                                mtm,
                                NSRect::new(CGPoint::new(inset, cy), CGSize::new(inner_w, 50.0)),
                                palette,
                            );
                            let lbl = make_label(
                                mtm,
                                NSRect::new(
                                    CGPoint::new(16.0, 15.0),
                                    CGSize::new(inner_w - 180.0, 20.0),
                                ),
                                &format!("{from}  →  {to}"),
                                &font_mono_semibold(12.5),
                                palette.fg_text,
                            );
                            row.addSubview(&lbl);

                            let f1 = from.clone();
                            let t1 = to.clone();
                            let tx1 = self.cmd_tx.clone();
                            let add_btn = make_pill_button(
                                mtm,
                                NSRect::new(
                                    CGPoint::new(inner_w - 150.0, 12.0),
                                    CGSize::new(72.0, 26.0),
                                ),
                                "Approve",
                                palette,
                                &self.target,
                                move |_| {
                                    let _ = tx1.send(UiCommand::ApproveAutoLearn {
                                        from: f1.clone(),
                                        to: t1.clone(),
                                    });
                                },
                            );
                            row.addSubview(&add_btn);

                            let f2 = from.clone();
                            let tx2 = self.cmd_tx.clone();
                            let dis_btn = make_quiet_button(
                                mtm,
                                NSRect::new(
                                    CGPoint::new(inner_w - 72.0, 12.0),
                                    CGSize::new(60.0, 26.0),
                                ),
                                "Dismiss",
                                palette,
                                &self.target,
                                move |_| {
                                    let _ = tx2.send(UiCommand::DismissAutoLearn {
                                        from: f2.clone(),
                                    });
                                },
                            );
                            row.addSubview(&dis_btn);
                            doc.addSubview(&row);
                            cy += 58.0;
                        }
                    }
                }
            }

            doc
        }

        #[allow(clippy::too_many_arguments)]
        fn add_dict_row(
            &self,
            mtm: MainThreadMarker,
            doc: &FlippedView,
            inset: f64,
            cy: f64,
            inner_w: f64,
            entry: &crate::ui::UiDictEntry,
            palette: &ThemePalette,
        ) {
            let row = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(inset, cy), CGSize::new(inner_w, 48.0)),
            );
            style_layer(
                &row,
                Some(palette.bg_card_top),
                10.0,
                1.0,
                Some(palette.border_rule),
            );

            let line_text = match &entry.from {
                Some(f) if !f.is_empty() => format!("{f}  →  {}", entry.text),
                _ => entry.text.clone(),
            };
            let main_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(14.0, 7.0), CGSize::new(inner_w - 86.0, 18.0)),
                &line_text,
                &font_mono_semibold(12.5),
                palette.fg_text,
            );
            row.addSubview(&main_lbl);

            let sub_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(14.0, 26.0), CGSize::new(inner_w - 86.0, 15.0)),
                &format!("{} · Word-boundary safe", entry.source),
                &font_regular(11.0),
                palette.fg_tertiary,
            );
            row.addSubview(&sub_lbl);

            let rm_text = entry.text.clone();
            let tx = self.cmd_tx.clone();
            let rm_btn = make_quiet_button(
                mtm,
                NSRect::new(CGPoint::new(inner_w - 44.0, 12.0), CGSize::new(30.0, 24.0)),
                "×",
                palette,
                &self.target,
                move |_| {
                    let _ = tx.send(UiCommand::RemoveDictEntry {
                        text: rm_text.clone(),
                    });
                },
            );
            row.addSubview(&rm_btn);
            doc.addSubview(&row);
        }

        // ---------------------------------------------------------------------
        // Pane 4: MODELS (Architecture/Speed Pills + Warm LED Lamps + DotSwitch LLM)
        // ---------------------------------------------------------------------
        fn build_models_pane(
            &self,
            mtm: MainThreadMarker,
            pane_w: f64,
            snapshot: &UiAppSnapshot,
            palette: &ThemePalette,
        ) -> Retained<FlippedView> {
            let inset = 24.0;
            let inner_w = (pane_w - inset * 2.0 - 14.0).max(460.0);
            let row_h = 82.0;
            let card_h = (snapshot.models.len().max(1) as f64) * row_h;
            let doc_h = (106.0 + card_h + 150.0).max(MAIN_WINDOW_H);
            let doc = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(pane_w - 14.0, doc_h)),
            );
            style_layer(&doc, Some(palette.bg_card), 0.0, 0.0, None);

            let title = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, 24.0), CGSize::new(inner_w, 26.0)),
                "Models",
                &font_semibold(20.0),
                palette.fg_text,
            );
            doc.addSubview(&title);

            let sub = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, 52.0), CGSize::new(inner_w, 16.0)),
                "Warm in Apple Silicon Metal 4 RAM. Reuses shared weights — zero disk duplication.",
                &font_regular(12.5),
                palette.fg_secondary,
            );
            doc.addSubview(&sub);

            let eyebrow = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, 78.0), CGSize::new(inner_w, 14.0)),
                "SPEECH RECOGNITION (LOCAL METAL 4 & DGX SPARK REMOTE)",
                &font_semibold(10.0),
                palette.fg_tertiary,
            );
            doc.addSubview(&eyebrow);

            let list_card = make_card_view(
                mtm,
                NSRect::new(CGPoint::new(inset, 96.0), CGSize::new(inner_w, card_h)),
                palette,
            );

            for (i, model) in snapshot.models.iter().enumerate() {
                let ry = (i as f64) * row_h;
                let (lamp_col, glow) = if model.active && model.warm {
                    (palette.accent, true)
                } else if model.active {
                    (palette.accent.with_alpha(0.65), true)
                } else if model.installed || model.is_remote {
                    (palette.accent.with_alpha(0.35), false)
                } else {
                    (palette.lamp_off, false)
                };
                let lamp = make_status_lamp(mtm, 18.0, ry + 36.0, lamp_col, glow);
                list_card.addSubview(&lamp);

                let name_lbl = make_label(
                    mtm,
                    NSRect::new(CGPoint::new(40.0, ry + 10.0), CGSize::new(inner_w - 160.0, 20.0)),
                    &model.name,
                    &font_semibold(13.5),
                    palette.fg_text,
                );
                list_card.addSubview(&name_lbl);

                let sub_lbl = make_label(
                    mtm,
                    NSRect::new(
                        CGPoint::new(40.0, ry + 30.0),
                        CGSize::new((inner_w - 160.0).max(120.0), 16.0),
                    ),
                    &model.subtitle,
                    &font_regular(11.5),
                    palette.fg_secondary,
                );
                list_card.addSubview(&sub_lbl);

                // Architecture / Warm / Size pill badges cleanly on Row 3 (zero overlap with description!)
                let mut bx = 40.0;
                if model.warm {
                    let (p, w) = make_badge_pill(
                        mtm,
                        bx,
                        ry + 51.0,
                        "WARM · METAL 4",
                        palette.accent.with_alpha(0.16),
                        palette.accent,
                        true,
                    );
                    list_card.addSubview(&p);
                    bx += w + 6.0;
                } else if model.is_remote {
                    let (p, w) = make_badge_pill(
                        mtm,
                        bx,
                        ry + 51.0,
                        "REMOTE · DGX SPARK",
                        Rgba::hex_alpha(0x4C9BFF, 0.16),
                        Rgba::hex(0x4C9BFF),
                        true,
                    );
                    list_card.addSubview(&p);
                    bx += w + 6.0;
                } else if model.installed {
                    let (p, w) = make_badge_pill(
                        mtm,
                        bx,
                        ry + 51.0,
                        "ON THIS MAC",
                        palette.bg_tile,
                        palette.fg_secondary,
                        true,
                    );
                    list_card.addSubview(&p);
                    bx += w + 6.0;
                }

                let (sz_p, _) = make_badge_pill(
                    mtm,
                    bx,
                    ry + 51.0,
                    &model.size_label,
                    palette.bg_tile,
                    palette.fg_secondary,
                    true,
                );
                list_card.addSubview(&sz_p);

                if model.active {
                    let (act_pill, _) = make_badge_pill(
                        mtm,
                        inner_w - 86.0,
                        ry + 32.0,
                        "Active",
                        palette.accent.with_alpha(0.18),
                        palette.accent,
                        false,
                    );
                    list_card.addSubview(&act_pill);
                } else {
                    let id = model.id.clone();
                    let tx = self.cmd_tx.clone();
                    let label = if model.installed || model.is_remote {
                        "Switch"
                    } else {
                        "Download"
                    };
                    let btn = make_quiet_button(
                        mtm,
                        NSRect::new(
                            CGPoint::new(inner_w - 104.0, ry + 28.0),
                            CGSize::new(86.0, 26.0),
                        ),
                        label,
                        palette,
                        &self.target,
                        move |_| {
                            let _ = tx.send(UiCommand::SelectModel(id.clone()));
                        },
                    );
                    list_card.addSubview(&btn);
                }

                if i + 1 < snapshot.models.len() {
                    add_hairline(
                        mtm,
                        &list_card,
                        NSRect::new(
                            CGPoint::new(16.0, ry + row_h - 1.0),
                            CGSize::new(inner_w - 32.0, 1.0),
                        ),
                        palette.border_rule,
                    );
                }
            }
            doc.addSubview(&list_card);

            // Dedicated Warm Metal Formatter Card with custom DotSwitch
            let fy = 96.0 + card_h + 24.0;
            let f_eyebrow = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, fy), CGSize::new(inner_w, 14.0)),
                "TEXT FORMATTER (WARM METAL LLM)",
                &font_semibold(10.0),
                palette.fg_tertiary,
            );
            doc.addSubview(&f_eyebrow);

            let fmt_card = make_card_view(
                mtm,
                NSRect::new(CGPoint::new(inset, fy + 20.0), CGSize::new(inner_w, 74.0)),
                palette,
            );
            let f_lamp = make_status_lamp(
                mtm,
                18.0,
                32.0,
                if snapshot.formatter_warm {
                    palette.semantic_green
                } else {
                    palette.lamp_off
                },
                snapshot.formatter_warm,
            );
            fmt_card.addSubview(&f_lamp);
            let f_name = make_label(
                mtm,
                NSRect::new(CGPoint::new(40.0, 15.0), CGSize::new(inner_w - 120.0, 20.0)),
                if snapshot.formatter_warm {
                    "Danglish Qwen3-4B (Metal 4) · WARM"
                } else {
                    "Danglish Qwen3-4B (Metal 4) · STANDBY"
                },
                &font_semibold(13.5),
                palette.fg_text,
            );
            fmt_card.addSubview(&f_name);
            let f_sub = make_label(
                mtm,
                NSRect::new(CGPoint::new(40.0, 39.0), CGSize::new(inner_w - 120.0, 16.0)),
                "Bilingual Danglish cleanup, per-app tone adaptation & Command Mode",
                &font_regular(11.5),
                palette.fg_secondary,
            );
            fmt_card.addSubview(&f_sub);

            let tx_fmt = self.cmd_tx.clone();
            let fmt_sw = DotSwitch::new(
                mtm,
                inner_w - 54.0,
                27.0,
                snapshot.formatting_enabled,
                *palette,
                move |on| {
                    let _ = tx_fmt.send(UiCommand::ToggleFormatting(on));
                },
            );
            fmt_card.addSubview(&fmt_sw);
            doc.addSubview(&fmt_card);

            doc
        }

        // ---------------------------------------------------------------------
        // Pane 5: SETTINGS (2-Column Bento Grid w/ DotSwitch, 7 Swatches, Mode Pills)
        // ---------------------------------------------------------------------
        fn build_settings_pane(
            &self,
            mtm: MainThreadMarker,
            pane_w: f64,
            snapshot: &UiAppSnapshot,
            palette: &ThemePalette,
            self_rc: &Rc<RefCell<Self>>,
        ) -> Retained<FlippedView> {
            let inset = 24.0;
            let inner_w = (pane_w - inset * 2.0 - 14.0).max(460.0);
            let col_gap = 16.0;
            let col_w = (inner_w - col_gap) * 0.5;
            let doc_h = 716.0f64.max(MAIN_WINDOW_H);

            let doc = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(pane_w - 14.0, doc_h)),
            );
            style_layer(&doc, Some(palette.bg_card), 0.0, 0.0, None);

            let title = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, 18.0), CGSize::new(inner_w, 24.0)),
                "Settings",
                &font_semibold(20.0),
                palette.fg_text,
            );
            doc.addSubview(&title);

            let sub = make_label(
                mtm,
                NSRect::new(CGPoint::new(inset, 44.0), CGSize::new(inner_w, 15.0)),
                "Visk 2.0 · Native Rust + Apple Silicon Metal 4",
                &font_regular(12.0),
                palette.fg_secondary,
            );
            doc.addSubview(&sub);

            let left_x = inset;
            let right_x = inset + col_w + col_gap;

            // --- LEFT COL 1: KEYS & LOCAL CONTEXT ---
            let k_eye = make_label(
                mtm,
                NSRect::new(CGPoint::new(left_x, 66.0), CGSize::new(col_w, 13.0)),
                "KEYS & LOCAL CONTEXT",
                &font_semibold(10.0),
                palette.fg_tertiary,
            );
            doc.addSubview(&k_eye);

            let ctx_card = make_card_view(
                mtm,
                NSRect::new(CGPoint::new(left_x, 82.0), CGSize::new(col_w, 134.0)),
                palette,
            );
            let hk_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(16.0, 10.0), CGSize::new(col_w - 130.0, 17.0)),
                "Global hotkey",
                &font_medium(12.5),
                palette.fg_text,
            );
            ctx_card.addSubview(&hk_lbl);
            let hk_text = if snapshot.hotkey_label.is_empty() {
                "Fn / ⌥+Fn"
            } else {
                &snapshot.hotkey_label
            };
            let (hk_pill, hw) = make_badge_pill(
                mtm,
                col_w - 16.0 - ((hk_text.len() as f64) * 6.2 + 16.0).max(60.0),
                9.0,
                hk_text,
                palette.accent.with_alpha(0.16),
                palette.accent,
                true,
            );
            let _ = hw;
            ctx_card.addSubview(&hk_pill);

            add_hairline(
                mtm,
                &ctx_card,
                NSRect::new(CGPoint::new(16.0, 36.0), CGSize::new(col_w - 32.0, 1.0)),
                palette.border_rule,
            );

            let tx_ctx = self.cmd_tx.clone();
            add_dot_switch_row(
                mtm,
                &ctx_card,
                36.0,
                col_w,
                "Local screen context",
                Some("Reads app & symbols in RAM only"),
                snapshot.local_context_enabled,
                palette,
                move |on| {
                    let _ = tx_ctx.send(UiCommand::ToggleLocalContext(on));
                },
            );

            add_hairline(
                mtm,
                &ctx_card,
                NSRect::new(CGPoint::new(16.0, 84.0), CGSize::new(col_w - 32.0, 1.0)),
                palette.border_rule,
            );

            let tx_fmt = self.cmd_tx.clone();
            add_dot_switch_row(
                mtm,
                &ctx_card,
                84.0,
                col_w,
                "Smart formatting",
                Some("Danglish Qwen3-4B tone & punctuation"),
                snapshot.formatting_enabled,
                palette,
                move |on| {
                    let _ = tx_fmt.send(UiCommand::ToggleFormatting(on));
                },
            );
            doc.addSubview(&ctx_card);

            // --- LEFT COL 2: AUDIO, DUCKING, SOUNDS & WHISPER MODE ---
            let a_eye = make_label(
                mtm,
                NSRect::new(CGPoint::new(left_x, 226.0), CGSize::new(col_w, 13.0)),
                "AUDIO & DUCKING",
                &font_semibold(10.0),
                palette.fg_tertiary,
            );
            doc.addSubview(&a_eye);

            let audio_card = make_card_view(
                mtm,
                NSRect::new(CGPoint::new(left_x, 242.0), CGSize::new(col_w, 452.0)),
                palette,
            );
            let mic_icon = make_sf_symbol_view(
                mtm,
                NSRect::new(CGPoint::new(16.0, 11.0), CGSize::new(14.0, 14.0)),
                "mic.fill",
                12.0,
                unsafe { NSFontWeightMedium },
                palette.accent,
            );
            audio_card.addSubview(&mic_icon);

            let sr_khz_str = if snapshot.mic_sample_rate_hz >= 1000 {
                if snapshot.mic_sample_rate_hz.is_multiple_of(1000) {
                    format!("{} kHz", snapshot.mic_sample_rate_hz / 1000)
                } else {
                    format!("{:.1} kHz", snapshot.mic_sample_rate_hz as f64 / 1000.0)
                }
            } else {
                String::new()
            };
            let (sr_pill, actual_sr_w) = if !sr_khz_str.is_empty() {
                let (pill, w) = make_badge_pill(
                    mtm,
                    0.0,
                    9.0,
                    &sr_khz_str,
                    palette.bg_tile,
                    palette.fg_secondary,
                    true,
                );
                pill.setFrameOrigin(CGPoint::new(col_w - 16.0 - w, 9.0));
                (Some(pill), w)
            } else {
                (None, 0.0)
            };
            let mic_t = make_label(
                mtm,
                NSRect::new(
                    CGPoint::new(36.0, 10.0),
                    CGSize::new((col_w - 60.0 - actual_sr_w).max(80.0), 17.0),
                ),
                if snapshot.mic_name.is_empty() {
                    "Mac's Choice"
                } else {
                    &snapshot.mic_name
                },
                &font_medium(12.0),
                palette.fg_text,
            );
            audio_card.addSubview(&mic_t);
            if let Some(sr_pill) = sr_pill {
                audio_card.addSubview(&sr_pill);
            }

            add_hairline(
                mtm,
                &audio_card,
                NSRect::new(CGPoint::new(16.0, 34.0), CGSize::new(col_w - 32.0, 1.0)),
                palette.border_rule,
            );

            let duck_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(16.0, 40.0), CGSize::new(col_w - 86.0, 15.0)),
                "Audio ducking while speaking",
                &font_regular(11.0),
                palette.fg_secondary,
            );
            audio_card.addSubview(&duck_lbl);

            let duck_pct = make_label(
                mtm,
                NSRect::new(CGPoint::new(col_w - 64.0, 40.0), CGSize::new(48.0, 15.0)),
                &format!("{}%", snapshot.audio_ducking_level),
                &font_mono_semibold(11.0),
                palette.accent,
            );
            duck_pct.setAlignment(NSTextAlignment::Right);
            audio_card.addSubview(&duck_pct);

            let slider = NSSlider::initWithFrame(
                mtm.alloc(),
                NSRect::new(CGPoint::new(16.0, 56.0), CGSize::new(col_w - 32.0, 18.0)),
            );
            slider.setMinValue(0.0);
            slider.setMaxValue(100.0);
            slider.setDoubleValue(snapshot.audio_ducking_level as f64);
            slider.setContinuous(false);
            let tx_duck = self.cmd_tx.clone();
            let pct_lbl = duck_pct.clone();
            let s_tag = self.target.register(move |sender| {
                let val: f64 = unsafe { msg_send![sender, doubleValue] };
                let lvl = val.round().clamp(0.0, 100.0) as u8;
                pct_lbl.setStringValue(&NSString::from_str(&format!("{lvl}%")));
                let _ = tx_duck.send(UiCommand::SetDuckingLevel(lvl));
            });
            self.target.wire_control(&slider, s_tag);
            audio_card.addSubview(&slider);

            add_hairline(
                mtm,
                &audio_card,
                NSRect::new(CGPoint::new(16.0, 80.0), CGSize::new(col_w - 32.0, 1.0)),
                palette.border_rule,
            );

            let snd_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(16.0, 86.0), CGSize::new(col_w - 32.0, 14.0)),
                "Dictation feedback sound",
                &font_regular(11.0),
                palette.fg_secondary,
            );
            audio_card.addSubview(&snd_lbl);

            // Segmented tactile sound style picker: Glass | Droplet | Tap | Tink | Off
            let snd_well_w = col_w - 32.0;
            let snd_well = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(16.0, 103.0), CGSize::new(snd_well_w, 25.0)),
            );
            style_layer(
                &snd_well,
                Some(palette.bg_well),
                8.0,
                1.0,
                Some(palette.border_card),
            );
            let active_style = if snapshot.sound_style.trim().is_empty() {
                "subtle_glass"
            } else {
                snapshot.sound_style.trim()
            };
            let sound_presets = [
                ("subtle_glass", "Glass"),
                ("warm_droplet", "Droplet"),
                ("soft_tap", "Tap"),
                ("macos_tink", "Tink"),
                ("off", "Off"),
            ];
            let seg_btn_w = (snd_well_w - 14.0) / (sound_presets.len() as f64);
            for (i, &(style_id, label)) in sound_presets.iter().enumerate() {
                let is_sel = active_style.eq_ignore_ascii_case(style_id);
                let bx = 3.0 + (i as f64) * (seg_btn_w + 2.0);
                let sbtn = NSButton::initWithFrame(
                    mtm.alloc(),
                    NSRect::new(CGPoint::new(bx, 2.5), CGSize::new(seg_btn_w, 20.0)),
                );
                sbtn.setBordered(false);
                sbtn.setButtonType(NSButtonType::MomentaryPushIn);
                sbtn.setTitle(&NSString::from_str(label));
                sbtn.setAlignment(NSTextAlignment::Center);
                style_button_title(
                    &sbtn,
                    label,
                    &font_medium(10.5),
                    if is_sel {
                        palette.fg_text
                    } else {
                        palette.fg_secondary
                    },
                );
                if is_sel {
                    style_layer(
                        &sbtn,
                        Some(palette.bg_button),
                        6.0,
                        1.0,
                        Some(palette.border_card),
                    );
                }
                let tx_snd = self.cmd_tx.clone();
                let st_snd = Rc::clone(&self.state);
                let weak_snd = Rc::downgrade(self_rc);
                let style_owned = style_id.to_string();
                let stag = self.target.register(move |_| {
                    st_snd.borrow_mut().snapshot.sound_style = style_owned.clone();
                    let _ = tx_snd.send(UiCommand::SetSoundStyle(style_owned.clone()));
                    if let Some(mtm_now) = MainThreadMarker::new()
                        && let Some(rc) = weak_snd.upgrade()
                    {
                        rc.borrow().rebuild(mtm_now, &rc);
                    }
                });
                self.target.wire_control(&sbtn, stag);
                snd_well.addSubview(&sbtn);
            }
            audio_card.addSubview(&snd_well);

            add_hairline(
                mtm,
                &audio_card,
                NSRect::new(CGPoint::new(16.0, 134.0), CGSize::new(col_w - 32.0, 1.0)),
                palette.border_rule,
            );

            // AirPods 48 kHz High Stereo + <100ms Instant Mic selector + live status pill
            let active_hfp = if snapshot.airpods_hfp_mode.trim().is_empty() {
                "high_stereo_instant_mic"
            } else {
                snapshot.airpods_hfp_mode.trim()
            };
            let hfp_title = make_label(
                mtm,
                NSRect::new(CGPoint::new(16.0, 141.0), CGSize::new(col_w - 170.0, 16.0)),
                "AirPods 48 kHz Stereo",
                &font_medium(12.0),
                palette.fg_text,
            );
            audio_card.addSubview(&hfp_title);

            let hfp_status_str = if snapshot.airpods_hfp_status_label.trim().is_empty() {
                "No AirPods Connected"
            } else {
                snapshot.airpods_hfp_status_label.trim()
            };
            let (hfp_bg, hfp_fg) = match snapshot.airpods_hfp_status_kind.as_str() {
                "active" => (
                    palette.semantic_green.with_alpha(0.16),
                    palette.semantic_green,
                ),
                "adopted" => (palette.accent.with_alpha(0.16), palette.accent),
                "blocked" => (palette.semantic_red.with_alpha(0.16), palette.semantic_red),
                _ => (palette.bg_tile, palette.fg_tertiary),
            };
            let (hfp_pill, actual_hfp_w) = make_badge_pill(
                mtm,
                0.0,
                140.0,
                hfp_status_str,
                hfp_bg,
                hfp_fg,
                false,
            );
            hfp_pill.setFrameOrigin(CGPoint::new(col_w - 16.0 - actual_hfp_w, 140.0));
            audio_card.addSubview(&hfp_pill);

            let hfp_well = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(16.0, 162.0), CGSize::new(snd_well_w, 26.0)),
            );
            style_layer(
                &hfp_well,
                Some(palette.bg_well),
                8.0,
                1.0,
                Some(palette.border_card),
            );
            let hfp_modes = [
                ("high_stereo_instant_mic", "48 kHz + Instant"),
                ("high_stereo_only", "48 kHz Only"),
                ("off", "Off"),
            ];
            let hfp_btn_w = (snd_well_w - 10.0) / 3.0;
            for (i, &(mode_id, label)) in hfp_modes.iter().enumerate() {
                let is_sel = active_hfp.eq_ignore_ascii_case(mode_id);
                let bx = 3.0 + (i as f64) * (hfp_btn_w + 2.0);
                let hbtn = NSButton::initWithFrame(
                    mtm.alloc(),
                    NSRect::new(CGPoint::new(bx, 3.0), CGSize::new(hfp_btn_w, 20.0)),
                );
                hbtn.setBordered(false);
                hbtn.setButtonType(NSButtonType::MomentaryPushIn);
                hbtn.setTitle(&NSString::from_str(label));
                hbtn.setAlignment(NSTextAlignment::Center);
                style_button_title(
                    &hbtn,
                    label,
                    &font_medium(10.0),
                    if is_sel {
                        palette.fg_text
                    } else {
                        palette.fg_secondary
                    },
                );
                if is_sel {
                    style_layer(
                        &hbtn,
                        Some(palette.bg_button),
                        6.0,
                        1.0,
                        Some(palette.border_card),
                    );
                }
                let tx_hfp = self.cmd_tx.clone();
                let st_hfp = Rc::clone(&self.state);
                let weak_hfp = Rc::downgrade(self_rc);
                let mode_owned = mode_id.to_string();
                let htag = self.target.register(move |_| {
                    st_hfp.borrow_mut().snapshot.airpods_hfp_mode = mode_owned.clone();
                    let _ = tx_hfp.send(UiCommand::SetAirpodsHfpMode(mode_owned.clone()));
                    if let Some(mtm_now) = MainThreadMarker::new()
                        && let Some(rc) = weak_hfp.upgrade()
                    {
                        rc.borrow().rebuild(mtm_now, &rc);
                    }
                });
                self.target.wire_control(&hbtn, htag);
                hfp_well.addSubview(&hbtn);
            }
            audio_card.addSubview(&hfp_well);

            // Optional desk toggle: Keep AirPods output-only (use MacBook mic array)
            let tx_desk = self.cmd_tx.clone();
            add_dot_switch_row(
                mtm,
                &audio_card,
                194.0,
                col_w,
                "At desk: use MacBook mic",
                Some("Keep AirPods output-only (48 kHz stereo)"),
                snapshot.prefer_builtin_mic,
                palette,
                move |on| {
                    let _ = tx_desk.send(UiCommand::TogglePreferBuiltinMic(on));
                },
            );

            add_hairline(
                mtm,
                &audio_card,
                NSRect::new(CGPoint::new(16.0, 246.0), CGSize::new(col_w - 32.0, 1.0)),
                palette.border_rule,
            );

            // Whisper Mode segmented picker: Off | Auto | Boost
            let active_whisper = if snapshot.whisper_mode.trim().is_empty() {
                "auto"
            } else {
                snapshot.whisper_mode.trim()
            };
            let is_whisper_boost = active_whisper.eq_ignore_ascii_case("boost");
            let is_whisper_off = active_whisper.eq_ignore_ascii_case("off");

            let wm_title = make_label(
                mtm,
                NSRect::new(CGPoint::new(16.0, 253.0), CGSize::new(col_w - 110.0, 16.0)),
                "Whisper Mode",
                &font_medium(12.0),
                palette.fg_text,
            );
            audio_card.addSubview(&wm_title);

            let (wm_badge_text, wm_badge_bg, wm_badge_fg) = if is_whisper_boost {
                ("BOOST", palette.accent.with_alpha(0.18), palette.accent)
            } else if is_whisper_off {
                ("OFF", palette.bg_tile, palette.fg_tertiary)
            } else {
                ("AUTO", palette.semantic_green.with_alpha(0.15), palette.semantic_green)
            };
            let (wm_pill, actual_wm_w) = make_badge_pill(
                mtm,
                0.0,
                252.0,
                wm_badge_text,
                wm_badge_bg,
                wm_badge_fg,
                true,
            );
            wm_pill.setFrameOrigin(CGPoint::new(col_w - 16.0 - actual_wm_w, 252.0));
            audio_card.addSubview(&wm_pill);

            let wm_sub = make_label(
                mtm,
                NSRect::new(CGPoint::new(16.0, 270.0), CGSize::new(col_w - 32.0, 13.0)),
                "Lifts quiet speech & repairs whispered minimal pairs",
                &font_regular(10.0),
                palette.fg_tertiary,
            );
            audio_card.addSubview(&wm_sub);

            let wm_well = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(16.0, 287.0), CGSize::new(snd_well_w, 26.0)),
            );
            style_layer(
                &wm_well,
                Some(palette.bg_well),
                8.0,
                1.0,
                Some(palette.border_card),
            );
            let whisper_modes = [("off", "Off"), ("auto", "Auto"), ("boost", "Boost")];
            let wm_btn_w = (snd_well_w - 10.0) / 3.0;
            for (i, &(mode_id, label)) in whisper_modes.iter().enumerate() {
                let is_sel = active_whisper.eq_ignore_ascii_case(mode_id);
                let bx = 3.0 + (i as f64) * (wm_btn_w + 2.0);
                let wbtn = NSButton::initWithFrame(
                    mtm.alloc(),
                    NSRect::new(CGPoint::new(bx, 3.0), CGSize::new(wm_btn_w, 20.0)),
                );
                wbtn.setBordered(false);
                wbtn.setButtonType(NSButtonType::MomentaryPushIn);
                wbtn.setTitle(&NSString::from_str(label));
                wbtn.setAlignment(NSTextAlignment::Center);
                style_button_title(
                    &wbtn,
                    label,
                    &font_medium(11.0),
                    if is_sel {
                        if mode_id == "boost" {
                            palette.accent
                        } else {
                            palette.fg_text
                        }
                    } else {
                        palette.fg_secondary
                    },
                );
                if is_sel {
                    style_layer(
                        &wbtn,
                        Some(palette.bg_button),
                        6.0,
                        1.0,
                        Some(if mode_id == "boost" {
                            palette.accent.with_alpha(0.45)
                        } else {
                            palette.border_card
                        }),
                    );
                }
                let tx_wm = self.cmd_tx.clone();
                let st_wm = Rc::clone(&self.state);
                let weak_wm = Rc::downgrade(self_rc);
                let mode_owned = mode_id.to_string();
                let wtag = self.target.register(move |_| {
                    st_wm.borrow_mut().snapshot.whisper_mode = mode_owned.clone();
                    let _ = tx_wm.send(UiCommand::SetWhisperMode(mode_owned.clone()));
                    if let Some(mtm_now) = MainThreadMarker::new()
                        && let Some(rc) = weak_wm.upgrade()
                    {
                        rc.borrow().rebuild(mtm_now, &rc);
                    }
                });
                self.target.wire_control(&wbtn, wtag);
                wm_well.addSubview(&wbtn);
            }
            audio_card.addSubview(&wm_well);

            // Dynamic macOS Voice Isolation Warning / AirPods Pro 3 Tip + 1-click Native Apple Mic Mode Picker
            let show_voice_iso_warn = snapshot.voice_isolation_active && !is_whisper_off;
            let tip_box = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(16.0, 322.0), CGSize::new(snd_well_w, 114.0)),
            );
            style_layer(
                &tip_box,
                Some(if show_voice_iso_warn {
                    palette.accent.with_alpha(0.12)
                } else if is_whisper_boost {
                    palette.accent.with_alpha(0.07)
                } else {
                    palette.bg_well
                }),
                9.0,
                1.0,
                Some(if show_voice_iso_warn {
                    palette.accent.with_alpha(0.55)
                } else if is_whisper_boost {
                    palette.accent.with_alpha(0.28)
                } else {
                    palette.border_field
                }),
            );
            let tip_icon = make_sf_symbol_view(
                mtm,
                NSRect::new(CGPoint::new(10.0, 10.0), CGSize::new(13.0, 13.0)),
                if show_voice_iso_warn {
                    "exclamationmark.triangle.fill"
                } else if is_whisper_boost {
                    "waveform.badge.mic"
                } else {
                    "info.circle"
                },
                11.5,
                unsafe { NSFontWeightMedium },
                if show_voice_iso_warn || is_whisper_boost {
                    palette.accent
                } else {
                    palette.fg_secondary
                },
            );
            tip_box.addSubview(&tip_icon);

            let tip_text = if show_voice_iso_warn {
                "macOS Voice Isolation is ON — AirPods Pro 3 will gate quiet whispers. Click to switch to Standard or Wide Spectrum.".to_string()
            } else {
                snapshot
                    .mic_whisper_tip
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        if is_whisper_boost {
                            "Whisper Boost active · Keep macOS Mic Mode on Standard or Wide Spectrum for quiet speech.".to_string()
                        } else if is_whisper_off {
                            "Raw mic capture with zero quiet-speech lift. Switch to Auto or Boost for soft whispering.".to_string()
                        } else {
                            "Auto boosts quiet whispers without altering normal speech. Keep macOS Mic Mode on Standard when whispering.".to_string()
                        }
                    })
            };
            let tip_lbl = make_wrapping_label(
                mtm,
                NSRect::new(CGPoint::new(28.0, 8.0), CGSize::new(snd_well_w - 38.0, 62.0)),
                &tip_text,
                &font_regular(10.5),
                if show_voice_iso_warn {
                    palette.fg_text
                } else if is_whisper_boost {
                    palette.fg_label
                } else {
                    palette.fg_secondary
                },
                4,
            );
            tip_box.addSubview(&tip_lbl);

            let tx_mm = self.cmd_tx.clone();
            let mm_btn_label = if show_voice_iso_warn {
                "Switch Mic Mode"
            } else {
                "macOS Mic Mode…"
            };
            let mm_btn = if show_voice_iso_warn {
                make_pill_button(
                    mtm,
                    NSRect::new(CGPoint::new(28.0, 74.0), CGSize::new(136.0, 24.0)),
                    mm_btn_label,
                    palette,
                    &self.target,
                    move |_| {
                        let _ = tx_mm.send(UiCommand::OpenMicModePicker);
                    },
                )
            } else {
                make_quiet_button(
                    mtm,
                    NSRect::new(CGPoint::new(28.0, 75.0), CGSize::new(124.0, 22.0)),
                    mm_btn_label,
                    palette,
                    &self.target,
                    move |_| {
                        let _ = tx_mm.send(UiCommand::OpenMicModePicker);
                    },
                )
            };
            tip_box.addSubview(&mm_btn);
            audio_card.addSubview(&tip_box);
            doc.addSubview(&audio_card);

            // --- RIGHT COL 1: APPEARANCE (7 Glowing Swatches + Dark/Light Segmented Pill) ---
            let app_eye = make_label(
                mtm,
                NSRect::new(CGPoint::new(right_x, 66.0), CGSize::new(col_w, 13.0)),
                "HUD & APPEARANCE",
                &font_semibold(10.0),
                palette.fg_tertiary,
            );
            doc.addSubview(&app_eye);

            let app_card = make_card_view(
                mtm,
                NSRect::new(CGPoint::new(right_x, 82.0), CGSize::new(col_w, 134.0)),
                palette,
            );
            let sw_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(16.0, 12.0), CGSize::new(col_w - 32.0, 15.0)),
                "LED Accent Swatch",
                &font_medium(12.0),
                palette.fg_text,
            );
            app_card.addSubview(&sw_lbl);

            let mut sx = 16.0;
            for accent in AccentColor::all() {
                let (col, _) = crate::ui::theme::accent_colors(accent, snapshot.dark_mode);
                let is_sel = snapshot.accent == accent;
                let btn = NSButton::initWithFrame(
                    mtm.alloc(),
                    NSRect::new(CGPoint::new(sx, 34.0), CGSize::new(26.0, 26.0)),
                );
                btn.setBordered(false);
                btn.setTitle(&NSString::from_str(""));
                btn.setButtonType(NSButtonType::MomentaryPushIn);
                style_circle_layer(
                    &btn,
                    Some(col),
                    13.0,
                    if is_sel { 2.5 } else { 1.0 },
                    Some(if is_sel {
                        Rgba::hex(0xFFFFFF)
                    } else {
                        palette.border_field
                    }),
                );
                if is_sel && let Some(layer) = btn.layer() {
                    apply_led_glow(&layer, col, 4.5, 0.72);
                }
                let tx_acc = self.cmd_tx.clone();
                let st_acc = Rc::clone(&self.state);
                let weak_acc = Rc::downgrade(self_rc);
                let a_tag = self.target.register(move |_| {
                    // Instant 0ms local recolor + notify controller to persist.
                    st_acc.borrow_mut().snapshot.accent = accent;
                    let _ = tx_acc.send(UiCommand::SetAccent(accent));
                    if let Some(mtm_now) = MainThreadMarker::new()
                        && let Some(rc) = weak_acc.upgrade()
                    {
                        rc.borrow().rebuild(mtm_now, &rc);
                    }
                });
                self.target.wire_control(&btn, a_tag);
                app_card.addSubview(&btn);
                sx += 34.0;
            }

            add_hairline(
                mtm,
                &app_card,
                NSRect::new(CGPoint::new(16.0, 70.0), CGSize::new(col_w - 32.0, 1.0)),
                palette.border_rule,
            );

            let mode_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(16.0, 78.0), CGSize::new(col_w - 32.0, 15.0)),
                "Surface Theme",
                &font_medium(12.0),
                palette.fg_text,
            );
            app_card.addSubview(&mode_lbl);

            // Segmented Dark / Light pill control
            let mode_well = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(16.0, 98.0), CGSize::new(col_w - 32.0, 28.0)),
            );
            style_layer(
                &mode_well,
                Some(palette.bg_well),
                9.0,
                1.0,
                Some(palette.border_card),
            );
            let half_w = (col_w - 40.0) * 0.5;
            for (is_dark_opt, label, bx) in [
                (true, "Obsidian Dark", 3.0),
                (false, "Paper Light", 5.0 + half_w),
            ] {
                let active = snapshot.dark_mode == is_dark_opt;
                let mbtn = NSButton::initWithFrame(
                    mtm.alloc(),
                    NSRect::new(CGPoint::new(bx, 3.0), CGSize::new(half_w, 22.0)),
                );
                mbtn.setBordered(false);
                mbtn.setButtonType(NSButtonType::MomentaryPushIn);
                mbtn.setTitle(&NSString::from_str(label));
                mbtn.setAlignment(NSTextAlignment::Center);
                style_button_title(
                    &mbtn,
                    label,
                    &font_medium(11.5),
                    if active {
                        palette.fg_text
                    } else {
                        palette.fg_secondary
                    },
                );
                if active {
                    style_layer(
                        &mbtn,
                        Some(palette.bg_button),
                        7.0,
                        1.0,
                        Some(palette.border_card),
                    );
                }
                let tx_dark = self.cmd_tx.clone();
                let st_dark = Rc::clone(&self.state);
                let weak_dark = Rc::downgrade(self_rc);
                let mtag = self.target.register(move |_| {
                    st_dark.borrow_mut().snapshot.dark_mode = is_dark_opt;
                    let _ = tx_dark.send(UiCommand::ToggleDarkMode(is_dark_opt));
                    if let Some(mtm_now) = MainThreadMarker::new()
                        && let Some(rc) = weak_dark.upgrade()
                    {
                        rc.borrow().rebuild(mtm_now, &rc);
                    }
                });
                self.target.wire_control(&mbtn, mtag);
                mode_well.addSubview(&mbtn);
            }
            app_card.addSubview(&mode_well);
            doc.addSubview(&app_card);

            // --- RIGHT COL 2: PERMISSIONS DOCTOR ---
            let p_eye = make_label(
                mtm,
                NSRect::new(CGPoint::new(right_x, 226.0), CGSize::new(col_w, 13.0)),
                "PERMISSIONS DOCTOR",
                &font_semibold(10.0),
                palette.fg_tertiary,
            );
            doc.addSubview(&p_eye);

            let perm_card = make_card_view(
                mtm,
                NSRect::new(CGPoint::new(right_x, 242.0), CGSize::new(col_w, 172.0)),
                palette,
            );
            let perms = snapshot.permissions;
            let perm_rows = [
                (
                    PermissionPane::Microphone,
                    "Microphone",
                    "Captures voice on-device",
                    perms.microphone.is_authorized(),
                ),
                (
                    PermissionPane::Accessibility,
                    "Accessibility",
                    "Local context & smart paste",
                    perms.accessibility,
                ),
                (
                    PermissionPane::InputMonitoring,
                    "Input Monitoring",
                    "Global Fn / ⌥+Fn hotkey tap",
                    perms.input_monitoring,
                ),
            ];

            for (idx, (pane, name, desc, ok)) in perm_rows.into_iter().enumerate() {
                let py = (idx as f64) * 57.0;
                let lamp = make_status_lamp(
                    mtm,
                    16.0,
                    py + 23.0,
                    if ok {
                        palette.semantic_green
                    } else {
                        palette.accent
                    },
                    true,
                );
                perm_card.addSubview(&lamp);

                let text_w = if ok { col_w - 118.0 } else { col_w - 146.0 };
                let n_lbl = make_label(
                    mtm,
                    NSRect::new(CGPoint::new(34.0, py + 10.0), CGSize::new(text_w, 18.0)),
                    name,
                    &font_medium(13.0),
                    palette.fg_text,
                );
                perm_card.addSubview(&n_lbl);

                let d_lbl = make_label(
                    mtm,
                    NSRect::new(CGPoint::new(34.0, py + 29.0), CGSize::new(text_w, 15.0)),
                    desc,
                    &font_regular(11.0),
                    palette.fg_tertiary,
                );
                perm_card.addSubview(&d_lbl);

                if ok {
                    let (ok_pill, _) = make_badge_pill(
                        mtm,
                        col_w - 78.0,
                        py + 19.0,
                        "Allowed",
                        palette.semantic_green.with_alpha(0.16),
                        palette.semantic_green,
                        false,
                    );
                    perm_card.addSubview(&ok_pill);
                } else {
                    let tx_p = self.cmd_tx.clone();
                    let open_btn = make_pill_button(
                        mtm,
                        NSRect::new(
                            CGPoint::new(col_w - 108.0, py + 15.0),
                            CGSize::new(92.0, 26.0),
                        ),
                        "Grant Access",
                        palette,
                        &self.target,
                        move |_| {
                            let _ = tx_p.send(UiCommand::OpenPermissionSettings(pane));
                        },
                    );
                    perm_card.addSubview(&open_btn);
                }

                if idx < 2 {
                    add_hairline(
                        mtm,
                        &perm_card,
                        NSRect::new(
                            CGPoint::new(16.0, py + 56.0),
                            CGSize::new(col_w - 32.0, 1.0),
                        ),
                        palette.border_rule,
                    );
                }
            }
            doc.addSubview(&perm_card);

            // --- RIGHT COL 3: LOCAL OPENAI & MCP SERVER ---
            let s_eye = make_label(
                mtm,
                NSRect::new(CGPoint::new(right_x, 424.0), CGSize::new(col_w, 13.0)),
                "LOCAL API & MCP SERVER",
                &font_semibold(10.0),
                palette.fg_tertiary,
            );
            doc.addSubview(&s_eye);

            let srv_card = make_card_view(
                mtm,
                NSRect::new(CGPoint::new(right_x, 440.0), CGSize::new(col_w, 182.0)),
                palette,
            );
            let tx_srv = self.cmd_tx.clone();
            add_dot_switch_row(
                mtm,
                &srv_card,
                4.0,
                col_w,
                "OpenAI + MCP Server",
                Some(if snapshot.server_url.is_empty() {
                    "http://127.0.0.1:5123"
                } else {
                    &snapshot.server_url
                }),
                snapshot.server_enabled,
                palette,
                move |on| {
                    let _ = tx_srv.send(UiCommand::ToggleServer(on));
                },
            );

            add_hairline(
                mtm,
                &srv_card,
                NSRect::new(CGPoint::new(16.0, 58.0), CGSize::new(col_w - 32.0, 1.0)),
                palette.border_rule,
            );

            let mcp_box = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(16.0, 70.0), CGSize::new(col_w - 32.0, 56.0)),
            );
            style_layer(
                &mcp_box,
                Some(palette.bg_well),
                9.0,
                1.0,
                Some(palette.border_field),
            );
            let mcp_cmd_text = if snapshot.mcp_command.is_empty() {
                "claude mcp add --transport http visk http://127.0.0.1:5123/mcp".to_string()
            } else {
                snapshot.mcp_command.clone()
            };
            let mcp_lbl = make_wrapping_label(
                mtm,
                NSRect::new(CGPoint::new(10.0, 8.0), CGSize::new(col_w - 52.0, 40.0)),
                &mcp_cmd_text,
                &font_mono(10.0),
                palette.fg_label,
                3,
            );
            mcp_box.addSubview(&mcp_lbl);
            srv_card.addSubview(&mcp_box);

            let tx_mcp = self.cmd_tx.clone();
            let copy_mcp_btn = make_pill_button(
                mtm,
                NSRect::new(CGPoint::new(16.0, 140.0), CGSize::new(172.0, 28.0)),
                "Copy claude mcp add",
                palette,
                &self.target,
                move |_| {
                    let _ = tx_mcp.send(UiCommand::CopyText(mcp_cmd_text.clone()));
                },
            );
            srv_card.addSubview(&copy_mcp_btn);
            doc.addSubview(&srv_card);

            doc
        }
    }

    fn format_with_commas(n: u64) -> String {
        let s = n.to_string();
        let bytes = s.as_bytes();
        let mut out = String::with_capacity(s.len() + s.len() / 3);
        for (i, &b) in bytes.iter().enumerate() {
            if i > 0 && (bytes.len() - i).is_multiple_of(3) {
                out.push(',');
            }
            out.push(b as char);
        }
        out
    }

    fn save_text_with_panel(default_filename: &str, content: &str) {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let panel = NSSavePanel::savePanel(mtm);
        panel.setNameFieldStringValue(&NSString::from_str(default_filename));
        if panel.runModal() == NSModalResponseOK
            && let Some(url) = panel.URL()
            && let Some(path) = url.path()
            && let Err(err) = std::fs::write(path.to_string(), content)
        {
            tracing::error!(?err, "failed to export recording file");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn media_file_filter_accepts_audio_and_video_and_rejects_non_media() {
        assert!(is_supported_media_file(Path::new("/tmp/meeting.m4a")));
        assert!(is_supported_media_file(Path::new("/tmp/CLIP.MOV")));
        assert!(is_supported_media_file(Path::new("/tmp/podcast.mp3")));
        assert!(is_supported_media_file(Path::new("/tmp/interview.wav")));
        assert!(is_supported_media_file(Path::new("/tmp/screen.webm")));

        assert!(!is_supported_media_file(Path::new("/tmp/notes.txt")));
        assert!(!is_supported_media_file(Path::new("/tmp/archive.zip")));
        assert!(!is_supported_media_file(Path::new("/tmp/README")));
    }

    #[test]
    fn main_tab_index_mapping_covers_all_five_panes() {
        assert_eq!(MainTab::from_index(0), MainTab::Home);
        assert_eq!(MainTab::from_index(1), MainTab::Recordings);
        assert_eq!(MainTab::from_index(2), MainTab::Dictionary);
        assert_eq!(MainTab::from_index(3), MainTab::Models);
        assert_eq!(MainTab::from_index(4), MainTab::Settings);
        assert_eq!(MainTab::from_index(99), MainTab::Home);
    }
}
