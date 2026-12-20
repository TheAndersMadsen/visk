//! Floating `480pt` Spotlight-Style Fix & Command `NSPanel` for Visk.
//!
//! Features:
//! - Translucent `NSVisualEffectView` (`HUDWindow`) + matte obsidian overlay + continuous `16pt` squircle corners + `1pt` luminous rim
//! - Glowing Accent `DotFont` **`COMMAND`** / **`FIX`** badge header
//! - Mode A (**Command Mode**): Selected-text quote card with Accent bar, matte instruction field,
//!   5 rounded quick-action chips (`Shorter`, `Formal`, `Bullets`, `English`, `Danish`), and Accent `Apply ⌘↩` pill
//! - Mode B (**Fix Last Dictation**): Multi-line obsidian editor + `ADD TO THE DICTIONARY` custom
//!   `DotSwitch` candidate toggles + Accent `Done ⌘↩` pill

/// Exact panel width (`480pt`) and horizontal inset (`20pt`).
pub const FIX_PANEL_WIDTH: f64 = 480.0;
pub const FIX_PANEL_INSET: f64 = 20.0;

/// Quick 1-click Command Mode rewrite chips (`(label, prompt_instruction)`).
pub const COMMAND_QUICK_CHIPS: &[(&str, &str)] = &[
    (
        "Shorter",
        "Make this more concise and direct while keeping the exact meaning.",
    ),
    ("Formal", "Rewrite this in a clear, professional, formal tone."),
    ("Bullets", "Convert this into a crisp bullet-point list."),
    ("English", "Translate and polish this into natural English."),
    ("Danish", "Translate and polish this into natural Danish."),
];

/// Computes the panel height dynamically so up to 5 dictionary candidate rows grow cleanly downward.
pub fn compute_fix_panel_height(candidate_count: usize) -> f64 {
    let base = 266.0;
    let clamped = candidate_count.min(5);
    if clamped == 0 {
        base
    } else {
        base + 48.0 + (clamped as f64) * 34.0
    }
}

#[cfg(target_os = "macos")]
pub(crate) mod native {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    use crossbeam_channel::Sender;
    use objc2::rc::Retained;
    use objc2::MainThreadMarker;
    use objc2_app_kit::{
        NSAppearanceCustomization, NSApplication, NSBackingStoreType, NSColor,
        NSFloatingWindowLevel, NSPanel, NSScreen, NSScrollView, NSTextField, NSTextView, NSView,
        NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState,
        NSVisualEffectView, NSWindowStyleMask, NSWindowTitleVisibility,
    };
    use objc2_core_foundation::{CGPoint, CGSize};
    use objc2_foundation::{NSRect, NSString};

    use crate::observer::diff_single_correction;
    use crate::ui::theme::{
        ThemePalette,
        cocoa::{
            DotSwitch, FlippedView, SafeActionTarget, add_hairline, appearance_for, font_mono,
            font_regular, font_semibold, make_glowing_dot_image_view, make_label,
            make_padded_input_field, make_pill_button, make_quiet_button, make_wrapping_label,
            style_layer,
        },
        render_dot_text,
    };
    use crate::ui::{AccentColor, UiCommand};

    pub(crate) struct FixWindowController {
        panel: Retained<NSPanel>,
        target: Retained<SafeActionTarget>,
        cmd_tx: Sender<UiCommand>,
        palette: ThemePalette,
    }

    impl FixWindowController {
        pub(crate) fn new(
            mtm: MainThreadMarker,
            accent: AccentColor,
            dark_mode: bool,
            cmd_tx: Sender<UiCommand>,
        ) -> Self {
            let palette = ThemePalette::new(accent, dark_mode);
            let style = NSWindowStyleMask::Titled
                | NSWindowStyleMask::Closable
                | NSWindowStyleMask::FullSizeContentView;
            let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
                mtm.alloc(),
                NSRect::new(
                    CGPoint::new(0.0, 0.0),
                    CGSize::new(FIX_PANEL_WIDTH, compute_fix_panel_height(0)),
                ),
                style,
                NSBackingStoreType::Buffered,
                false,
            );
            panel.setTitle(&NSString::from_str("Visk"));
            panel.setLevel(NSFloatingWindowLevel);
            panel.setFloatingPanel(true);
            panel.setHidesOnDeactivate(false);
            panel.setTitleVisibility(NSWindowTitleVisibility::Hidden);
            panel.setTitlebarAppearsTransparent(true);
            panel.setMovableByWindowBackground(true);
            panel.setOpaque(false);
            panel.setBackgroundColor(Some(&NSColor::clearColor()));
            if let Some(app) = appearance_for(dark_mode) {
                panel.setAppearance(Some(&app));
            }

            let target = SafeActionTarget::new(mtm);
            Self {
                panel,
                target,
                cmd_tx,
                palette,
            }
        }

        pub(crate) fn content_view(&self) -> Option<Retained<NSView>> {
            self.panel.contentView()
        }

        pub(crate) fn set_theme(&mut self, accent: AccentColor, dark_mode: bool) {
            self.palette = ThemePalette::new(accent, dark_mode);
            if let Some(app) = appearance_for(dark_mode) {
                self.panel.setAppearance(Some(&app));
            }
        }

        fn position_centered(&self, mtm: MainThreadMarker, height: f64) {
            let screen = NSScreen::mainScreen(mtm)
                .map(|s| s.visibleFrame())
                .unwrap_or_else(|| {
                    NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(1512.0, 982.0))
                });
            let x = (screen.origin.x + (screen.size.width - FIX_PANEL_WIDTH) * 0.5).round();
            let y = (screen.origin.y + screen.size.height * 0.62 - height * 0.5)
                .clamp(
                    screen.origin.y + 40.0,
                    screen.origin.y + screen.size.height - height - 24.0,
                )
                .round();
            self.panel.setFrame_display(
                NSRect::new(CGPoint::new(x, y), CGSize::new(FIX_PANEL_WIDTH, height)),
                true,
            );
        }

        fn build_spotlight_shell(&self, mtm: MainThreadMarker, height: f64) -> Retained<FlippedView> {
            let root = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(FIX_PANEL_WIDTH, height)),
            );

            // Translucent HUD blur backdrop clipped cleanly to continuous 16pt squircle.
            let blur = NSVisualEffectView::initWithFrame(
                mtm.alloc(),
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(FIX_PANEL_WIDTH, height)),
            );
            blur.setMaterial(NSVisualEffectMaterial::HUDWindow);
            blur.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
            blur.setState(NSVisualEffectState::Active);
            style_layer(&blur, None, 16.0, 0.0, None);
            root.addSubview(&blur);

            // Matte obsidian overlay + 1pt luminous rim.
            let overlay = FlippedView::new(
                mtm,
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(FIX_PANEL_WIDTH, height)),
            );
            let tint = self.palette.bg_card.with_alpha(0.94);
            style_layer(
                &overlay,
                Some(tint),
                16.0,
                1.0,
                Some(self.palette.border_hud_panel),
            );
            root.addSubview(&overlay);
            root
        }

        fn present_panel(&self, mtm: MainThreadMarker) {
            let app = NSApplication::sharedApplication(mtm);
            #[allow(deprecated)]
            app.activateIgnoringOtherApps(true);
            self.panel.makeKeyAndOrderFront(None);
        }

        /// Opens Mode A — Spotlight-style Floating Command Rewrite panel for selected text.
        pub(crate) fn show_command(&self, mtm: MainThreadMarker, selected_text: String) {
            self.target.clear();
            let height = 296.0;
            self.position_centered(mtm, height);

            let content = self.build_spotlight_shell(mtm, height);
            let inner_w = FIX_PANEL_WIDTH - FIX_PANEL_INSET * 2.0;

            // Glowing Accent DotFont COMMAND header + title
            let dot_hdr = render_dot_text(
                "COMMAND",
                0,
                2.0,
                2.0,
                self.palette.accent,
                Some(self.palette.dot_unlit_text),
            );
            let dot_iv = make_glowing_dot_image_view(
                mtm,
                FIX_PANEL_INSET,
                34.0,
                &dot_hdr,
                self.palette.accent,
            );
            content.addSubview(&dot_iv);

            let words = selected_text.split_whitespace().count();
            let sub_str = format!("Selected text · {words} words · Danglish Qwen3-4B");
            let sub = make_label(
                mtm,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_INSET, 56.0),
                    CGSize::new(inner_w, 16.0),
                ),
                &sub_str,
                &font_regular(11.5),
                self.palette.fg_secondary,
            );
            content.addSubview(&sub);

            // Selected text quote card (#23252A, 10pt continuous corners, 3pt Accent left quote bar)
            let quote_card = FlippedView::new(
                mtm,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_INSET, 82.0),
                    CGSize::new(inner_w, 52.0),
                ),
            );
            style_layer(
                &quote_card,
                Some(self.palette.bg_tile),
                10.0,
                1.0,
                Some(self.palette.border_card),
            );
            let bar = NSView::initWithFrame(
                mtm.alloc(),
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(3.0, 52.0)),
            );
            style_layer(&bar, Some(self.palette.accent), 1.5, 0.0, None);
            quote_card.addSubview(&bar);

            let snippet = if selected_text.trim().is_empty() {
                "No text selected — describe what Visk should write or rewrite.".to_string()
            } else {
                format!("“{}”", selected_text.trim())
            };
            let preview_lbl = make_wrapping_label(
                mtm,
                NSRect::new(CGPoint::new(14.0, 8.0), CGSize::new(inner_w - 24.0, 36.0)),
                &snippet,
                &font_regular(12.5),
                self.palette.fg_label,
                2,
            );
            quote_card.addSubview(&preview_lbl);
            content.addSubview(&quote_card);

            // Instruction FieldBox (#101113 + luminous Accent focus rim + clean 12pt inner padding)
            let (instruction_box, instruction_field): (Retained<FlippedView>, Retained<NSTextField>) =
                make_padded_input_field(
                    mtm,
                    NSRect::new(
                        CGPoint::new(FIX_PANEL_INSET, 146.0),
                        CGSize::new(inner_w, 36.0),
                    ),
                    "Ask Visk how to rewrite… (e.g. shorter, formal, bullet list)",
                    "",
                    &self.palette,
                    true,
                );
            content.addSubview(&instruction_box);

            // Quick 1-click capsule action chips
            let chip_y = 192.0;
            let chip_h = 26.0;
            let mut chip_x = FIX_PANEL_INSET;
            for &(chip_label, chip_prompt) in COMMAND_QUICK_CHIPS {
                let chip_w = ((chip_label.len() as f64) * 7.2 + 24.0).max(64.0);
                let sel_clone = selected_text.clone();
                let prompt_str = chip_prompt.to_string();
                let tx = self.cmd_tx.clone();
                let panel_ref = self.panel.clone();
                let chip_btn = make_quiet_button(
                    mtm,
                    NSRect::new(CGPoint::new(chip_x, chip_y), CGSize::new(chip_w, chip_h)),
                    chip_label,
                    &self.palette,
                    &self.target,
                    move |_| {
                        let _ = tx.send(UiCommand::SubmitCommandInstruction {
                            selected_text: sel_clone.clone(),
                            instruction: prompt_str.clone(),
                        });
                        panel_ref.orderOut(None);
                    },
                );
                content.addSubview(&chip_btn);
                chip_x += chip_w + 8.0;
            }

            add_hairline(
                mtm,
                &content,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_INSET, height - 56.0),
                    CGSize::new(inner_w, 1.0),
                ),
                self.palette.border_rule,
            );

            // Footer: Esc hint + Cancel + Apply ⌘↩
            let footer_y = height - 44.0;
            let hint_lbl = make_label(
                mtm,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_INSET, footer_y + 6.0),
                    CGSize::new(220.0, 16.0),
                ),
                "Esc cancels · ⌘↩ applies",
                &font_mono(10.5),
                self.palette.fg_tertiary,
            );
            content.addSubview(&hint_lbl);

            let panel_cancel = self.panel.clone();
            let cancel_btn = make_quiet_button(
                mtm,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_WIDTH - FIX_PANEL_INSET - 182.0, footer_y),
                    CGSize::new(76.0, 28.0),
                ),
                "Cancel",
                &self.palette,
                &self.target,
                move |_| {
                    panel_cancel.orderOut(None);
                },
            );
            content.addSubview(&cancel_btn);

            let field_for_apply = instruction_field.clone();
            let sel_for_apply = selected_text;
            let tx_apply = self.cmd_tx.clone();
            let panel_apply = self.panel.clone();
            let apply_btn = make_pill_button(
                mtm,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_WIDTH - FIX_PANEL_INSET - 98.0, footer_y),
                    CGSize::new(98.0, 28.0),
                ),
                "Apply ⌘↩",
                &self.palette,
                &self.target,
                move |_| {
                    let instr = field_for_apply.stringValue().to_string();
                    if !instr.trim().is_empty() {
                        let _ = tx_apply.send(UiCommand::SubmitCommandInstruction {
                            selected_text: sel_for_apply.clone(),
                            instruction: instr,
                        });
                        panel_apply.orderOut(None);
                    }
                },
            );
            apply_btn.setKeyEquivalent(&NSString::from_str("\r"));
            content.addSubview(&apply_btn);

            self.panel.setContentView(Some(&content));
            self.present_panel(mtm);
            self.panel.makeFirstResponder(Some(&instruction_field));
        }

        /// Opens Mode B — Floating Fix Last Dictation panel with custom `DotSwitch` auto-learn toggles.
        pub(crate) fn show_fix(
            &self,
            mtm: MainThreadMarker,
            raw: String,
            formatted: String,
            candidates: Vec<(String, String)>,
        ) {
            self.target.clear();
            let display_candidates: Vec<(String, String)> =
                candidates.into_iter().take(5).collect();
            let height = compute_fix_panel_height(display_candidates.len());
            self.position_centered(mtm, height);

            let content = self.build_spotlight_shell(mtm, height);
            let inner_w = FIX_PANEL_WIDTH - FIX_PANEL_INSET * 2.0;

            // Glowing Accent DotFont FIX header
            let dot_hdr = render_dot_text(
                "FIX",
                0,
                2.0,
                2.0,
                self.palette.accent,
                Some(self.palette.dot_unlit_text),
            );
            let dot_iv = make_glowing_dot_image_view(
                mtm,
                FIX_PANEL_INSET,
                34.0,
                &dot_hdr,
                self.palette.accent,
            );
            content.addSubview(&dot_iv);

            let title = make_label(
                mtm,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_INSET + dot_hdr.width_pt + 12.0, 31.0),
                    CGSize::new(inner_w - 60.0, 20.0),
                ),
                "Fix the Dictation",
                &font_semibold(14.5),
                self.palette.fg_text,
            );
            content.addSubview(&title);

            let sub = make_label(
                mtm,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_INSET, 56.0),
                    CGSize::new(inner_w, 16.0),
                ),
                "Change what is wrong, and Visk remembers it next time.",
                &font_regular(11.5),
                self.palette.fg_secondary,
            );
            content.addSubview(&sub);

            // Multi-line matte obsidian editor FieldBox (118pt tall)
            let scroll = NSScrollView::initWithFrame(
                mtm.alloc(),
                NSRect::new(
                    CGPoint::new(FIX_PANEL_INSET, 82.0),
                    CGSize::new(inner_w, 118.0),
                ),
            );
            scroll.setHasVerticalScroller(true);
            scroll.setDrawsBackground(true);
            let well_ns = self.palette.bg_well.to_ns_color();
            scroll.setBackgroundColor(&well_ns);
            style_layer(
                &scroll,
                Some(self.palette.bg_well),
                10.0,
                1.0,
                Some(self.palette.accent.with_alpha(0.75)),
            );

            let text_view = NSTextView::initWithFrame(
                mtm.alloc(),
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(inner_w - 8.0, 114.0)),
            );
            text_view.setRichText(false);
            text_view.setDrawsBackground(true);
            text_view.setBackgroundColor(&well_ns);
            let fg_ns = self.palette.fg_text.to_ns_color();
            text_view.setTextColor(Some(&fg_ns));
            text_view.setFont(Some(&font_regular(13.5)));
            let initial_text = if formatted.is_empty() {
                &raw
            } else {
                &formatted
            };
            text_view.setString(&NSString::from_str(initial_text));
            scroll.setDocumentView(Some(&text_view));
            content.addSubview(&scroll);

            // Optional "ADD TO THE DICTIONARY" custom DotSwitch candidate rows
            let switches: Rc<RefCell<Vec<Retained<DotSwitch>>>> = Rc::new(RefCell::new(Vec::new()));

            if !display_candidates.is_empty() {
                let mut y = 214.0;
                let eyebrow = make_label(
                    mtm,
                    NSRect::new(
                        CGPoint::new(FIX_PANEL_INSET, y),
                        CGSize::new(inner_w, 14.0),
                    ),
                    "ADD TO THE DICTIONARY",
                    &font_semibold(10.0),
                    self.palette.fg_tertiary,
                );
                content.addSubview(&eyebrow);
                y += 18.0;

                for (from, to) in &display_candidates {
                    let row_tile = FlippedView::new(
                        mtm,
                        NSRect::new(
                            CGPoint::new(FIX_PANEL_INSET, y),
                            CGSize::new(inner_w, 30.0),
                        ),
                    );
                    style_layer(
                        &row_tile,
                        Some(self.palette.bg_tile),
                        8.0,
                        1.0,
                        Some(self.palette.border_rule),
                    );
                    let row_lbl = make_label(
                        mtm,
                        NSRect::new(CGPoint::new(10.0, 6.0), CGSize::new(inner_w - 64.0, 18.0)),
                        &format!("{from}  →  {to}"),
                        &font_mono(12.0),
                        self.palette.fg_text,
                    );
                    row_tile.addSubview(&row_lbl);

                    let sw = DotSwitch::new(
                        mtm,
                        inner_w - 44.0,
                        5.0,
                        true,
                        self.palette,
                        |_| {},
                    );
                    row_tile.addSubview(&sw);
                    switches.borrow_mut().push(sw);
                    content.addSubview(&row_tile);
                    y += 34.0;
                }

                let hint = make_label(
                    mtm,
                    NSRect::new(
                        CGPoint::new(FIX_PANEL_INSET, y + 2.0),
                        CGSize::new(inner_w, 16.0),
                    ),
                    "So they are written your way from now on",
                    &font_regular(11.5),
                    self.palette.fg_tertiary,
                );
                content.addSubview(&hint);
            }

            add_hairline(
                mtm,
                &content,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_INSET, height - 56.0),
                    CGSize::new(inner_w, 1.0),
                ),
                self.palette.border_rule,
            );

            // Footer: Cancel + Done ⌘↩
            let footer_y = height - 44.0;
            let panel_cancel = self.panel.clone();
            let cancel_btn = make_quiet_button(
                mtm,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_WIDTH - FIX_PANEL_INSET - 182.0, footer_y),
                    CGSize::new(76.0, 28.0),
                ),
                "Cancel",
                &self.palette,
                &self.target,
                move |_| {
                    panel_cancel.orderOut(None);
                },
            );
            content.addSubview(&cancel_btn);

            let tv_done = text_view.clone();
            let orig_for_diff = initial_text.to_string();
            let cand_for_done = display_candidates;
            let sw_for_done = Rc::clone(&switches);
            let tx_done = self.cmd_tx.clone();
            let panel_done = self.panel.clone();

            let done_btn = make_pill_button(
                mtm,
                NSRect::new(
                    CGPoint::new(FIX_PANEL_WIDTH - FIX_PANEL_INSET - 98.0, footer_y),
                    CGSize::new(98.0, 28.0),
                ),
                "Done ⌘↩",
                &self.palette,
                &self.target,
                move |_| {
                    let new_text = tv_done.string().to_string();
                    let mut accepted_terms = Vec::new();
                    let sws = sw_for_done.borrow();
                    for (pair, sw) in cand_for_done.iter().zip(sws.iter()) {
                        if sw.is_on() {
                            accepted_terms.push(pair.clone());
                        }
                    }
                    if accepted_terms.is_empty()
                        && let Some(pair) = diff_single_correction(&orig_for_diff, &new_text)
                    {
                        accepted_terms.push(pair);
                    }
                    let _ = tx_done.send(UiCommand::SubmitFixEdit {
                        new_text,
                        accepted_terms,
                    });
                    panel_done.orderOut(None);
                },
            );
            content.addSubview(&done_btn);

            self.panel.setContentView(Some(&content));
            self.present_panel(mtm);
            self.panel.makeFirstResponder(Some(&text_view));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fix_panel_height_grows_cleanly_up_to_five_candidates() {
        assert_eq!(compute_fix_panel_height(0), 266.0);
        assert_eq!(compute_fix_panel_height(1), 348.0);
        assert_eq!(compute_fix_panel_height(3), 416.0);
        assert_eq!(compute_fix_panel_height(5), 484.0);
        assert_eq!(compute_fix_panel_height(12), 484.0);
        assert_eq!(COMMAND_QUICK_CHIPS.len(), 5);
    }
}
