//! Native macOS Menu Bar `NSStatusItem` & `NSMenu`.
//!
//! Renders Dotspeak's exact `18×18pt` 5-bar dot-wave template icon (with a live Accent LED
//! dot while dictating/processing) and a clean native menu with Dashboard, Fix Last Dictation,
//! Switch Model submenu, Smart Formatting & Local Screen Context toggles, Permissions Doctor,
//! and Quit.

#[cfg(target_os = "macos")]
pub(crate) mod native {
    use crossbeam_channel::Sender;
    use objc2::rc::Retained;
    use objc2::{MainThreadMarker, sel};
    use objc2_app_kit::{
        NSControlStateValueOff, NSControlStateValueOn, NSMenu, NSMenuItem, NSStatusBar,
        NSStatusItem, NSVariableStatusItemLength,
    };
    use objc2_foundation::NSString;

    use crate::permissions::PermissionPane;
    use crate::ui::theme::{
        Rgba, ThemePalette, cocoa::SafeActionTarget, render_status_bar_icon,
    };
    use crate::ui::{AccentColor, HudState, UiAppSnapshot, UiCommand};

    pub(crate) struct StatusItemController {
        status_item: Retained<NSStatusItem>,
        menu: Retained<NSMenu>,
        target: Retained<SafeActionTarget>,
        cmd_tx: Sender<UiCommand>,
        accent: AccentColor,
        active_led: bool,
    }

    impl StatusItemController {
        pub(crate) fn new(
            mtm: MainThreadMarker,
            initial: &UiAppSnapshot,
            cmd_tx: Sender<UiCommand>,
        ) -> Self {
            let bar = NSStatusBar::systemStatusBar();
            let status_item = bar.statusItemWithLength(NSVariableStatusItemLength);
            let menu = NSMenu::initWithTitle(mtm.alloc(), &NSString::from_str("Visk"));
            let target = SafeActionTarget::new(mtm);

            status_item.setMenu(Some(&menu));
            if let Some(btn) = status_item.button(mtm) {
                btn.setToolTip(Some(&NSString::from_str("Visk — Hold Fn to dictate")));
            }

            let mut controller = Self {
                status_item,
                menu,
                target,
                cmd_tx,
                accent: initial.accent,
                active_led: false,
            };
            controller.update_icon(mtm, false);
            controller.rebuild_menu(mtm, initial);
            controller
        }

        pub(crate) fn update_for_hud(&mut self, mtm: MainThreadMarker, hud: &HudState) {
            let is_active = matches!(
                hud,
                HudState::Starting | HudState::Listening { .. } | HudState::Processing { .. }
            );
            if is_active != self.active_led {
                self.update_icon(mtm, is_active);
            }
        }

        pub(crate) fn update_snapshot(&mut self, mtm: MainThreadMarker, snapshot: &UiAppSnapshot) {
            let accent_changed = self.accent != snapshot.accent;
            self.accent = snapshot.accent;
            if accent_changed {
                let led = self.active_led;
                self.update_icon(mtm, led);
            }
            self.rebuild_menu(mtm, snapshot);
        }

        fn update_icon(&mut self, mtm: MainThreadMarker, active_led: bool) {
            self.active_led = active_led;
            let Some(button) = self.status_item.button(mtm) else {
                return;
            };
            let palette = ThemePalette::new(self.accent, true);
            let (bmp, is_template) = if active_led {
                (
                    render_status_bar_icon(2.0, Rgba::hex(0xF2F3F5), Some(palette.accent)),
                    false,
                )
            } else {
                (
                    render_status_bar_icon(2.0, Rgba::hex(0x000000), None),
                    true,
                )
            };
            if let Some(img) = bmp.to_ns_image(is_template) {
                button.setImage(Some(&img));
            }
        }

        fn add_action_item(
            &self,
            mtm: MainThreadMarker,
            menu: &NSMenu,
            title: &str,
            key_equiv: &str,
            checked: Option<bool>,
            on_click: impl Fn() + 'static,
        ) -> Retained<NSMenuItem> {
            let item = unsafe {
                NSMenuItem::initWithTitle_action_keyEquivalent(
                    mtm.alloc(),
                    &NSString::from_str(title),
                    Some(sel!(onAction:)),
                    &NSString::from_str(key_equiv),
                )
            };
            if let Some(is_on) = checked {
                item.setState(if is_on {
                    NSControlStateValueOn
                } else {
                    NSControlStateValueOff
                });
            }
            let tag = self.target.register(move |_| on_click());
            self.target.wire_control(&item, tag);
            menu.addItem(&item);
            item
        }

        fn rebuild_menu(&self, mtm: MainThreadMarker, snapshot: &UiAppSnapshot) {
            self.menu.removeAllItems();
            self.target.clear();

            // 1. Engine Status Header (read-only)
            let warm_label = if snapshot.asr_warm { "Warm" } else { "Cold" };
            let status_title = format!(
                "Visk · {} · {}",
                if snapshot.active_model_name.is_empty() {
                    "No Model"
                } else {
                    &snapshot.active_model_name
                },
                warm_label
            );
            let header = unsafe {
                NSMenuItem::initWithTitle_action_keyEquivalent(
                    mtm.alloc(),
                    &NSString::from_str(&status_title),
                    None,
                    &NSString::from_str(""),
                )
            };
            header.setEnabled(false);
            self.menu.addItem(&header);
            self.menu.addItem(&NSMenuItem::separatorItem(mtm));

            // 2. Open Dashboard (⌘,)
            let tx = self.cmd_tx.clone();
            self.add_action_item(mtm, &self.menu, "Open Dashboard…", ",", None, move || {
                let _ = tx.send(UiCommand::OpenMainWindow);
            });

            // 3. Fix Last Dictation
            let tx = self.cmd_tx.clone();
            let last_item = snapshot.history.first().cloned();
            let fix_item = self.add_action_item(
                mtm,
                &self.menu,
                "Fix Last Dictation…",
                "",
                None,
                move || {
                    if let Some(ref item) = last_item {
                        let _ = tx.send(UiCommand::ShowFixLast {
                            raw: item.raw_text.clone(),
                            formatted: item.formatted_text.clone(),
                            candidates: Vec::new(),
                        });
                    } else {
                        let _ = tx.send(UiCommand::ShowFixLast {
                            raw: String::new(),
                            formatted: String::new(),
                            candidates: Vec::new(),
                        });
                    }
                },
            );
            fix_item.setEnabled(!snapshot.history.is_empty());

            self.menu.addItem(&NSMenuItem::separatorItem(mtm));

            // 4. Switch Model Submenu
            let models_parent = unsafe {
                NSMenuItem::initWithTitle_action_keyEquivalent(
                    mtm.alloc(),
                    &NSString::from_str("Switch Model"),
                    None,
                    &NSString::from_str(""),
                )
            };
            let models_sub =
                NSMenu::initWithTitle(mtm.alloc(), &NSString::from_str("Switch Model"));
            for model in &snapshot.models {
                let badge = if model.warm {
                    " · Warm"
                } else if model.is_remote {
                    " · Remote"
                } else if model.installed {
                    " · Ready"
                } else {
                    " · Not Installed"
                };
                let label = format!("{}{}", model.name, badge);
                let id = model.id.clone();
                let tx = self.cmd_tx.clone();
                let item = self.add_action_item(
                    mtm,
                    &models_sub,
                    &label,
                    "",
                    Some(model.active),
                    move || {
                        let _ = tx.send(UiCommand::SelectModel(id.clone()));
                    },
                );
                item.setEnabled(model.installed || model.is_remote);
            }
            models_parent.setSubmenu(Some(&models_sub));
            self.menu.addItem(&models_parent);

            // 5. Smart Formatting & Local Screen Context Toggles
            let next_fmt = !snapshot.formatting_enabled;
            let tx = self.cmd_tx.clone();
            self.add_action_item(
                mtm,
                &self.menu,
                "Smart Formatting",
                "",
                Some(snapshot.formatting_enabled),
                move || {
                    let _ = tx.send(UiCommand::ToggleFormatting(next_fmt));
                },
            );

            let next_ctx = !snapshot.local_context_enabled;
            let tx = self.cmd_tx.clone();
            self.add_action_item(
                mtm,
                &self.menu,
                "Local Screen Context",
                "",
                Some(snapshot.local_context_enabled),
                move || {
                    let _ = tx.send(UiCommand::ToggleLocalContext(next_ctx));
                },
            );

            self.menu.addItem(&NSMenuItem::separatorItem(mtm));

            // 6. Permissions Status & Deep Links
            let perms = snapshot.permissions;
            let perms_title = if perms.all_granted() {
                "Permissions: All Ready"
            } else {
                "Permissions: Action Needed…"
            };
            let perms_parent = unsafe {
                NSMenuItem::initWithTitle_action_keyEquivalent(
                    mtm.alloc(),
                    &NSString::from_str(perms_title),
                    None,
                    &NSString::from_str(""),
                )
            };
            let perms_sub =
                NSMenu::initWithTitle(mtm.alloc(), &NSString::from_str("Permissions"));

            for (pane, granted) in [
                (PermissionPane::Microphone, perms.microphone.is_authorized()),
                (PermissionPane::Accessibility, perms.accessibility),
                (PermissionPane::InputMonitoring, perms.input_monitoring),
            ] {
                let text = format!(
                    "{} — {}",
                    pane.display_name(),
                    if granted { "Allowed" } else { "Open Settings…" }
                );
                let tx = self.cmd_tx.clone();
                self.add_action_item(mtm, &perms_sub, &text, "", Some(granted), move || {
                    let _ = tx.send(UiCommand::OpenPermissionSettings(pane));
                });
            }
            perms_parent.setSubmenu(Some(&perms_sub));
            self.menu.addItem(&perms_parent);

            self.menu.addItem(&NSMenuItem::separatorItem(mtm));

            // 7. Quit (⌘Q)
            let tx = self.cmd_tx.clone();
            self.add_action_item(mtm, &self.menu, "Quit Visk", "q", None, move || {
                let _ = tx.send(UiCommand::Quit);
            });
        }
    }
}
