//! 120fps ProMotion GPU-Composited Floating Dot-Pill & Streaming Panel HUD (`NSPanel` + `CALayer`).
//!
//! Zero-focus-stealing (`Borderless | NonactivatingPanel`, `NSStatusWindowLevel`,
//! `CanJoinAllSpaces | FullScreenAuxiliary | IgnoresCycle`) floating HUD featuring:
//! - Crisp Dotspeak matte obsidian surface (`#1B1B1D @ 97%` pill / `#101113 @ 97%` panel — zero frosted blur occlusion)
//! - Continuous squircle corners (`kCACornerCurveContinuous`) + `1pt` luminous rim + elevation shadow
//! - Pre-allocated `21×7` GPU `CALayer` waveform dots with physical LED bloom on peaks
//! - Smooth `CASpringAnimation` morph between `70×34pt` Compact Pill and `396×54pt` Streaming Panel
//! - Cached `DotFont` status (`LISTENING`, `HANDS-FREE`, `COMMAND`, `WRITING`, `TYPED`) + `140 MS` LED flash + auto-dismiss

use crate::ui::HudState;

/// Fixed `HudStage` window geometry (`348×54` card + `32pt` shadow runway on every side).
pub const HUD_STAGE_MARGIN: f64 = 32.0;
pub const HUD_COMPACT_W: f64 = 70.0;
pub const HUD_COMPACT_H: f64 = 34.0;
pub const HUD_COMPACT_RADIUS: f64 = 17.0;

pub const HUD_EXPANDED_W: f64 = 396.0;
pub const HUD_EXPANDED_H: f64 = 54.0;
pub const HUD_EXPANDED_RADIUS: f64 = 16.0;

pub const HUD_STAGE_W: f64 = HUD_EXPANDED_W + HUD_STAGE_MARGIN * 2.0; // 460pt
pub const HUD_STAGE_H: f64 = HUD_EXPANDED_H + HUD_STAGE_MARGIN * 2.0; // 118pt
pub const HUD_BOTTOM_INSET: f64 = 24.0;

/// Dot matrix dimensions (`11×7` compact pill, `21×7` expanded streaming panel, `3pt` pitch).
pub const COMPACT_DOT_COLS: usize = 11;
pub const EXPANDED_DOT_COLS: usize = 21;
pub const DOT_ROWS: usize = 7;
pub const METER_PITCH: f64 = 3.0;

/// Visual morph mode of the floating HUD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudVisualMode {
    Hidden,
    CompactPill,
    ExpandedPanel,
}

/// Pure, unit-testable layout geometry for the floating HUD stage & inner card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudMorphGeometry {
    pub mode: HudVisualMode,
    pub stage_x: f64,
    pub stage_y: f64,
    pub stage_w: f64,
    pub stage_h: f64,
    /// Card frame relative to `HudStage` (CoreAnimation bottom-left origin).
    pub card_x: f64,
    pub card_y: f64,
    pub card_w: f64,
    pub card_h: f64,
    pub corner_radius: f64,
}

/// Stateless default visual mode for a HUD state (compact pill first, expanding only when rich text/mode requires it).
pub fn hud_visual_mode(state: &HudState) -> HudVisualMode {
    resolve_hud_visual_mode(state, HudVisualMode::Hidden)
}

/// Decides whether the HUD renders hidden, compact pill (`70×34`), or expanded panel (`396×54`),
/// keeping normal push-to-talk in the compact pill and preserving pill vs panel across `Processing` and `Done`.
pub fn resolve_hud_visual_mode(state: &HudState, prev: HudVisualMode) -> HudVisualMode {
    match state {
        HudState::Hidden => HudVisualMode::Hidden,
        HudState::Starting => HudVisualMode::CompactPill,
        HudState::Listening {
            hands_free,
            command_mode,
            private_shielded,
            preview_text,
            ..
        } => {
            if *hands_free
                || *command_mode
                || *private_shielded
                || !preview_text.trim().is_empty()
            {
                HudVisualMode::ExpandedPanel
            } else {
                HudVisualMode::CompactPill
            }
        }
        HudState::Processing { .. } => match prev {
            HudVisualMode::ExpandedPanel => HudVisualMode::ExpandedPanel,
            HudVisualMode::CompactPill | HudVisualMode::Hidden => HudVisualMode::CompactPill,
        },
        HudState::Done { .. } => match prev {
            HudVisualMode::CompactPill => HudVisualMode::CompactPill,
            HudVisualMode::ExpandedPanel | HudVisualMode::Hidden => HudVisualMode::ExpandedPanel,
        },
        HudState::Error(_) => HudVisualMode::ExpandedPanel,
    }
}

/// Computes exact bottom-center stage & inner card geometry for any screen visible rect.
pub fn compute_hud_geometry(
    mode: HudVisualMode,
    screen_min_x: f64,
    screen_min_y: f64,
    screen_width: f64,
) -> HudMorphGeometry {
    let stage_x = (screen_min_x + (screen_width - HUD_STAGE_W) * 0.5).round();
    let stage_y = (screen_min_y + HUD_BOTTOM_INSET - HUD_STAGE_MARGIN).round();

    let (card_w, card_h, corner_radius) = match mode {
        HudVisualMode::CompactPill | HudVisualMode::Hidden => {
            (HUD_COMPACT_W, HUD_COMPACT_H, HUD_COMPACT_RADIUS)
        }
        HudVisualMode::ExpandedPanel => (HUD_EXPANDED_W, HUD_EXPANDED_H, HUD_EXPANDED_RADIUS),
    };

    let card_x = ((HUD_STAGE_W - card_w) * 0.5).round();
    let card_y = HUD_STAGE_MARGIN;

    HudMorphGeometry {
        mode,
        stage_x,
        stage_y,
        stage_w: HUD_STAGE_W,
        stage_h: HUD_STAGE_H,
        card_x,
        card_y,
        card_w,
        card_h,
        corner_radius,
    }
}

/// Quantizes a normalized audio amplitude `0.0..=1.0` to symmetric odd dot heights `{1, 3, 5, 7}`.
pub fn quantize_bar_height(level: f32) -> usize {
    let clamped = level.clamp(0.0, 1.0);
    let step = (clamped * 3.0).round() as usize;
    (1 + 2 * step).min(DOT_ROWS)
}

/// Maps 16 audio frequency/history bands into the `11`-column symmetric compact pill waveform.
pub fn compute_compact_columns(bands: &[f32; 16]) -> [usize; COMPACT_DOT_COLS] {
    let mut out = [1usize; COMPACT_DOT_COLS];
    let center = (COMPACT_DOT_COLS / 2) as isize;
    for (col, slot) in out.iter_mut().enumerate() {
        let dist = (col as isize - center).unsigned_abs();
        let attenuation = (1.0 - dist as f32 / 7.0).max(0.15);
        let band_idx = (dist * 2).min(bands.len() - 1);
        let level = bands[band_idx].clamp(0.0, 1.0) * attenuation;
        *slot = quantize_bar_height(level);
    }
    out
}

/// Maps 16 audio bands into the `21`-column expanded streaming panel visualizer.
pub fn compute_expanded_columns(bands: &[f32; 16]) -> [usize; EXPANDED_DOT_COLS] {
    let mut out = [1usize; EXPANDED_DOT_COLS];
    for (col, slot) in out.iter_mut().enumerate() {
        let pos = col as f32 * (bands.len() - 1) as f32 / (EXPANDED_DOT_COLS - 1) as f32;
        let lo = pos.floor() as usize;
        let hi = pos.ceil().min((bands.len() - 1) as f32) as usize;
        let frac = pos - lo as f32;
        let interp = bands[lo] * (1.0 - frac) + bands[hi] * frac;
        *slot = quantize_bar_height(interp);
    }
    out
}

/// Computes the autonomous Gaussian processing sweep (`exp(-((col - head)/2.4)^2)`, period `0.95s`).
pub fn compute_processing_wave(phase_0_to_1: f64, cols: usize) -> Vec<usize> {
    let head = phase_0_to_1.rem_euclid(1.0) * (cols as f64 + 4.0) - 2.0;
    (0..cols)
        .map(|col| {
            let d = (col as f64 - head) / 2.4;
            let val = (-d * d).exp() as f32;
            quantize_bar_height(val)
        })
        .collect()
}

/// Formats elapsed milliseconds as compact `M:SS` for the right-aligned `DotFont` HUD clock.
pub fn format_hud_clock(elapsed_ms: u64) -> String {
    let total_secs = elapsed_ms / 1000;
    let mins = total_secs / 60;
    let secs = total_secs % 60;
    format!("{mins}:{secs:02}")
}

#[cfg(target_os = "macos")]
pub(crate) mod native {
    use super::*;
    use crate::ui::AccentColor;
    use crate::ui::theme::{
        DotFont, Rgba, ThemePalette,
        cocoa::{appearance_for, apply_led_glow, font_medium, font_regular, make_label, style_layer},
        render_dot_text,
    };

    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::time::Instant;

    use block2::RcBlock;
    use objc2::rc::Retained;
    use objc2::{MainThreadMarker, msg_send};
    use objc2_app_kit::{
        NSAppearanceCustomization, NSBackingStoreType, NSColor, NSPanel, NSScreen,
        NSStatusWindowLevel, NSTextField, NSView, NSWindowCollectionBehavior, NSWindowStyleMask,
        NSWorkspace,
    };
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    use objc2_foundation::{NSNumber, NSRect, NSString, NSTimer, NSValue};
    use objc2_quartz_core::{
        CALayer, CASpringAnimation, CATransaction, kCACornerCurveContinuous,
    };

    struct MeterGrid {
        /// Pre-allocated `[col][row]` GPU dot sublayers (`21 × 7 = 147` layers, created once!).
        dots: Vec<Vec<Retained<CALayer>>>,
        container: Retained<CALayer>,
    }

    impl MeterGrid {
        fn new(scale: f64) -> Self {
            let container = CALayer::layer();
            container.setMasksToBounds(false);
            let diam = DotFont::dot_diameter(METER_PITCH, scale);
            let offset = (METER_PITCH - diam) * 0.5;
            let mut dots = Vec::with_capacity(EXPANDED_DOT_COLS);

            for col in 0..EXPANDED_DOT_COLS {
                let mut col_layers = Vec::with_capacity(DOT_ROWS);
                for row in 0..DOT_ROWS {
                    let dot = CALayer::layer();
                    dot.setFrame(CGRect::new(
                        CGPoint::new(
                            col as f64 * METER_PITCH + offset,
                            row as f64 * METER_PITCH + offset,
                        ),
                        CGSize::new(diam, diam),
                    ));
                    dot.setCornerRadius(diam * 0.5);
                    dot.setContentsScale(scale);
                    container.addSublayer(&dot);
                    col_layers.push(dot);
                }
                dots.push(col_layers);
            }

            Self { dots, container }
        }

        fn update_bars(
            &self,
            visible_cols: usize,
            heights: &[usize],
            lit: Rgba,
            unlit: Option<Rgba>,
        ) {
            let lit_cg = lit.to_cg_color();
            let unlit_cg = unlit.map(Rgba::to_cg_color);

            CATransaction::begin();
            CATransaction::setDisableActions(true);

            for (col, col_layers) in self.dots.iter().enumerate() {
                if col >= visible_cols {
                    for dot in col_layers {
                        dot.setOpacity(0.0);
                        dot.setShadowOpacity(0.0);
                    }
                    continue;
                }
                let h = heights.get(col).copied().unwrap_or(1).clamp(1, DOT_ROWS);
                let low = (DOT_ROWS - h) / 2;
                let high = low + h;
                let is_peak_col = h >= 5;
                for (row, dot) in col_layers.iter().enumerate() {
                    if row >= low && row < high {
                        dot.setBackgroundColor(Some(&lit_cg));
                        dot.setOpacity(1.0);
                        // Physical LED bloom on peak waveform dots!
                        if is_peak_col && (row == low || row == high - 1) {
                            dot.setShadowColor(Some(&lit_cg));
                            dot.setShadowRadius(4.5);
                            dot.setShadowOpacity(0.72);
                            dot.setShadowOffset(CGSize::new(0.0, 0.0));
                        } else {
                            dot.setShadowOpacity(0.0);
                        }
                    } else if let Some(ref bg) = unlit_cg {
                        dot.setBackgroundColor(Some(bg));
                        dot.setOpacity(1.0);
                        dot.setShadowOpacity(0.0);
                    } else {
                        dot.setOpacity(0.0);
                        dot.setShadowOpacity(0.0);
                    }
                }
            }

            CATransaction::commit();
        }
    }

    /// Native macOS `NSPanel` + matte obsidian `card_view` + `CALayer` HUD controller (main thread only).
    pub(crate) struct HudController {
        panel: Retained<NSPanel>,
        stage_view: Retained<NSView>,
        _card_view: Retained<NSView>,
        card_layer: Retained<CALayer>,
        meter: Rc<MeterGrid>,
        status_dot_layer: Retained<CALayer>,
        clock_dot_layer: Retained<CALayer>,
        badge_view: Retained<NSView>,
        badge_label: Retained<NSTextField>,
        preview_label: Retained<NSTextField>,
        expanded_overlay: Retained<NSView>,
        last_mode: Rc<Cell<HudVisualMode>>,
        last_status_key: String,
        last_clock_key: String,
        palette: ThemePalette,
        scale: f64,
        wave_timer: Option<Retained<NSTimer>>,
        wave_started: Rc<RefCell<Instant>>,
        dismiss_timer: Option<Retained<NSTimer>>,
    }

    impl HudController {
        pub(crate) fn new(mtm: MainThreadMarker, accent: AccentColor, dark_mode: bool) -> Self {
            let palette = ThemePalette::new(accent, dark_mode);
            let (screen_rect, scale) = active_screen_frame_and_scale(mtm);
            let geom = compute_hud_geometry(
                HudVisualMode::CompactPill,
                screen_rect.origin.x,
                screen_rect.origin.y,
                screen_rect.size.width,
            );

            let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
            let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
                mtm.alloc(),
                NSRect::new(
                    CGPoint::new(geom.stage_x, geom.stage_y),
                    CGSize::new(geom.stage_w, geom.stage_h),
                ),
                style,
                NSBackingStoreType::Buffered,
                false,
            );

            panel.setLevel(NSStatusWindowLevel);
            panel.setOpaque(false);
            panel.setBackgroundColor(Some(&NSColor::clearColor()));
            panel.setHasShadow(false);
            panel.setHidesOnDeactivate(false);
            panel.setIgnoresMouseEvents(true);
            panel.setFloatingPanel(true);
            panel.setBecomesKeyOnlyIfNeeded(true);
            panel.setCollectionBehavior(
                NSWindowCollectionBehavior::CanJoinAllSpaces
                    | NSWindowCollectionBehavior::FullScreenAuxiliary
                    | NSWindowCollectionBehavior::IgnoresCycle,
            );
            if let Some(app_dark) = appearance_for(true) {
                panel.setAppearance(Some(&app_dark));
            }

            let stage_view = NSView::initWithFrame(
                mtm.alloc(),
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(geom.stage_w, geom.stage_h)),
            );
            stage_view.setWantsLayer(true);
            panel.setContentView(Some(&stage_view));

            // Dedicated layer-backed `card_view` added BEFORE `expanded_overlay` so CoreAnimation
            // composites matte obsidian + LED dot layers cleanly behind text with zero blur occlusion!
            let card_view = NSView::initWithFrame(
                mtm.alloc(),
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(geom.stage_w, geom.stage_h)),
            );
            card_view.setWantsLayer(true);
            if let Some(cv_layer) = card_view.layer() {
                cv_layer.setMasksToBounds(false);
            }

            // Matte obsidian Dotspeak card (`#1B1B1D @ 97%` pill / `#101113 @ 97%` panel) + luminous rim + soft drop shadow.
            let card_layer = CALayer::layer();
            card_layer.setFrame(CGRect::new(
                CGPoint::new(geom.card_x, geom.card_y),
                CGSize::new(geom.card_w, geom.card_h),
            ));
            card_layer.setCornerRadius(geom.corner_radius);
            card_layer.setCornerCurve(unsafe { kCACornerCurveContinuous });
            card_layer.setBorderWidth(1.0);
            card_layer.setContentsScale(scale);
            let pill_bg = Rgba::hex_alpha(0x1B1B1D, 0.97).to_cg_color();
            let pill_border = palette.border_hud_pill.to_cg_color();
            let shadow_col = Rgba::hex(0x000000).to_cg_color();
            card_layer.setBackgroundColor(Some(&pill_bg));
            card_layer.setBorderColor(Some(&pill_border));
            card_layer.setShadowColor(Some(&shadow_col));
            card_layer.setShadowOpacity(0.48);
            card_layer.setShadowRadius(10.0);
            card_layer.setShadowOffset(CGSize::new(0.0, -4.0));

            let meter = Rc::new(MeterGrid::new(scale));
            meter.container.setFrame(CGRect::new(
                CGPoint::new(
                    (HUD_COMPACT_W - COMPACT_DOT_COLS as f64 * METER_PITCH) * 0.5,
                    (HUD_COMPACT_H - DOT_ROWS as f64 * METER_PITCH) * 0.5,
                ),
                CGSize::new(
                    EXPANDED_DOT_COLS as f64 * METER_PITCH,
                    DOT_ROWS as f64 * METER_PITCH,
                ),
            ));
            card_layer.addSublayer(&meter.container);

            // Cached DotFont layers for Status Word & Clock/Latency with physical LED bloom.
            let status_dot_layer = CALayer::layer();
            status_dot_layer.setContentsScale(scale);
            status_dot_layer.setOpacity(0.0);
            card_layer.addSublayer(&status_dot_layer);

            let clock_dot_layer = CALayer::layer();
            clock_dot_layer.setContentsScale(scale);
            clock_dot_layer.setOpacity(0.0);
            card_layer.addSublayer(&clock_dot_layer);

            if let Some(cv_layer) = card_view.layer() {
                cv_layer.addSublayer(&card_layer);
            }
            stage_view.addSubview(&card_view);

            // Expanded text overlay aligned with the expanded 396×54 card inside HudStage.
            let expanded_x = ((HUD_STAGE_W - HUD_EXPANDED_W) * 0.5).round();
            let expanded_overlay = NSView::initWithFrame(
                mtm.alloc(),
                NSRect::new(
                    CGPoint::new(expanded_x, HUD_STAGE_MARGIN),
                    CGSize::new(HUD_EXPANDED_W, HUD_EXPANDED_H),
                ),
            );
            expanded_overlay.setWantsLayer(true);
            expanded_overlay.setHidden(true);

            // Compact rounded pill context badge (`Danglish · T3 Code` or `Private · Shielded`).
            let badge_view = NSView::initWithFrame(
                mtm.alloc(),
                NSRect::new(CGPoint::new(192.0, 29.0), CGSize::new(108.0, 16.0)),
            );
            style_layer(
                &badge_view,
                Some(Rgba::hex_alpha(0xFFFFFF, 0.10)),
                8.0,
                1.0,
                Some(Rgba::hex_alpha(0xFFFFFF, 0.14)),
            );
            let badge_label = make_label(
                mtm,
                NSRect::new(CGPoint::new(0.0, 1.5), CGSize::new(108.0, 13.0)),
                "",
                &font_medium(10.0),
                Rgba::hex(0xC6C9D1),
            );
            badge_label.setAlignment(objc2_app_kit::NSTextAlignment::Center);
            badge_view.addSubview(&badge_label);
            expanded_overlay.addSubview(&badge_view);

            // Live streaming transcript line (`12pt SF Pro`, head-truncated `...newest words`).
            let preview_label = make_label(
                mtm,
                NSRect::new(CGPoint::new(89.0, 8.0), CGSize::new(HUD_EXPANDED_W - 103.0, 17.0)),
                "",
                &font_regular(12.0),
                Rgba::hex(0xECEEF2),
            );
            unsafe {
                let _: () = msg_send![&*preview_label, setLineBreakMode: 3usize];
            }
            expanded_overlay.addSubview(&preview_label);
            stage_view.addSubview(&expanded_overlay);

            Self {
                panel,
                stage_view,
                _card_view: card_view,
                card_layer,
                meter,
                status_dot_layer,
                clock_dot_layer,
                badge_view,
                badge_label,
                preview_label,
                expanded_overlay,
                last_mode: Rc::new(Cell::new(HudVisualMode::Hidden)),
                last_status_key: String::new(),
                last_clock_key: String::new(),
                palette,
                scale,
                wave_timer: None,
                wave_started: Rc::new(RefCell::new(Instant::now())),
                dismiss_timer: None,
            }
        }

        pub(crate) fn capture_png(&self, path: &std::path::Path) -> bool {
            crate::ui::theme::cocoa::capture_layer_to_png(&self.stage_view, path)
        }

        pub(crate) fn set_theme(&mut self, accent: AccentColor, dark_mode: bool) {
            self.palette = ThemePalette::new(accent, dark_mode);
            self.last_status_key.clear();
            self.last_clock_key.clear();
        }

        fn stop_processing_wave(&mut self) {
            if let Some(timer) = self.wave_timer.take() {
                timer.invalidate();
            }
        }

        fn stop_dismiss_timer(&mut self) {
            if let Some(timer) = self.dismiss_timer.take() {
                timer.invalidate();
            }
            self.panel.setAlphaValue(1.0);
        }

        fn schedule_auto_dismiss(&mut self, hold_secs: f64) {
            self.stop_dismiss_timer();
            let panel = self.panel.clone();
            let last_mode = Rc::clone(&self.last_mode);
            let started = Instant::now();
            let fade_secs = if NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion()
            {
                0.0
            } else {
                0.15
            };

            let block = RcBlock::new(move |timer: std::ptr::NonNull<NSTimer>| {
                let elapsed = started.elapsed().as_secs_f64();
                if elapsed < hold_secs {
                    return;
                }
                let fade_t = elapsed - hold_secs;
                if fade_secs <= 0.0 || fade_t >= fade_secs {
                    panel.orderOut(None);
                    panel.setAlphaValue(1.0);
                    last_mode.set(HudVisualMode::Hidden);
                    unsafe { timer.as_ref().invalidate() };
                } else {
                    let alpha = (1.0 - (fade_t / fade_secs)).clamp(0.0, 1.0);
                    panel.setAlphaValue(alpha);
                }
            });

            let timer = unsafe {
                NSTimer::scheduledTimerWithTimeInterval_repeats_block(
                    1.0 / 60.0,
                    true,
                    &block,
                )
            };
            self.dismiss_timer = Some(timer);
        }

        fn start_processing_wave(&mut self, cols: usize, show_unlit: bool) {
            self.stop_processing_wave();
            *self.wave_started.borrow_mut() = Instant::now();
            let meter = Rc::clone(&self.meter);
            let started = Rc::clone(&self.wave_started);
            let accent = self.palette.accent;
            let unlit = show_unlit.then_some(self.palette.dot_unlit_meter);

            let block = RcBlock::new(move |_timer: std::ptr::NonNull<NSTimer>| {
                let elapsed = started.borrow().elapsed().as_secs_f64();
                let phase = elapsed / 0.95;
                let bars = compute_processing_wave(phase, cols);
                meter.update_bars(cols, &bars, accent, unlit);
            });

            let timer = unsafe {
                NSTimer::scheduledTimerWithTimeInterval_repeats_block(
                    1.0 / 60.0,
                    true,
                    &block,
                )
            };
            self.wave_timer = Some(timer);
        }

        #[allow(clippy::too_many_arguments)]
        fn update_dot_layer(
            layer: &CALayer,
            cache_key: &mut String,
            text: &str,
            color: Rgba,
            unlit: Option<Rgba>,
            glow: bool,
            scale: f64,
            x: f64,
            y: f64,
            right_align_to: Option<f64>,
        ) {
            let key = format!("{text}|{:.3},{:.3},{:.3}|{glow}", color.r, color.g, color.b);
            if *cache_key == key {
                return;
            }
            *cache_key = key;

            let bmp = render_dot_text(text, 0, 1.75, scale, color, unlit);
            let origin_x = match right_align_to {
                Some(right_edge) => (right_edge - bmp.width_pt).max(89.0),
                None => x,
            };

            CATransaction::begin();
            CATransaction::setDisableActions(true);
            layer.setFrame(CGRect::new(
                CGPoint::new(origin_x, y),
                CGSize::new(bmp.width_pt, bmp.height_pt),
            ));
            if let Some(cg) = bmp.to_cg_image() {
                unsafe {
                    let _: () = msg_send![layer, setContents: &*cg];
                }
            }
            if glow {
                apply_led_glow(layer, color, 4.0, 0.55);
            } else {
                layer.setShadowOpacity(0.0);
            }
            layer.setOpacity(1.0);
            CATransaction::commit();
        }

        fn morph_to(&mut self, mtm: MainThreadMarker, mode: HudVisualMode) {
            let (screen_rect, scale) = active_screen_frame_and_scale(mtm);
            self.scale = scale;
            let geom = compute_hud_geometry(
                mode,
                screen_rect.origin.x,
                screen_rect.origin.y,
                screen_rect.size.width,
            );

            self.panel.setFrame_display(
                NSRect::new(
                    CGPoint::new(geom.stage_x, geom.stage_y),
                    CGSize::new(geom.stage_w, geom.stage_h),
                ),
                false,
            );

            let reduce_motion =
                NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion();
            let prev_mode = self.last_mode.get();
            let old_bounds = self.card_layer.bounds();
            let new_bounds =
                CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(geom.card_w, geom.card_h));
            let new_pos = CGPoint::new(
                geom.card_x + geom.card_w * 0.5,
                geom.card_y + geom.card_h * 0.5,
            );

            CATransaction::begin();
            CATransaction::setDisableActions(true);
            self.card_layer.setBounds(new_bounds);
            self.card_layer.setPosition(new_pos);
            self.card_layer.setCornerRadius(geom.corner_radius);
            self.card_layer
                .setCornerCurve(unsafe { kCACornerCurveContinuous });

            match mode {
                HudVisualMode::CompactPill => {
                    let bg = Rgba::hex_alpha(0x1B1B1D, 0.97).to_cg_color();
                    let border = self.palette.border_hud_pill.to_cg_color();
                    self.card_layer.setBackgroundColor(Some(&bg));
                    self.card_layer.setBorderColor(Some(&border));
                    self.card_layer.setShadowOpacity(0.48);
                    self.card_layer.setShadowRadius(10.0);
                    self.card_layer.setShadowOffset(CGSize::new(0.0, -4.0));
                    self.meter.container.setFrame(CGRect::new(
                        CGPoint::new(
                            (HUD_COMPACT_W - COMPACT_DOT_COLS as f64 * METER_PITCH) * 0.5,
                            (HUD_COMPACT_H - DOT_ROWS as f64 * METER_PITCH) * 0.5,
                        ),
                        CGSize::new(
                            EXPANDED_DOT_COLS as f64 * METER_PITCH,
                            DOT_ROWS as f64 * METER_PITCH,
                        ),
                    ));
                    self.status_dot_layer.setOpacity(0.0);
                    self.clock_dot_layer.setOpacity(0.0);
                    self.expanded_overlay.setHidden(true);
                }
                HudVisualMode::ExpandedPanel => {
                    let bg = Rgba::hex_alpha(0x101113, 0.97).to_cg_color();
                    let border = self.palette.border_hud_panel.to_cg_color();
                    self.card_layer.setBackgroundColor(Some(&bg));
                    self.card_layer.setBorderColor(Some(&border));
                    self.card_layer.setShadowOpacity(0.56);
                    self.card_layer.setShadowRadius(16.0);
                    self.card_layer.setShadowOffset(CGSize::new(0.0, -7.0));
                    self.meter.container.setFrame(CGRect::new(
                        CGPoint::new(14.0, (HUD_EXPANDED_H - DOT_ROWS as f64 * METER_PITCH) * 0.5),
                        CGSize::new(
                            EXPANDED_DOT_COLS as f64 * METER_PITCH,
                            DOT_ROWS as f64 * METER_PITCH,
                        ),
                    ));
                    self.expanded_overlay.setHidden(false);
                }
                HudVisualMode::Hidden => {}
            }
            CATransaction::commit();

            // Settle spring (`mass: 1, stiffness: 520, damping: 38`) on Pill <-> Panel morph.
            if !reduce_motion
                && prev_mode != HudVisualMode::Hidden
                && prev_mode != mode
                && mode != HudVisualMode::Hidden
            {
                let key = NSString::from_str("bounds");
                let spring = CASpringAnimation::animationWithKeyPath(Some(&key));
                spring.setMass(1.0);
                spring.setStiffness(520.0);
                spring.setDamping(38.0);
                let from_val =
                    NSValue::new::<NSRect>(NSRect::new(old_bounds.origin, old_bounds.size));
                let to_val =
                    NSValue::new::<NSRect>(NSRect::new(new_bounds.origin, new_bounds.size));
                unsafe {
                    let _: () = msg_send![&*spring, setFromValue: &*from_val];
                    let _: () = msg_send![&*spring, setToValue: &*to_val];
                    let dur: f64 = msg_send![&*spring, settlingDuration];
                    let _: () = msg_send![&*spring, setDuration: dur];
                }
                self.card_layer.addAnimation_forKey(&spring, Some(&key));
            }

            // Pop-in spring when appearing from Hidden.
            if !reduce_motion
                && prev_mode == HudVisualMode::Hidden
                && mode != HudVisualMode::Hidden
            {
                let scale_key = NSString::from_str("transform.scale");
                let pop = CASpringAnimation::animationWithKeyPath(Some(&scale_key));
                pop.setMass(1.0);
                pop.setStiffness(420.0);
                pop.setDamping(27.0);
                let from_s = NSNumber::new_f64(if mode == HudVisualMode::CompactPill {
                    0.65
                } else {
                    0.88
                });
                let to_s = NSNumber::new_f64(1.0);
                unsafe {
                    let _: () = msg_send![&*pop, setFromValue: &*from_s];
                    let _: () = msg_send![&*pop, setToValue: &*to_s];
                    let dur: f64 = msg_send![&*pop, settlingDuration];
                    let _: () = msg_send![&*pop, setDuration: dur];
                }
                self.card_layer.addAnimation_forKey(&pop, Some(&scale_key));
            }
        }

        pub(crate) fn update(&mut self, mtm: MainThreadMarker, state: HudState) {
            let prev_mode = self.last_mode.get();
            let next_mode = resolve_hud_visual_mode(&state, prev_mode);
            if next_mode == HudVisualMode::Hidden {
                self.stop_processing_wave();
                self.stop_dismiss_timer();
                self.panel.orderOut(None);
                self.last_mode.set(HudVisualMode::Hidden);
                return;
            }

            // Cancel any pending auto-dismiss fade on new active states.
            if matches!(
                state,
                HudState::Starting | HudState::Listening { .. } | HudState::Processing { .. }
            ) {
                self.stop_dismiss_timer();
            }

            let was_hidden = prev_mode == HudVisualMode::Hidden;
            if next_mode != prev_mode {
                self.morph_to(mtm, next_mode);
            }
            self.last_mode.set(next_mode);

            let status_y = HUD_EXPANDED_H - 11.0 - 12.25;
            let right_edge = HUD_EXPANDED_W - 14.0;

            match state {
                HudState::Hidden => {}
                HudState::Starting => {
                    self.stop_processing_wave();
                    let idle_bars = [1usize; COMPACT_DOT_COLS];
                    self.meter
                        .update_bars(COMPACT_DOT_COLS, &idle_bars, Rgba::hex(0x6C6F76), None);
                }
                HudState::Listening {
                    hands_free,
                    command_mode,
                    whisper_boost,
                    context_badge,
                    private_shielded,
                    elapsed_ms,
                    bands,
                    preview_text,
                } => {
                    self.stop_processing_wave();
                    if next_mode == HudVisualMode::CompactPill {
                        let bars = compute_compact_columns(&bands);
                        self.meter
                            .update_bars(COMPACT_DOT_COLS, &bars, self.palette.accent, None);
                    } else {
                        let bars = compute_expanded_columns(&bands);
                        let meter_color = if command_mode {
                            Rgba::hex(0xA98BFF)
                        } else {
                            self.palette.accent
                        };
                        self.meter.update_bars(
                            EXPANDED_DOT_COLS,
                            &bars,
                            meter_color,
                            Some(self.palette.dot_unlit_meter),
                        );

                        let status_word = if command_mode {
                            "COMMAND"
                        } else if hands_free {
                            "HANDS-FREE"
                        } else {
                            "LISTENING"
                        };
                        Self::update_dot_layer(
                            &self.status_dot_layer,
                            &mut self.last_status_key,
                            status_word,
                            meter_color,
                            Some(self.palette.dot_unlit_text),
                            true,
                            self.scale,
                            89.0,
                            status_y,
                            None,
                        );

                        let clock_str = format_hud_clock(elapsed_ms);
                        Self::update_dot_layer(
                            &self.clock_dot_layer,
                            &mut self.last_clock_key,
                            &clock_str,
                            Rgba::hex(0x94979E),
                            None,
                            false,
                            self.scale,
                            0.0,
                            status_y,
                            Some(right_edge),
                        );

                        let badge_text = if private_shielded {
                            if whisper_boost {
                                "Private · Whisper".to_string()
                            } else {
                                "Private".to_string()
                            }
                        } else if whisper_boost {
                            let app_part = context_badge
                                .split_once('·')
                                .map(|(_, rhs)| rhs.trim())
                                .filter(|s| !s.is_empty());
                            match app_part {
                                Some(app) => format!("Whisper · {app}"),
                                None => "Whisper Boost".to_string(),
                            }
                        } else {
                            context_badge
                        };
                        self.update_badge(&badge_text, private_shielded || whisper_boost);

                        let (line, is_hint) = if !preview_text.trim().is_empty() {
                            (preview_text, false)
                        } else if command_mode {
                            ("Say how to rewrite selected text".to_string(), true)
                        } else if hands_free {
                            ("Press fn again to finish · Esc cancels".to_string(), true)
                        } else {
                            ("Speak, then let go".to_string(), true)
                        };
                        self.set_preview_line(&line, is_hint);
                    }
                }
                HudState::Processing { context_badge } => {
                    if next_mode == HudVisualMode::CompactPill {
                        self.start_processing_wave(COMPACT_DOT_COLS, false);
                    } else {
                        self.start_processing_wave(EXPANDED_DOT_COLS, true);
                        Self::update_dot_layer(
                            &self.status_dot_layer,
                            &mut self.last_status_key,
                            "WRITING",
                            self.palette.accent,
                            Some(self.palette.dot_unlit_text),
                            true,
                            self.scale,
                            89.0,
                            status_y,
                            None,
                        );
                        Self::update_dot_layer(
                            &self.clock_dot_layer,
                            &mut self.last_clock_key,
                            "METAL",
                            Rgba::hex(0x6C6F76),
                            None,
                            false,
                            self.scale,
                            0.0,
                            status_y,
                            Some(right_edge),
                        );
                        self.update_badge(&context_badge, false);
                        self.set_preview_line("Transcribing & polishing locally…", true);
                    }
                }
                HudState::Done {
                    latency_ms,
                    summary,
                } => {
                    self.stop_processing_wave();
                    if next_mode == HudVisualMode::CompactPill {
                        let victory_bars = [3usize, 5, 5, 7, 7, 7, 7, 7, 5, 5, 3];
                        self.meter.update_bars(
                            COMPACT_DOT_COLS,
                            &victory_bars,
                            self.palette.accent,
                            None,
                        );
                        self.schedule_auto_dismiss(0.55);
                    } else {
                        let full_bars = [5usize; EXPANDED_DOT_COLS];
                        self.meter.update_bars(
                            EXPANDED_DOT_COLS,
                            &full_bars,
                            self.palette.accent,
                            Some(self.palette.dot_unlit_meter),
                        );
                        Self::update_dot_layer(
                            &self.status_dot_layer,
                            &mut self.last_status_key,
                            "TYPED",
                            self.palette.accent,
                            Some(self.palette.dot_unlit_text),
                            true,
                            self.scale,
                            89.0,
                            status_y,
                            None,
                        );
                        let ms_flash = format!("{latency_ms} MS");
                        Self::update_dot_layer(
                            &self.clock_dot_layer,
                            &mut self.last_clock_key,
                            &ms_flash,
                            self.palette.accent,
                            None,
                            true,
                            self.scale,
                            0.0,
                            status_y,
                            Some(right_edge),
                        );
                        self.update_badge("", false);
                        let line = if summary.trim().is_empty() {
                            format!("Inserted in {latency_ms} ms")
                        } else {
                            summary
                        };
                        self.set_preview_line(&line, false);
                        self.schedule_auto_dismiss(0.90);
                    }
                }
                HudState::Error(msg) => {
                    self.stop_processing_wave();
                    let err_bars = [1usize; EXPANDED_DOT_COLS];
                    let red = self.palette.semantic_red;
                    self.meter.update_bars(
                        EXPANDED_DOT_COLS,
                        &err_bars,
                        red,
                        Some(self.palette.dot_unlit_meter),
                    );
                    Self::update_dot_layer(
                        &self.status_dot_layer,
                        &mut self.last_status_key,
                        "ERROR",
                        red,
                        Some(self.palette.dot_unlit_text),
                        true,
                        self.scale,
                        89.0,
                        status_y,
                        None,
                    );
                    self.clock_dot_layer.setOpacity(0.0);
                    self.last_clock_key.clear();
                    self.update_badge("", false);
                    self.set_preview_line(&msg, false);
                    self.schedule_auto_dismiss(2.2);
                }
            }

            if was_hidden {
                self.panel.orderFrontRegardless();
            }
        }

        fn update_badge(&self, text: &str, shielded: bool) {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                self.badge_view.setHidden(true);
                return;
            }
            let badge_w = ((trimmed.chars().count() as f64) * 5.2 + 16.0).clamp(54.0, 134.0);
            self.badge_view.setFrame(NSRect::new(
                CGPoint::new(192.0, 29.0),
                CGSize::new(badge_w, 16.0),
            ));
            self.badge_label.setFrame(NSRect::new(
                CGPoint::new(0.0, 1.5),
                CGSize::new(badge_w, 13.0),
            ));
            self.badge_label.setStringValue(&NSString::from_str(trimmed));
            let col = if shielded {
                self.palette.accent.to_ns_color()
            } else {
                Rgba::hex(0xC6C9D1).to_ns_color()
            };
            self.badge_label.setTextColor(Some(&col));
            self.badge_view.setHidden(false);
        }

        fn set_preview_line(&self, text: &str, is_hint: bool) {
            self.preview_label.setStringValue(&NSString::from_str(text));
            let color = if is_hint {
                Rgba::hex(0x94979E).to_ns_color()
            } else {
                Rgba::hex(0xECEEF2).to_ns_color()
            };
            self.preview_label.setTextColor(Some(&color));
        }
    }

    impl Drop for HudController {
        fn drop(&mut self) {
            self.stop_processing_wave();
            self.stop_dismiss_timer();
        }
    }

    fn active_screen_frame_and_scale(mtm: MainThreadMarker) -> (NSRect, f64) {
        if let Some(screen) = NSScreen::mainScreen(mtm) {
            let vis = screen.visibleFrame();
            let scale = screen.backingScaleFactor().max(1.0);
            (vis, scale)
        } else {
            (
                NSRect::new(CGPoint::new(0.0, 0.0), CGSize::new(1512.0, 982.0)),
                2.0,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_morph_geometry_matches_visk_blueprint_specs() {
        let compact = compute_hud_geometry(HudVisualMode::CompactPill, 0.0, 32.0, 1512.0);
        assert_eq!(compact.stage_w, 460.0);
        assert_eq!(compact.stage_h, 118.0);
        assert_eq!(compact.card_w, 70.0);
        assert_eq!(compact.card_h, 34.0);
        assert_eq!(compact.corner_radius, 17.0);
        assert_eq!(compact.stage_x, 526.0);
        assert_eq!(compact.stage_y, 24.0);
        assert_eq!(compact.card_x, 195.0);
        assert_eq!(compact.card_y, 32.0);

        let expanded = compute_hud_geometry(HudVisualMode::ExpandedPanel, 0.0, 32.0, 1512.0);
        assert_eq!(expanded.stage_w, compact.stage_w);
        assert_eq!(expanded.stage_h, compact.stage_h);
        assert_eq!(expanded.card_w, 396.0);
        assert_eq!(expanded.card_h, 54.0);
        assert_eq!(expanded.corner_radius, 16.0);
        assert_eq!(expanded.card_x, 32.0);
        assert_eq!(expanded.card_y, 32.0);
    }

    #[test]
    fn hud_visual_mode_transitions_cleanly_between_pill_and_panel() {
        assert_eq!(hud_visual_mode(&HudState::Hidden), HudVisualMode::Hidden);
        assert_eq!(
            hud_visual_mode(&HudState::Starting),
            HudVisualMode::CompactPill
        );
        // Normal push-to-talk stays in jewel-like 70x34 CompactPill even when context_badge is populated!
        assert_eq!(
            hud_visual_mode(&HudState::Listening {
                hands_free: false,
                command_mode: false,
                whisper_boost: false,
                context_badge: "Danglish · T3 Code".into(),
                private_shielded: false,
                elapsed_ms: 500,
                bands: [0.2; 16],
                preview_text: String::new(),
            }),
            HudVisualMode::CompactPill
        );
        // Expands to 396x54 ExpandedPanel when live streaming preview text arrives, hands_free, command_mode, or shielded.
        assert_eq!(
            hud_visual_mode(&HudState::Listening {
                hands_free: false,
                command_mode: false,
                whisper_boost: true,
                context_badge: "Danglish · T3 Code".into(),
                private_shielded: false,
                elapsed_ms: 1200,
                bands: [0.5; 16],
                preview_text: "Hej team".into(),
            }),
            HudVisualMode::ExpandedPanel
        );
        assert_eq!(
            hud_visual_mode(&HudState::Listening {
                hands_free: true,
                command_mode: false,
                whisper_boost: false,
                context_badge: String::new(),
                private_shielded: false,
                elapsed_ms: 200,
                bands: [0.1; 16],
                preview_text: String::new(),
            }),
            HudVisualMode::ExpandedPanel
        );
        // Processing & Done preserve CompactPill vs ExpandedPanel!
        assert_eq!(
            resolve_hud_visual_mode(
                &HudState::Processing {
                    context_badge: "Danglish · T3 Code".into(),
                },
                HudVisualMode::CompactPill,
            ),
            HudVisualMode::CompactPill
        );
        assert_eq!(
            resolve_hud_visual_mode(
                &HudState::Processing {
                    context_badge: "Danglish · T3 Code".into(),
                },
                HudVisualMode::ExpandedPanel,
            ),
            HudVisualMode::ExpandedPanel
        );
        assert_eq!(
            resolve_hud_visual_mode(
                &HudState::Done {
                    latency_ms: 140,
                    summary: "6 words".into(),
                },
                HudVisualMode::CompactPill,
            ),
            HudVisualMode::CompactPill
        );
        assert_eq!(
            resolve_hud_visual_mode(
                &HudState::Done {
                    latency_ms: 140,
                    summary: "14 words".into(),
                },
                HudVisualMode::ExpandedPanel,
            ),
            HudVisualMode::ExpandedPanel
        );
        assert_eq!(
            hud_visual_mode(&HudState::Error("Mic unavailable".into())),
            HudVisualMode::ExpandedPanel
        );
    }

    #[test]
    fn bar_quantization_and_processing_wave_produce_symmetric_odd_dot_heights() {
        assert_eq!(quantize_bar_height(0.0), 1);
        assert_eq!(quantize_bar_height(0.35), 3);
        assert_eq!(quantize_bar_height(0.68), 5);
        assert_eq!(quantize_bar_height(1.0), 7);

        let compact = compute_compact_columns(&[1.0; 16]);
        assert_eq!(compact[5], 7);
        assert_eq!(compact[0], compact[10]);
        assert_eq!(compact[2], compact[8]);

        let wave = compute_processing_wave(0.5, EXPANDED_DOT_COLS);
        assert_eq!(wave.len(), EXPANDED_DOT_COLS);
        assert!(wave.iter().all(|&h| matches!(h, 1 | 3 | 5 | 7)));
        assert_eq!(format_hud_clock(5_000), "0:05");
        assert_eq!(format_hud_clock(125_400), "2:05");
    }
}
