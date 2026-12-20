//! Visk Matte Obsidian / Paper Light Theme System, 5×7 `DotFont` Bitmap Engine,
//! Continuous Squircle Styling, Custom Animated `DotSwitch`, and CoreAnimation Helpers.
//!
//! Craft inspired by Braun × Teenage Engineering hardware instruments:
//! - 4 tightly stepped matte obsidian surfaces (`#101113` -> `#16171A` -> `#1E1F23` -> `#26282D`)
//! - Continuous squircle corners (`kCACornerCurveContinuous`) + `1pt` luminous specular hairlines
//! - Physical LED bloom glow (`radius 4.5`, `opacity 0.72`) on active lamps, wordmarks & waveforms
//! - Custom `CALayer`-backed animated `DotSwitch` capsule toggles (zero default macOS checkboxes)
//! - 5×7 `DotFont` bitmap glyphs including Danish `Æ Ø Å` rendered once to sRGB `CGImage`

use crate::ui::AccentColor;

/// Platform-independent sRGB color (`0.0..=1.0`) with alpha.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rgba {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

impl Rgba {
    /// Creates an opaque sRGB color from a 24-bit hex literal like `0x101113`.
    pub const fn hex(rgb: u32) -> Self {
        Self::hex_alpha(rgb, 1.0)
    }

    /// Creates an sRGB color with explicit alpha (`0.0..=1.0`).
    pub const fn hex_alpha(rgb: u32, a: f64) -> Self {
        let r = ((rgb >> 16) & 0xFF) as f64 / 255.0;
        let g = ((rgb >> 8) & 0xFF) as f64 / 255.0;
        let b = (rgb & 0xFF) as f64 / 255.0;
        Self { r, g, b, a }
    }

    /// Returns a copy of this color with a replaced alpha value.
    pub const fn with_alpha(self, a: f64) -> Self {
        Self { a, ..self }
    }

    /// Returns premultiplied 8-bit `[R, G, B, A]` suitable for `CGImage` (`PremultipliedLast`).
    pub fn to_premultiplied_rgba8(self) -> [u8; 4] {
        let a = self.a.clamp(0.0, 1.0);
        let r = (self.r.clamp(0.0, 1.0) * a * 255.0).round() as u8;
        let g = (self.g.clamp(0.0, 1.0) * a * 255.0).round() as u8;
        let b = (self.b.clamp(0.0, 1.0) * a * 255.0).round() as u8;
        let a8 = (a * 255.0).round() as u8;
        [r, g, b, a8]
    }
}

/// Complete Visk Matte Obsidian / Paper Light design token palette.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThemePalette {
    pub dark_mode: bool,
    pub accent_kind: AccentColor,

    // 4-step matte surface hierarchy
    pub bg_well: Rgba,
    pub bg_card: Rgba,
    pub bg_pill: Rgba,
    pub bg_hud_panel: Rgba,
    pub bg_card_top: Rgba,
    pub bg_tile: Rgba,
    pub bg_button: Rgba,
    pub bg_button_hover: Rgba,
    pub switch_off_track: Rgba,

    // Foreground / ink
    pub fg_text: Rgba,
    pub fg_label: Rgba,
    pub fg_secondary: Rgba,
    pub fg_tertiary: Rgba,
    pub fg_on_accent: Rgba,

    // Accent & semantics
    pub accent: Rgba,
    pub semantic_red: Rgba,
    pub semantic_green: Rgba,

    // Specular hairline borders
    pub border_rule: Rgba,
    pub border_card: Rgba,
    pub border_field: Rgba,
    pub border_hud_panel: Rgba,
    pub border_hud_pill: Rgba,

    // Dot-matrix & lamps
    pub dot_unlit_text: Rgba,
    pub dot_unlit_meter: Rgba,
    pub dot_unlit_bar: Rgba,
    pub lamp_off: Rgba,
}

impl ThemePalette {
    /// Constructs the refined Visk palette for the chosen LED accent & Obsidian Dark / Paper Light mode.
    pub const fn new(accent: AccentColor, dark_mode: bool) -> Self {
        let (accent_color, on_accent) = accent_colors(accent, dark_mode);
        if dark_mode {
            Self {
                dark_mode: true,
                accent_kind: accent,
                bg_well: Rgba::hex(0x101113),
                bg_card: Rgba::hex(0x16171A),
                bg_pill: Rgba::hex_alpha(0x141518, 0.94),
                bg_hud_panel: Rgba::hex_alpha(0x141518, 0.94),
                bg_card_top: Rgba::hex(0x1E1F23),
                bg_tile: Rgba::hex(0x23252A),
                bg_button: Rgba::hex(0x26282D),
                bg_button_hover: Rgba::hex(0x33363D),
                switch_off_track: Rgba::hex(0x2E3036),
                fg_text: Rgba::hex(0xF4F5F7),
                fg_label: Rgba::hex(0xE6E8EC),
                fg_secondary: Rgba::hex(0x94979E),
                fg_tertiary: Rgba::hex(0x6C6F76),
                fg_on_accent: on_accent,
                accent: accent_color,
                semantic_red: Rgba::hex(0xE5484D),
                semantic_green: Rgba::hex(0x3DDBB4),
                border_rule: Rgba::hex_alpha(0xFFFFFF, 0.065),
                border_card: Rgba::hex_alpha(0xFFFFFF, 0.085),
                border_field: Rgba::hex_alpha(0xFFFFFF, 0.11),
                border_hud_panel: Rgba::hex_alpha(0xFFFFFF, 0.14),
                border_hud_pill: Rgba::hex_alpha(0xFFFFFF, 0.18),
                dot_unlit_text: Rgba::hex_alpha(0xFFFFFF, 0.07),
                dot_unlit_meter: Rgba::hex_alpha(0xFFFFFF, 0.08),
                dot_unlit_bar: Rgba::hex_alpha(0xFFFFFF, 0.10),
                lamp_off: Rgba::hex_alpha(0xFFFFFF, 0.14),
            }
        } else {
            Self {
                dark_mode: false,
                accent_kind: accent,
                bg_well: Rgba::hex(0xEBEDF1),
                bg_card: Rgba::hex(0xF5F6F9),
                // HUD pill & panel stay dark obsidian so LED dots pop cleanly over any wallpaper/app.
                bg_pill: Rgba::hex_alpha(0x141518, 0.94),
                bg_hud_panel: Rgba::hex_alpha(0x141518, 0.94),
                bg_card_top: Rgba::hex(0xFFFFFF),
                bg_tile: Rgba::hex(0xF0F2F6),
                bg_button: Rgba::hex(0xE5E7ED),
                bg_button_hover: Rgba::hex(0xD7DAE2),
                switch_off_track: Rgba::hex(0xCDD1DC),
                fg_text: Rgba::hex(0x121316),
                fg_label: Rgba::hex(0x1E2025),
                fg_secondary: Rgba::hex(0x5B5F68),
                fg_tertiary: Rgba::hex(0x888C96),
                fg_on_accent: on_accent,
                accent: accent_color,
                semantic_red: Rgba::hex(0xD9383E),
                semantic_green: Rgba::hex(0x0F9F7C),
                border_rule: Rgba::hex_alpha(0x000000, 0.07),
                border_card: Rgba::hex_alpha(0x000000, 0.085),
                border_field: Rgba::hex_alpha(0x000000, 0.13),
                border_hud_panel: Rgba::hex_alpha(0xFFFFFF, 0.14),
                border_hud_pill: Rgba::hex_alpha(0xFFFFFF, 0.18),
                dot_unlit_text: Rgba::hex_alpha(0x101113, 0.09),
                dot_unlit_meter: Rgba::hex_alpha(0xFFFFFF, 0.08),
                dot_unlit_bar: Rgba::hex_alpha(0x101113, 0.12),
                lamp_off: Rgba::hex_alpha(0x101113, 0.14),
            }
        }
    }
}

/// Returns `(accent_fill, high_contrast_ink)` for the 7 Visk LED accent swatches.
pub const fn accent_colors(accent: AccentColor, dark_mode: bool) -> (Rgba, Rgba) {
    match (accent, dark_mode) {
        (AccentColor::Amber, true) => (Rgba::hex(0xFFB02E), Rgba::hex(0x101113)),
        (AccentColor::Amber, false) => (Rgba::hex(0xD98A00), Rgba::hex(0x101113)),
        (AccentColor::Coral, true) => (Rgba::hex(0xFF5E45), Rgba::hex(0x101113)),
        (AccentColor::Coral, false) => (Rgba::hex(0xDF3B24), Rgba::hex(0xFFFFFF)),
        (AccentColor::Violet, true) => (Rgba::hex(0xA98BFF), Rgba::hex(0x101113)),
        (AccentColor::Violet, false) => (Rgba::hex(0x7454E8), Rgba::hex(0xFFFFFF)),
        (AccentColor::Blue, true) => (Rgba::hex(0x4C9BFF), Rgba::hex(0x101113)),
        (AccentColor::Blue, false) => (Rgba::hex(0x1E73E8), Rgba::hex(0xFFFFFF)),
        (AccentColor::Pink, true) => (Rgba::hex(0xF4609F), Rgba::hex(0x101113)),
        (AccentColor::Pink, false) => (Rgba::hex(0xD4337A), Rgba::hex(0xFFFFFF)),
        (AccentColor::Mint, true) => (Rgba::hex(0x3DDBB4), Rgba::hex(0x101113)),
        (AccentColor::Mint, false) => (Rgba::hex(0x0F9F7C), Rgba::hex(0x101113)),
        (AccentColor::Paper, true) => (Rgba::hex(0xD8DCE2), Rgba::hex(0x101113)),
        (AccentColor::Paper, false) => (Rgba::hex(0x232427), Rgba::hex(0xF2F3F5)),
    }
}

/// Exact 5×7 dot-matrix bitmap font with full ASCII, hardware symbols, and Danish `Æ Ø Å`.
pub struct DotFont;

impl DotFont {
    pub const WIDTH: usize = 5;
    pub const HEIGHT: usize = 7;

    /// Number of dot columns required to display `text` (5 cols/char + 1 blank separator column).
    pub fn columns(text: &str) -> usize {
        let count = text.chars().count();
        if count == 0 {
            0
        } else {
            count * (Self::WIDTH + 1) - 1
        }
    }

    /// Retina-aligned dot diameter formula (`pitch * 0.75` snapped to device pixels).
    pub fn dot_diameter(pitch: f64, scale: f64) -> f64 {
        let s = scale.max(1.0);
        (pitch * 0.75 * s).round().max(1.0) / s
    }

    /// Returns the 7-row 5-bit glyph bitmap (`bit 4` = leftmost column, `bit 0` = rightmost column).
    pub fn glyph(ch: char) -> [u8; 7] {
        let upper = match ch {
            'a'..='z' => ch.to_ascii_uppercase(),
            'æ' => 'Æ',
            'ø' => 'Ø',
            'å' => 'Å',
            other => other,
        };

        match upper {
            // Letters A-Z
            'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
            'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
            'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
            'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
            'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
            'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
            'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E],
            'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
            'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
            'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
            'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
            'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
            'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
            'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
            'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
            'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
            'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
            'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
            'S' => [0x0E, 0x11, 0x10, 0x0E, 0x01, 0x11, 0x0E],
            'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
            'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
            'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
            'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
            'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
            'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
            'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],

            // Danish / Nordic 5×7 Extensions
            'Æ' => [0x0D, 0x12, 0x12, 0x1F, 0x12, 0x12, 0x13],
            'Ø' => [0x0E, 0x13, 0x15, 0x15, 0x19, 0x11, 0x0E],
            'Å' => [0x04, 0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11],

            // Digits 0-9
            '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
            '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
            '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
            '3' => [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E],
            '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
            '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
            '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
            '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
            '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
            '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],

            // Punctuation & symbols
            ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
            '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04],
            ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
            '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
            '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
            '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
            '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
            '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
            '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
            '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
            ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
            '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
            '"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
            '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
            '×' => [0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00],
            '→' => [0x00, 0x04, 0x02, 0x1F, 0x02, 0x04, 0x00],
            '✓' => [0x00, 0x01, 0x02, 0x14, 0x08, 0x00, 0x00],
            '·' => [0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00],
            '↓' => [0x04, 0x04, 0x04, 0x15, 0x0E, 0x04, 0x00],
            '↑' => [0x04, 0x0E, 0x15, 0x04, 0x04, 0x04, 0x00],
            '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
            '*' => [0x00, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x00],
            '°' => [0x06, 0x09, 0x06, 0x00, 0x00, 0x00, 0x00],
            ' ' => [0x00; 7],
            _ => [0x00, 0x0E, 0x0A, 0x0A, 0x0A, 0x0E, 0x00],
        }
    }
}

/// Premultiplied sRGB RGBA8 bitmap uploaded once to `CALayer.contents` or `NSImage`.
#[derive(Debug, Clone, PartialEq)]
pub struct DotBitmap {
    pub width_px: usize,
    pub height_px: usize,
    pub width_pt: f64,
    pub height_pt: f64,
    pub rgba: Vec<u8>,
}

impl DotBitmap {
    fn blank(width_pt: f64, height_pt: f64, scale: f64) -> Self {
        let s = scale.max(1.0);
        let width_px = (width_pt * s).ceil().max(1.0) as usize;
        let height_px = (height_pt * s).ceil().max(1.0) as usize;
        Self {
            width_px,
            height_px,
            width_pt,
            height_pt,
            rgba: vec![0u8; width_px * height_px * 4],
        }
    }

    fn draw_dot_px(&mut self, cx: f64, cy: f64, diameter_px: f64, color: Rgba) {
        let rgba8 = color.to_premultiplied_rgba8();
        if rgba8[3] == 0 {
            return;
        }
        let radius = diameter_px * 0.5;
        let crisp_square = diameter_px < 2.5;

        let x0 = (cx - radius - 1.0).floor().max(0.0) as usize;
        let y0 = (cy - radius - 1.0).floor().max(0.0) as usize;
        let x1 = (cx + radius + 1.0).ceil().min(self.width_px as f64) as usize;
        let y1 = (cy + radius + 1.0).ceil().min(self.height_px as f64) as usize;

        for py in y0..y1 {
            for px in x0..x1 {
                let coverage = if crisp_square {
                    let dx = (px as f64 + 0.5 - cx).abs();
                    let dy = (py as f64 + 0.5 - cy).abs();
                    if dx <= radius && dy <= radius {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    let dx = px as f64 + 0.5 - cx;
                    let dy = py as f64 + 0.5 - cy;
                    let dist = (dx * dx + dy * dy).sqrt();
                    (radius + 0.5 - dist).clamp(0.0, 1.0)
                };

                if coverage <= 0.0 {
                    continue;
                }

                let idx = (py * self.width_px + px) * 4;
                let src_a = (color.a * coverage).clamp(0.0, 1.0);
                let src_r = color.r.clamp(0.0, 1.0) * src_a;
                let src_g = color.g.clamp(0.0, 1.0) * src_a;
                let src_b = color.b.clamp(0.0, 1.0) * src_a;

                let dst_r = self.rgba[idx] as f64 / 255.0;
                let dst_g = self.rgba[idx + 1] as f64 / 255.0;
                let dst_b = self.rgba[idx + 2] as f64 / 255.0;
                let dst_a = self.rgba[idx + 3] as f64 / 255.0;

                let inv = 1.0 - src_a;
                self.rgba[idx] = ((src_r + dst_r * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                self.rgba[idx + 1] = ((src_g + dst_g * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                self.rgba[idx + 2] = ((src_b + dst_b * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                self.rgba[idx + 3] = ((src_a + dst_a * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }

    /// Counts non-transparent pixels (used by bitmap unit tests).
    pub fn lit_pixel_count(&self) -> usize {
        self.rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0)
            .count()
    }
}

/// Renders a 5×7 `DotFont` string into a crisp Retina sRGB bitmap.
pub fn render_dot_text(
    text: &str,
    min_cols: usize,
    pitch: f64,
    scale: f64,
    lit: Rgba,
    unlit: Option<Rgba>,
) -> DotBitmap {
    let cols = DotFont::columns(text).max(min_cols).max(1);
    let width_pt = cols as f64 * pitch;
    let height_pt = DotFont::HEIGHT as f64 * pitch;
    let mut bmp = DotBitmap::blank(width_pt, height_pt, scale);
    let diam_px = DotFont::dot_diameter(pitch, scale) * scale.max(1.0);
    let pitch_px = pitch * scale.max(1.0);

    if let Some(bg_dot) = unlit {
        for r in 0..DotFont::HEIGHT {
            for c in 0..cols {
                let cx = (c as f64 + 0.5) * pitch_px;
                let cy = (r as f64 + 0.5) * pitch_px;
                bmp.draw_dot_px(cx, cy, diam_px, bg_dot);
            }
        }
    }

    for (char_idx, ch) in text.chars().enumerate() {
        let rows = DotFont::glyph(ch);
        let col_offset = char_idx * (DotFont::WIDTH + 1);
        for (r, &bits) in rows.iter().enumerate() {
            for c in 0..DotFont::WIDTH {
                if (bits & (1u8 << (DotFont::WIDTH - 1 - c))) != 0 {
                    let cx = ((col_offset + c) as f64 + 0.5) * pitch_px;
                    let cy = (r as f64 + 0.5) * pitch_px;
                    bmp.draw_dot_px(cx, cy, diam_px, lit);
                }
            }
        }
    }

    bmp
}

/// Renders Visk's `Dots.wave` brand emblem (`[3, 7, 5, 13, 9, 5, 3]` centered in `13×13`).
pub fn render_wave_emblem(pitch: f64, scale: f64, lit: Rgba, unlit: Option<Rgba>) -> DotBitmap {
    const BARS: [usize; 7] = [3, 7, 5, 13, 9, 5, 3];
    const GRID: usize = 13;

    let size_pt = GRID as f64 * pitch;
    let mut bmp = DotBitmap::blank(size_pt, size_pt, scale);
    let diam_px = DotFont::dot_diameter(pitch, scale) * scale.max(1.0);
    let pitch_px = pitch * scale.max(1.0);

    for (bar_idx, &h) in BARS.iter().enumerate() {
        let col = bar_idx * 2;
        let top = (GRID - h) / 2;
        for row in 0..GRID {
            let is_lit = row >= top && row < top + h;
            let color = if is_lit { Some(lit) } else { unlit };
            if let Some(c) = color {
                let cx = (col as f64 + 0.5) * pitch_px;
                let cy = (row as f64 + 0.5) * pitch_px;
                bmp.draw_dot_px(cx, cy, diam_px, c);
            }
        }
    }

    bmp
}

/// Renders Visk's `18×18pt` menu bar dot-wave icon (`[2, 5, 3, 6, 4]`).
pub fn render_status_bar_icon(scale: f64, bar_color: Rgba, led_dot: Option<Rgba>) -> DotBitmap {
    const BARS: [usize; 5] = [2, 5, 3, 6, 4];
    const SIZE_PT: f64 = 18.0;
    const ACROSS_PT: f64 = 3.3;
    const PITCH_PT: f64 = 2.3;
    const DIAM_PT: f64 = 1.9;

    let s = scale.max(1.0);
    let mut bmp = DotBitmap::blank(SIZE_PT, SIZE_PT, s);
    let total_w = (BARS.len() - 1) as f64 * ACROSS_PT;
    let start_x = (SIZE_PT - total_w) * 0.5;
    let center_y = SIZE_PT * 0.5;

    for (i, &count) in BARS.iter().enumerate() {
        let x_pt = start_x + i as f64 * ACROSS_PT;
        let total_h = (count.saturating_sub(1)) as f64 * PITCH_PT;
        let top_y = center_y - total_h * 0.5;
        for row in 0..count {
            let y_pt = top_y + row as f64 * PITCH_PT;
            bmp.draw_dot_px(x_pt * s, y_pt * s, DIAM_PT * s, bar_color);
        }
    }

    if let Some(led) = led_dot {
        bmp.draw_dot_px(15.2 * s, 3.0 * s, 3.6 * s, led);
    }

    bmp
}

/// Renders Visk's `DotBar` dot-matrix progress bar (e.g. `40×3` dots, `pitch=3pt`).
pub fn render_dot_progress_bar(
    cols: usize,
    rows: usize,
    progress: f32,
    pitch: f64,
    scale: f64,
    lit: Rgba,
    unlit: Rgba,
) -> DotBitmap {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let width_pt = cols as f64 * pitch;
    let height_pt = rows as f64 * pitch;
    let mut bmp = DotBitmap::blank(width_pt, height_pt, scale);
    let diam_px = DotFont::dot_diameter(pitch, scale) * scale.max(1.0);
    let pitch_px = pitch * scale.max(1.0);
    let filled_cols = ((progress.clamp(0.0, 1.0) as f64) * cols as f64).round() as usize;

    for c in 0..cols {
        let color = if c < filled_cols { lit } else { unlit };
        for r in 0..rows {
            let cx = (c as f64 + 0.5) * pitch_px;
            let cy = (r as f64 + 0.5) * pitch_px;
            bmp.draw_dot_px(cx, cy, diam_px, color);
        }
    }

    bmp
}

/// Pure geometry helper for `DotSwitch` (`36×20pt` capsule track, `16×16pt` knob).
pub const DOT_SWITCH_W: f64 = 36.0;
pub const DOT_SWITCH_H: f64 = 20.0;
pub const DOT_SWITCH_KNOB: f64 = 16.0;

pub const fn dot_switch_knob_x(is_on: bool) -> f64 {
    if is_on {
        DOT_SWITCH_W - DOT_SWITCH_KNOB - 2.0 // 18.0
    } else {
        2.0
    }
}

#[cfg(target_os = "macos")]
pub(crate) mod cocoa {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::path::Path;
    use std::ptr;
    use std::rc::Rc;

    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::{
        AnyThread, DeclaredClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel,
    };
    use objc2_app_kit::{
        NSAppearance, NSAppearanceNameAqua, NSAppearanceNameDarkAqua, NSBitmapImageFileType,
        NSBitmapImageRep, NSButton, NSButtonType, NSColor, NSEvent, NSFont, NSFontWeight,
        NSFontWeightMedium, NSFontWeightRegular, NSFontWeightSemibold, NSImage,
        NSImageSymbolConfiguration, NSImageView, NSTextAlignment, NSTextField, NSView,
    };
    use objc2_core_foundation::{CFData, CFRetained, CGPoint, CGRect, CGSize};
    use objc2_core_graphics::{
        CGBitmapInfo, CGColor, CGColorRenderingIntent, CGColorSpace, CGDataProvider, CGImage,
        CGImageAlphaInfo, CGPath,
    };
    use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSObject, NSRect, NSSize, NSString};
    use objc2_quartz_core::{
        CALayer, CAShapeLayer, CASpringAnimation, CATransaction, kCACornerCurveCircular,
        kCACornerCurveContinuous,
    };

    impl Rgba {
        pub(crate) fn to_ns_color(self) -> Retained<NSColor> {
            NSColor::colorWithSRGBRed_green_blue_alpha(self.r, self.g, self.b, self.a)
        }

        pub(crate) fn to_cg_color(self) -> Retained<CGColor> {
            self.to_ns_color().CGColor()
        }
    }

    impl DotBitmap {
        pub(crate) fn to_cg_image(&self) -> Option<CFRetained<CGImage>> {
            let cf_data = CFData::from_bytes(&self.rgba);
            let provider = CGDataProvider::with_cf_data(Some(&cf_data))?;
            let space = CGColorSpace::new_device_rgb()?;
            let bitmap_info = CGBitmapInfo(CGImageAlphaInfo::PremultipliedLast.0);
            unsafe {
                CGImage::new(
                    self.width_px,
                    self.height_px,
                    8,
                    32,
                    self.width_px * 4,
                    Some(&space),
                    bitmap_info,
                    Some(&provider),
                    ptr::null(),
                    false,
                    CGColorRenderingIntent::RenderingIntentDefault,
                )
            }
        }

        pub(crate) fn to_ns_image(&self, template: bool) -> Option<Retained<NSImage>> {
            let cg = self.to_cg_image()?;
            let img = NSImage::initWithCGImage_size(
                NSImage::alloc(),
                &cg,
                NSSize::new(self.width_pt, self.height_pt),
            );
            img.setTemplate(template);
            Some(img)
        }
    }

    /// Resolves `NSAppearanceNameDarkAqua` or `NSAppearanceNameAqua`.
    pub(crate) fn appearance_for(dark_mode: bool) -> Option<Retained<NSAppearance>> {
        let name = unsafe {
            if dark_mode {
                NSAppearanceNameDarkAqua
            } else {
                NSAppearanceNameAqua
            }
        };
        NSAppearance::appearanceNamed(name)
    }

    /// Top-down (`isFlipped = true`) `NSView` so every AppKit layout coordinate is top-left.
    pub(crate) struct FlippedViewIvars;

    define_class!(
        #[unsafe(super(NSView))]
        #[thread_kind = MainThreadOnly]
        #[name = "ViskFlippedView"]
        #[ivars = FlippedViewIvars]
        pub(crate) struct FlippedView;

        impl FlippedView {
            #[unsafe(method(isFlipped))]
            fn is_flipped(&self) -> bool {
                true
            }
        }
    );

    impl FlippedView {
        pub(crate) fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
            let this = mtm.alloc::<Self>().set_ivars(FlippedViewIvars);
            let view: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
            view.setWantsLayer(true);
            view
        }
    }

    type SwitchCallback = Box<dyn Fn(bool)>;

    /// Custom CoreAnimation-backed capsule toggle switch (`36×20pt`, glowing LED track, spring knob).
    pub(crate) struct DotSwitchIvars {
        is_on: Cell<bool>,
        palette: Cell<ThemePalette>,
        track_layer: RefCell<Option<Retained<CALayer>>>,
        knob_layer: RefCell<Option<Retained<CALayer>>>,
        on_toggle: RefCell<Option<SwitchCallback>>,
    }

    define_class!(
        #[unsafe(super(NSView))]
        #[thread_kind = MainThreadOnly]
        #[name = "ViskDotSwitch"]
        #[ivars = DotSwitchIvars]
        pub(crate) struct DotSwitch;

        impl DotSwitch {
            #[unsafe(method(isFlipped))]
            fn is_flipped(&self) -> bool {
                true
            }

            #[unsafe(method(mouseUp:))]
            fn mouse_up(&self, _event: &NSEvent) {
                let next = !self.ivars().is_on.get();
                self.ivars().is_on.set(next);
                self.apply_visual_state(true);
                if let Some(ref cb) = *self.ivars().on_toggle.borrow() {
                    cb(next);
                }
            }
        }
    );

    impl DotSwitch {
        pub(crate) fn new(
            mtm: MainThreadMarker,
            x: f64,
            y: f64,
            initial: bool,
            palette: ThemePalette,
            on_toggle: impl Fn(bool) + 'static,
        ) -> Retained<Self> {
            let this = mtm.alloc::<Self>().set_ivars(DotSwitchIvars {
                is_on: Cell::new(initial),
                palette: Cell::new(palette),
                track_layer: RefCell::new(None),
                knob_layer: RefCell::new(None),
                on_toggle: RefCell::new(Some(Box::new(on_toggle))),
            });
            let frame = NSRect::new(CGPoint::new(x, y), CGSize::new(DOT_SWITCH_W, DOT_SWITCH_H));
            let view: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
            view.setWantsLayer(true);

            if let Some(root) = view.layer() {
                root.setMasksToBounds(false);

                let track = CALayer::layer();
                track.setFrame(CGRect::new(
                    CGPoint::new(0.0, 0.0),
                    CGSize::new(DOT_SWITCH_W, DOT_SWITCH_H),
                ));
                track.setCornerRadius(DOT_SWITCH_H * 0.5);
                track.setCornerCurve(unsafe { kCACornerCurveContinuous });
                track.setBorderWidth(1.0);
                root.addSublayer(&track);

                let knob = CALayer::layer();
                knob.setFrame(CGRect::new(
                    CGPoint::new(dot_switch_knob_x(initial), 2.0),
                    CGSize::new(DOT_SWITCH_KNOB, DOT_SWITCH_KNOB),
                ));
                knob.setCornerRadius(DOT_SWITCH_KNOB * 0.5);
                let shadow_col = Rgba::hex(0x000000).to_cg_color();
                knob.setShadowColor(Some(&shadow_col));
                knob.setShadowOpacity(0.28);
                knob.setShadowRadius(2.0);
                knob.setShadowOffset(CGSize::new(0.0, -1.0));
                track.addSublayer(&knob);

                *view.ivars().track_layer.borrow_mut() = Some(track);
                *view.ivars().knob_layer.borrow_mut() = Some(knob);
            }

            view.apply_visual_state(false);
            view
        }

        pub(crate) fn is_on(&self) -> bool {
            self.ivars().is_on.get()
        }

        fn apply_visual_state(&self, animate: bool) {
            let on = self.ivars().is_on.get();
            let palette = self.ivars().palette.get();
            let target_x = dot_switch_knob_x(on);

            if let Some(ref track) = *self.ivars().track_layer.borrow() {
                CATransaction::begin();
                CATransaction::setDisableActions(!animate);
                if animate {
                    CATransaction::setAnimationDuration(0.18);
                }
                if on {
                    let acc = palette.accent.to_cg_color();
                    let border = palette.accent.with_alpha(0.90).to_cg_color();
                    track.setBackgroundColor(Some(&acc));
                    track.setBorderColor(Some(&border));
                    track.setShadowColor(Some(&acc));
                    track.setShadowOpacity(0.45);
                    track.setShadowRadius(4.5);
                    track.setShadowOffset(CGSize::new(0.0, 0.0));
                } else {
                    let off = palette.switch_off_track.to_cg_color();
                    let border = palette.border_field.to_cg_color();
                    track.setBackgroundColor(Some(&off));
                    track.setBorderColor(Some(&border));
                    track.setShadowOpacity(0.0);
                }
                CATransaction::commit();
            }

            if let Some(ref knob) = *self.ivars().knob_layer.borrow() {
                let old_pos_x = knob.position().x;
                let new_pos_x = target_x + DOT_SWITCH_KNOB * 0.5;
                let knob_color = if on {
                    palette.fg_on_accent
                } else {
                    Rgba::hex(0xF4F5F7)
                };

                CATransaction::begin();
                CATransaction::setDisableActions(true);
                knob.setFrame(CGRect::new(
                    CGPoint::new(target_x, 2.0),
                    CGSize::new(DOT_SWITCH_KNOB, DOT_SWITCH_KNOB),
                ));
                let kcg = knob_color.to_cg_color();
                knob.setBackgroundColor(Some(&kcg));
                CATransaction::commit();

                if animate {
                    let key = NSString::from_str("position.x");
                    let spring = CASpringAnimation::animationWithKeyPath(Some(&key));
                    spring.setMass(1.0);
                    spring.setStiffness(620.0);
                    spring.setDamping(34.0);
                    let from_v = NSNumber::new_f64(old_pos_x);
                    let to_v = NSNumber::new_f64(new_pos_x);
                    unsafe {
                        let _: () = msg_send![&*spring, setFromValue: &*from_v];
                        let _: () = msg_send![&*spring, setToValue: &*to_v];
                        let dur: f64 = msg_send![&*spring, settlingDuration];
                        let _: () = msg_send![&*spring, setDuration: dur];
                    }
                    knob.addAnimation_forKey(&spring, Some(&key));
                }
            }
        }
    }

    type ActionHandler = Rc<dyn Fn(&AnyObject)>;

    /// Reusable Objective-C target dispatching control/menu actions by `tag()` to Rust closures.
    pub(crate) struct SafeActionIvars {
        handlers: RefCell<HashMap<isize, ActionHandler>>,
        next_tag: RefCell<isize>,
    }

    define_class!(
        #[unsafe(super(NSObject))]
        #[thread_kind = MainThreadOnly]
        #[name = "ViskSafeActionTarget"]
        #[ivars = SafeActionIvars]
        pub(crate) struct SafeActionTarget;

        impl SafeActionTarget {
            #[unsafe(method(onAction:))]
            fn on_action(&self, sender: &AnyObject) {
                let tag: isize = unsafe { msg_send![sender, tag] };
                let cb = self.ivars().handlers.borrow().get(&tag).cloned();
                if let Some(cb) = cb {
                    cb(sender);
                }
            }
        }
    );

    impl SafeActionTarget {
        pub(crate) fn new(mtm: MainThreadMarker) -> Retained<Self> {
            let this = mtm.alloc::<Self>().set_ivars(SafeActionIvars {
                handlers: RefCell::new(HashMap::new()),
                next_tag: RefCell::new(1),
            });
            unsafe { msg_send![super(this), init] }
        }

        pub(crate) fn clear(&self) {
            self.ivars().handlers.borrow_mut().clear();
            *self.ivars().next_tag.borrow_mut() = 1;
        }

        pub(crate) fn register<F>(&self, f: F) -> isize
        where
            F: Fn(&AnyObject) + 'static,
        {
            let mut next = self.ivars().next_tag.borrow_mut();
            let tag = *next;
            *next += 1;
            self.ivars()
                .handlers
                .borrow_mut()
                .insert(tag, Rc::new(f));
            tag
        }

        pub(crate) fn wire_control(&self, control: &AnyObject, tag: isize) {
            unsafe {
                let _: () = msg_send![control, setTag: tag];
                let _: () = msg_send![control, setTarget: self];
                let _: () = msg_send![control, setAction: sel!(onAction:)];
            }
        }
    }

    /// Styles an `NSView`'s backing `CALayer` with continuous squircle corners, matte fill, and hairline border.
    pub(crate) fn style_layer(
        view: &NSView,
        bg: Option<Rgba>,
        radius: f64,
        border_width: f64,
        border_color: Option<Rgba>,
    ) {
        view.setWantsLayer(true);
        if let Some(layer) = view.layer() {
            layer.setCornerRadius(radius);
            if radius > 0.0 {
                layer.setCornerCurve(unsafe { kCACornerCurveContinuous });
            }
            layer.setMasksToBounds(radius > 0.0);
            if let Some(c) = bg {
                let cg = c.to_cg_color();
                layer.setBackgroundColor(Some(&cg));
            } else {
                layer.setBackgroundColor(None);
            }
            layer.setBorderWidth(border_width);
            if let Some(bc) = border_color {
                let cg = bc.to_cg_color();
                layer.setBorderColor(Some(&cg));
            } else {
                layer.setBorderColor(None);
            }
        }
    }

    /// Styles an `NSView`'s backing `CALayer` as a pure geometric circle (`kCACornerCurveCircular`).
    pub(crate) fn style_circle_layer(
        view: &NSView,
        bg: Option<Rgba>,
        radius: f64,
        border_width: f64,
        border_color: Option<Rgba>,
    ) {
        view.setWantsLayer(true);
        if let Some(layer) = view.layer() {
            layer.setCornerRadius(radius);
            layer.setCornerCurve(unsafe { kCACornerCurveCircular });
            layer.setMasksToBounds(true);
            if let Some(c) = bg {
                let cg = c.to_cg_color();
                layer.setBackgroundColor(Some(&cg));
            } else {
                layer.setBackgroundColor(None);
            }
            layer.setBorderWidth(border_width);
            if let Some(bc) = border_color {
                let cg = bc.to_cg_color();
                layer.setBorderColor(Some(&cg));
            } else {
                layer.setBorderColor(None);
            }
        }
    }

    /// Applies Visk's physical LED bloom shadow (`radius: 4.5, opacity: 0.72, offset: (0,0)`).
    pub(crate) fn apply_led_glow(layer: &CALayer, color: Rgba, radius: f64, opacity: f32) {
        let cg = color.to_cg_color();
        layer.setMasksToBounds(false);
        layer.setShadowColor(Some(&cg));
        layer.setShadowRadius(radius);
        layer.setShadowOpacity(opacity);
        layer.setShadowOffset(CGSize::new(0.0, 0.0));
    }

    /// Adds a crisp dashed continuous rounded border (`CAShapeLayer`) for the Recordings dropzone.
    pub(crate) fn add_dashed_border(
        view: &NSView,
        radius: f64,
        color: Rgba,
        line_width: f64,
    ) {
        view.setWantsLayer(true);
        let Some(layer) = view.layer() else {
            return;
        };
        let bounds = view.bounds();
        let inset_rect = CGRect::new(
            CGPoint::new(1.5, 1.5),
            CGSize::new(
                (bounds.size.width - 3.0).max(2.0),
                (bounds.size.height - 3.0).max(2.0),
            ),
        );
        let shape = CAShapeLayer::layer();
        shape.setFrame(bounds);
        let path = unsafe { CGPath::with_rounded_rect(inset_rect, radius, radius, ptr::null()) };
        shape.setPath(Some(&path));
        shape.setFillColor(None);
        let stroke = color.to_cg_color();
        shape.setStrokeColor(Some(&stroke));
        shape.setLineWidth(line_width);
        let dash = NSArray::from_retained_slice(&[NSNumber::new_f64(6.0), NSNumber::new_f64(4.0)]);
        shape.setLineDashPattern(Some(&dash));
        layer.addSublayer(&shape);
    }

    pub(crate) fn font_regular(size: f64) -> Retained<NSFont> {
        unsafe { NSFont::systemFontOfSize_weight(size, NSFontWeightRegular) }
    }

    pub(crate) fn font_medium(size: f64) -> Retained<NSFont> {
        unsafe { NSFont::systemFontOfSize_weight(size, NSFontWeightMedium) }
    }

    pub(crate) fn font_semibold(size: f64) -> Retained<NSFont> {
        unsafe { NSFont::systemFontOfSize_weight(size, NSFontWeightSemibold) }
    }

    pub(crate) fn font_mono(size: f64) -> Retained<NSFont> {
        unsafe { NSFont::monospacedSystemFontOfSize_weight(size, NSFontWeightMedium) }
    }

    pub(crate) fn font_mono_semibold(size: f64) -> Retained<NSFont> {
        unsafe { NSFont::monospacedSystemFontOfSize_weight(size, NSFontWeightSemibold) }
    }

    /// Creates a crisp tinted macOS SF Symbol `NSImageView`.
    pub(crate) fn make_sf_symbol_view(
        mtm: MainThreadMarker,
        frame: NSRect,
        symbol_name: &str,
        point_size: f64,
        weight: NSFontWeight,
        tint: Rgba,
    ) -> Retained<NSImageView> {
        let iv = NSImageView::initWithFrame(mtm.alloc(), frame);
        if let Some(base) = NSImage::imageWithSystemSymbolName_accessibilityDescription(
            &NSString::from_str(symbol_name),
            None,
        ) {
            let cfg = NSImageSymbolConfiguration::configurationWithPointSize_weight(
                point_size, weight,
            );
            let styled = base.imageWithSymbolConfiguration(&cfg).unwrap_or(base);
            iv.setImage(Some(&styled));
            let ns_tint = tint.to_ns_color();
            iv.setContentTintColor(Some(&ns_tint));
        }
        iv
    }

    pub(crate) fn make_label(
        mtm: MainThreadMarker,
        frame: NSRect,
        text: &str,
        font: &NSFont,
        color: Rgba,
    ) -> Retained<NSTextField> {
        let tf = NSTextField::initWithFrame(mtm.alloc(), frame);
        tf.setEditable(false);
        tf.setSelectable(false);
        tf.setBordered(false);
        tf.setBezeled(false);
        tf.setDrawsBackground(false);
        tf.setFont(Some(font));
        let ns_col = color.to_ns_color();
        tf.setTextColor(Some(&ns_col));
        tf.setStringValue(&NSString::from_str(text));
        tf.setMaximumNumberOfLines(1);
        unsafe {
            let _: () = msg_send![&*tf, setLineBreakMode: 4usize]; // NSLineBreakByTruncatingTail
        }
        tf
    }

    pub(crate) fn make_wrapping_label(
        mtm: MainThreadMarker,
        frame: NSRect,
        text: &str,
        font: &NSFont,
        color: Rgba,
        max_lines: isize,
    ) -> Retained<NSTextField> {
        let tf = make_label(mtm, frame, text, font, color);
        tf.setMaximumNumberOfLines(max_lines);
        unsafe {
            let _: () = msg_send![&*tf, setUsesSingleLineMode: false];
            let _: () = msg_send![&*tf, setLineBreakMode: 0usize]; // NSLineBreakByWordWrapping
            let cell: *mut AnyObject = msg_send![&*tf, cell];
            if !cell.is_null() {
                let _: () = msg_send![cell, setWraps: true];
                let _: () = msg_send![cell, setScrollable: false];
                let _: () = msg_send![cell, setTruncatesLastVisibleLine: true];
            }
        }
        tf
    }

    /// Creates a Spotlight-grade padded obsidian input field (`12pt` horizontal padding,
    /// centered vertically inside a continuous `9pt` squircle well).
    pub(crate) fn make_padded_input_field(
        mtm: MainThreadMarker,
        frame: NSRect,
        placeholder: &str,
        initial: &str,
        palette: &ThemePalette,
        focused_border: bool,
    ) -> (Retained<FlippedView>, Retained<NSTextField>) {
        let box_view = FlippedView::new(mtm, frame);
        let border = if focused_border {
            palette.accent.with_alpha(0.85)
        } else {
            palette.border_field
        };
        style_layer(&box_view, Some(palette.bg_well), 9.0, 1.0, Some(border));

        let inner_h = 20.0_f64.min(frame.size.height - 4.0);
        let inner_y = ((frame.size.height - inner_h) * 0.5).max(2.0);
        let tf = NSTextField::initWithFrame(
            mtm.alloc(),
            NSRect::new(
                CGPoint::new(12.0, inner_y),
                CGSize::new((frame.size.width - 24.0).max(20.0), inner_h),
            ),
        );
        tf.setEditable(true);
        tf.setSelectable(true);
        tf.setBordered(false);
        tf.setBezeled(false);
        tf.setDrawsBackground(false);
        unsafe {
            let _: () = msg_send![&*tf, setFocusRingType: 1usize]; // NSFocusRingTypeNone
        }
        let fg = palette.fg_text.to_ns_color();
        tf.setTextColor(Some(&fg));
        tf.setFont(Some(&font_regular(13.0)));
        tf.setPlaceholderString(Some(&NSString::from_str(placeholder)));
        tf.setStringValue(&NSString::from_str(initial));
        box_view.addSubview(&tf);
        (box_view, tf)
    }

    /// Elevated Bento `CardView` (`#1E1F23`, `16pt` continuous squircle, `1pt` luminous hairline).
    pub(crate) fn make_card_view(
        mtm: MainThreadMarker,
        frame: NSRect,
        palette: &ThemePalette,
    ) -> Retained<FlippedView> {
        let card = FlippedView::new(mtm, frame);
        style_layer(
            &card,
            Some(palette.bg_card_top),
            16.0,
            1.0,
            Some(palette.border_card),
        );
        card
    }

    /// Compact pill badge (`18pt` continuous pill, subtle tinted fill + crisp 10pt label).
    pub(crate) fn make_badge_pill(
        mtm: MainThreadMarker,
        x: f64,
        y: f64,
        text: &str,
        bg: Rgba,
        fg: Rgba,
        mono: bool,
    ) -> (Retained<FlippedView>, f64) {
        let width = ((text.chars().count() as f64) * 6.2 + 16.0).max(36.0);
        let pill = FlippedView::new(
            mtm,
            NSRect::new(CGPoint::new(x, y), CGSize::new(width, 18.0)),
        );
        style_layer(&pill, Some(bg), 9.0, 1.0, Some(fg.with_alpha(0.18)));
        let f = if mono {
            font_mono(10.0)
        } else {
            font_semibold(10.0)
        };
        let lbl = make_label(
            mtm,
            NSRect::new(CGPoint::new(0.0, 2.0), CGSize::new(width, 14.0)),
            text,
            &f,
            fg,
        );
        lbl.setAlignment(NSTextAlignment::Center);
        pill.addSubview(&lbl);
        (pill, width)
    }

    /// Creates Visk's `10×10pt` glowing hardware status lamp (`radius 4.5, opacity 0.72` LED bloom).
    pub(crate) fn make_status_lamp(
        mtm: MainThreadMarker,
        x: f64,
        y: f64,
        color: Rgba,
        glow: bool,
    ) -> Retained<NSView> {
        let v = NSView::initWithFrame(
            mtm.alloc(),
            NSRect::new(CGPoint::new(x, y), CGSize::new(10.0, 10.0)),
        );
        v.setWantsLayer(true);
        if let Some(layer) = v.layer() {
            layer.setMasksToBounds(false);
            let dot = CALayer::layer();
            dot.setFrame(CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(10.0, 10.0)));
            dot.setCornerRadius(5.0);
            let cg = color.to_cg_color();
            dot.setBackgroundColor(Some(&cg));
            if glow {
                apply_led_glow(&dot, color, 4.5, 0.72);
            }
            layer.addSublayer(&dot);
        }
        v
    }

    /// Creates a crisp `DotBitmap` rendered inside an `NSImageView` with optional physical LED bloom.
    pub(crate) fn make_dot_image_view(
        mtm: MainThreadMarker,
        x: f64,
        y: f64,
        bitmap: &DotBitmap,
    ) -> Retained<NSImageView> {
        let iv = NSImageView::initWithFrame(
            mtm.alloc(),
            NSRect::new(
                CGPoint::new(x, y),
                CGSize::new(bitmap.width_pt, bitmap.height_pt),
            ),
        );
        if let Some(img) = bitmap.to_ns_image(false) {
            iv.setImage(Some(&img));
        }
        iv
    }

    /// Creates a glowing LED `DotBitmap` `NSImageView` (`shadowRadius 4.5, shadowOpacity 0.72`).
    pub(crate) fn make_glowing_dot_image_view(
        mtm: MainThreadMarker,
        x: f64,
        y: f64,
        bitmap: &DotBitmap,
        glow_color: Rgba,
    ) -> Retained<NSImageView> {
        let iv = make_dot_image_view(mtm, x, y, bitmap);
        iv.setWantsLayer(true);
        if let Some(layer) = iv.layer() {
            apply_led_glow(&layer, glow_color, 4.5, 0.72);
        }
        iv
    }

    /// Tactile Accent LED `PillButton` (full continuous capsule, bold `#101113` ink, subtle LED bloom).
    pub(crate) fn make_pill_button(
        mtm: MainThreadMarker,
        frame: NSRect,
        title: &str,
        palette: &ThemePalette,
        target: &SafeActionTarget,
        on_click: impl Fn(&AnyObject) + 'static,
    ) -> Retained<NSButton> {
        let btn = NSButton::initWithFrame(mtm.alloc(), frame);
        btn.setBordered(false);
        btn.setButtonType(NSButtonType::MomentaryPushIn);
        btn.setTitle(&NSString::from_str(title));
        btn.setFont(Some(&font_semibold(12.0)));
        btn.setAlignment(NSTextAlignment::Center);
        style_button_title(&btn, title, &font_semibold(12.0), palette.fg_on_accent);
        style_layer(&btn, Some(palette.accent), frame.size.height * 0.5, 0.0, None);
        if let Some(layer) = btn.layer() {
            apply_led_glow(&layer, palette.accent, 4.0, 0.32);
        }
        let tag = target.register(on_click);
        target.wire_control(&btn, tag);
        btn
    }

    /// Matte `#26282D` continuous pill/squircle secondary button with luminous hairline rim.
    pub(crate) fn make_quiet_button(
        mtm: MainThreadMarker,
        frame: NSRect,
        title: &str,
        palette: &ThemePalette,
        target: &SafeActionTarget,
        on_click: impl Fn(&AnyObject) + 'static,
    ) -> Retained<NSButton> {
        let btn = NSButton::initWithFrame(mtm.alloc(), frame);
        btn.setBordered(false);
        btn.setButtonType(NSButtonType::MomentaryPushIn);
        btn.setTitle(&NSString::from_str(title));
        btn.setFont(Some(&font_medium(12.0)));
        btn.setAlignment(NSTextAlignment::Center);
        style_button_title(&btn, title, &font_medium(12.0), palette.fg_label);
        style_layer(
            &btn,
            Some(palette.bg_button),
            frame.size.height * 0.5,
            1.0,
            Some(palette.border_card),
        );
        let tag = target.register(on_click);
        target.wire_control(&btn, tag);
        btn
    }

    /// Builds a clean Settings row pairing label + optional subtitle on the left with a custom `DotSwitch` on the right.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_dot_switch_row(
        mtm: MainThreadMarker,
        parent: &FlippedView,
        y: f64,
        width: f64,
        title: &str,
        subtitle: Option<&str>,
        checked: bool,
        palette: &ThemePalette,
        on_toggle: impl Fn(bool) + 'static,
    ) -> Retained<DotSwitch> {
        let title_y = if subtitle.is_some() { y + 9.0 } else { y + 14.0 };
        let lbl = make_label(
            mtm,
            NSRect::new(CGPoint::new(16.0, title_y), CGSize::new(width - 78.0, 18.0)),
            title,
            &font_medium(13.0),
            palette.fg_text,
        );
        parent.addSubview(&lbl);

        if let Some(sub) = subtitle {
            let sub_lbl = make_label(
                mtm,
                NSRect::new(CGPoint::new(16.0, y + 28.0), CGSize::new(width - 78.0, 15.0)),
                sub,
                &font_regular(11.0),
                palette.fg_tertiary,
            );
            parent.addSubview(&sub_lbl);
        }

        let sw_y = if subtitle.is_some() { y + 16.0 } else { y + 13.0 };
        let sw = DotSwitch::new(
            mtm,
            width - DOT_SWITCH_W - 16.0,
            sw_y,
            checked,
            *palette,
            on_toggle,
        );
        parent.addSubview(&sw);
        sw
    }

    /// Applies explicit foreground color + font to an unbordered `NSButton` via `NSAttributedString`.
    pub(crate) fn style_button_title(
        btn: &NSButton,
        title: &str,
        font: &NSFont,
        color: Rgba,
    ) {
        use objc2_app_kit::{NSFontAttributeName, NSForegroundColorAttributeName};

        let ns_title = NSString::from_str(title);
        let ns_color = color.to_ns_color();
        let keys: [&NSString; 2] = unsafe { [NSFontAttributeName, NSForegroundColorAttributeName] };
        let vals: [&AnyObject; 2] = [font, &ns_color];
        let attrs = NSDictionary::from_slices(&keys, &vals);
        let attributed = unsafe {
            objc2_foundation::NSAttributedString::initWithString_attributes(
                objc2_foundation::NSAttributedString::alloc(),
                &ns_title,
                Some(&attrs),
            )
        };
        unsafe {
            let _: () = msg_send![btn, setAttributedTitle: &*attributed];
        }
    }

    /// Adds a 1pt structural hairline divider inside a parent view.
    pub(crate) fn add_hairline(
        mtm: MainThreadMarker,
        parent: &NSView,
        frame: NSRect,
        color: Rgba,
    ) {
        let line = NSView::initWithFrame(mtm.alloc(), frame);
        style_layer(&line, Some(color), 0.0, 0.0, None);
        parent.addSubview(&line);
    }

    /// Captures a layer-backed non-flipped `NSView` (including all raw `CALayer` sublayers,
    /// LED dot matrices, glow shadows, and subview backing layers) at 2× Retina resolution.
    pub(crate) fn capture_layer_to_png(view: &NSView, path: &Path) -> bool {
        use core_graphics::color_space::CGColorSpace as CgSpace;
        use core_graphics::context::CGContext;

        let bounds = view.bounds();
        if bounds.size.width <= 0.0 || bounds.size.height <= 0.0 {
            return false;
        }
        view.displayIfNeeded();
        let Some(layer) = view.layer() else {
            return capture_view_to_png(view, path);
        };

        let scale = 2.0_f64;
        let width_px = (bounds.size.width * scale).ceil().max(1.0) as usize;
        let height_px = (bounds.size.height * scale).ceil().max(1.0) as usize;
        let bytes_per_row = width_px * 4;
        let mut pixels = vec![0u8; bytes_per_row * height_px];

        let space = CgSpace::create_device_rgb();
        // kCGImageAlphaPremultipliedLast (1) | kCGBitmapByteOrder32Big (4 << 12) = 1
        let bitmap_info = CGImageAlphaInfo::PremultipliedLast.0;
        let cg_ctx = CGContext::create_bitmap_context(
            Some(pixels.as_mut_ptr() as *mut std::ffi::c_void),
            width_px,
            height_px,
            8,
            bytes_per_row,
            &space,
            bitmap_info,
        );
        cg_ctx.scale(scale, scale);

        unsafe {
            let raw_ctx: *mut std::ffi::c_void = foreign_types_ptr(&cg_ctx).cast();
            let _: () = msg_send![&*layer, renderInContext: raw_ctx];
        }

        let bmp = DotBitmap {
            width_px,
            height_px,
            width_pt: bounds.size.width,
            height_pt: bounds.size.height,
            rgba: pixels,
        };
        let Some(cg_img) = bmp.to_cg_image() else {
            return false;
        };
        let rep = NSBitmapImageRep::initWithCGImage(NSBitmapImageRep::alloc(), &cg_img);
        let props = NSDictionary::new();
        let Some(png_data) =
            (unsafe { rep.representationUsingType_properties(NSBitmapImageFileType::PNG, &props) })
        else {
            return false;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path, png_data.to_vec()).is_ok()
    }

    fn foreign_types_ptr(ctx: &core_graphics::context::CGContext) -> core_graphics::sys::CGContextRef {
        use core_graphics::context::CGContextRef as CgRef;
        // `core_graphics::context::CGContext` derefs to `CGContextRef` (transparent ForeignTypeRef).
        let r: &CgRef = ctx;
        (r as *const CgRef) as core_graphics::sys::CGContextRef
    }

    /// Captures any AppKit/CoreAnimation `NSView` directly to a Retina PNG file on disk
    /// without requiring macOS Screen Recording permission.
    pub(crate) fn capture_view_to_png(view: &NSView, path: &Path) -> bool {
        let bounds = view.bounds();
        if bounds.size.width <= 0.0 || bounds.size.height <= 0.0 {
            return false;
        }
        let Some(rep) = view.bitmapImageRepForCachingDisplayInRect(bounds) else {
            return false;
        };
        view.cacheDisplayInRect_toBitmapImageRep(bounds, &rep);
        let props = NSDictionary::new();
        let Some(png_data) =
            (unsafe { rep.representationUsingType_properties(NSBitmapImageFileType::PNG, &props) })
        else {
            return false;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path, png_data.to_vec()).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theme_palette_matches_visk_matte_obsidian_and_paper_light_tokens() {
        let dark = ThemePalette::new(AccentColor::Amber, true);
        assert_eq!(dark.bg_well, Rgba::hex(0x101113));
        assert_eq!(dark.bg_card, Rgba::hex(0x16171A));
        assert_eq!(dark.bg_card_top, Rgba::hex(0x1E1F23));
        assert_eq!(dark.bg_button, Rgba::hex(0x26282D));
        assert_eq!(dark.fg_text, Rgba::hex(0xF4F5F7));
        assert_eq!(dark.accent, Rgba::hex(0xFFB02E));

        let coral_dark = ThemePalette::new(AccentColor::Coral, true);
        assert_eq!(coral_dark.accent, Rgba::hex(0xFF5E45));

        let light = ThemePalette::new(AccentColor::Paper, false);
        assert_eq!(light.bg_card, Rgba::hex(0xF5F6F9));
        assert_eq!(light.bg_card_top, Rgba::hex(0xFFFFFF));
        assert_eq!(light.bg_pill, Rgba::hex_alpha(0x141518, 0.94));
        assert_eq!(light.accent, Rgba::hex(0x232427));
        assert_eq!(light.fg_on_accent, Rgba::hex(0xF2F3F5));
    }

    #[test]
    fn dot_switch_geometry_positions_knob_crisply_inside_36x20_capsule() {
        assert_eq!(DOT_SWITCH_W, 36.0);
        assert_eq!(DOT_SWITCH_H, 20.0);
        assert_eq!(DOT_SWITCH_KNOB, 16.0);
        assert_eq!(dot_switch_knob_x(false), 2.0);
        assert_eq!(dot_switch_knob_x(true), 18.0);
    }

    #[test]
    fn dot_font_glyphs_include_visk_wordmark_and_danish_ae_oe_aa() {
        assert_eq!(
            DotFont::glyph('Æ'),
            [0x0D, 0x12, 0x12, 0x1F, 0x12, 0x12, 0x13]
        );
        assert_eq!(
            DotFont::glyph('æ'),
            [0x0D, 0x12, 0x12, 0x1F, 0x12, 0x12, 0x13]
        );
        assert_eq!(
            DotFont::glyph('Ø'),
            [0x0E, 0x13, 0x15, 0x15, 0x19, 0x11, 0x0E]
        );
        assert_eq!(
            DotFont::glyph('ø'),
            [0x0E, 0x13, 0x15, 0x15, 0x19, 0x11, 0x0E]
        );
        assert_eq!(
            DotFont::glyph('Å'),
            [0x04, 0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11]
        );
        assert_eq!(
            DotFont::glyph('å'),
            [0x04, 0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11]
        );

        assert_eq!(DotFont::columns(""), 0);
        assert_eq!(DotFont::columns("VISK"), 23);
        assert_eq!(DotFont::columns("HOLD FN"), 41);
        assert_eq!(DotFont::columns("ÆØÅ"), 17);

        assert!((DotFont::dot_diameter(2.0, 2.0) - 1.5).abs() < 1e-6);
        assert!((DotFont::dot_diameter(3.0, 2.0) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn dot_bitmap_rasterizers_produce_valid_premultiplied_srgb_buffers() {
        let amber = Rgba::hex(0xFFB02E);
        let unlit = Rgba::hex_alpha(0xFFFFFF, 0.08);

        let text_bmp = render_dot_text("VISK ÆØÅ 140 MS", 0, 2.0, 2.0, amber, Some(unlit));
        assert_eq!(
            text_bmp.rgba.len(),
            text_bmp.width_px * text_bmp.height_px * 4
        );
        assert!(text_bmp.lit_pixel_count() > 120);

        let wave_bmp = render_wave_emblem(3.0, 2.0, amber, Some(unlit));
        assert_eq!(wave_bmp.width_pt, 39.0);
        assert_eq!(wave_bmp.height_pt, 39.0);
        assert!(wave_bmp.lit_pixel_count() > 200);

        let tray_bmp = render_status_bar_icon(2.0, Rgba::hex(0xFFFFFF), Some(amber));
        assert_eq!(tray_bmp.width_pt, 18.0);
        assert_eq!(tray_bmp.height_pt, 18.0);
        assert_eq!(tray_bmp.width_px, 36);
        assert_eq!(tray_bmp.height_px, 36);
        assert!(tray_bmp.lit_pixel_count() > 50);

        let bar_bmp = render_dot_progress_bar(40, 3, 0.43, 3.0, 2.0, amber, unlit);
        assert_eq!(bar_bmp.width_pt, 120.0);
        assert_eq!(bar_bmp.height_pt, 9.0);
        assert!(bar_bmp.lit_pixel_count() > 100);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn native_cgimage_and_nsimage_dot_bitmap_conversion_succeeds() {
        let amber = Rgba::hex(0xFFB02E);
        let text_bmp = render_dot_text("VISK ÆØÅ 140 MS", 0, 2.0, 2.0, amber, None);
        let cg = text_bmp
            .to_cg_image()
            .expect("DotBitmap -> CGImage conversion");
        assert_eq!(
            objc2_core_graphics::CGImage::width(Some(&cg)),
            text_bmp.width_px
        );
        assert_eq!(
            objc2_core_graphics::CGImage::height(Some(&cg)),
            text_bmp.height_px
        );

        let tray_bmp = render_status_bar_icon(2.0, Rgba::hex(0x000000), None);
        let ns_img = tray_bmp
            .to_ns_image(true)
            .expect("DotBitmap -> template NSImage conversion");
        assert!(ns_img.isTemplate());
        assert_eq!(ns_img.size().width, 18.0);
        assert_eq!(ns_img.size().height, 18.0);
    }
}
