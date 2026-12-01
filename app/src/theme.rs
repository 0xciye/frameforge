use std::sync::Arc;

use egui::{
    Color32, Context, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, RichText,
    Shadow, Stroke, TextStyle, Visuals, style::WidgetVisuals,
};

pub const APP_BG: Color32 = Color32::from_rgb(0x11, 0x13, 0x16);
pub const TOPBAR_BG: Color32 = Color32::from_rgb(0x15, 0x18, 0x1b);
pub const PANEL_BG: Color32 = Color32::from_rgb(0x18, 0x1b, 0x1f);
pub const PANEL_RAISED: Color32 = Color32::from_rgb(0x1e, 0x22, 0x27);
pub const PANEL_INSET: Color32 = Color32::from_rgb(0x0f, 0x11, 0x14);
pub const LINE: Color32 = Color32::from_rgb(0x2c, 0x31, 0x38);
pub const LINE_SOFT: Color32 = Color32::from_rgb(0x23, 0x27, 0x2d);
pub const TEXT: Color32 = Color32::from_rgb(0xe8, 0xeb, 0xef);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(0xaa, 0xb1, 0xbb);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x8a, 0x92, 0x9d);
pub const TEXT_DISABLED: Color32 = Color32::from_rgb(0x73, 0x79, 0x84);

pub const BLUE: Color32 = Color32::from_rgb(0x4b, 0x94, 0xf4);
pub const BLUE_STRONG: Color32 = Color32::from_rgb(0x2a, 0x74, 0xd6);
pub const BLUE_HOVER: Color32 = Color32::from_rgb(0x33, 0x82, 0xe6);
pub const BLUE_SOFT: Color32 = Color32::from_rgb(0x17, 0x27, 0x39);
pub const BLUE_BORDER: Color32 = Color32::from_rgb(0x2f, 0x5a, 0x88);
pub const BLUE_TEXT_SOFT: Color32 = Color32::from_rgb(0xee, 0xf5, 0xff);
pub const BLUE_ICON: Color32 = Color32::from_rgb(0x7a, 0xb6, 0xff);

pub const OK: Color32 = Color32::from_rgb(0x4f, 0xbf, 0x83);
pub const WARN: Color32 = Color32::from_rgb(0xe3, 0xb4, 0x57);
pub const DANGER: Color32 = Color32::from_rgb(0xf2, 0x8c, 0x83);
pub const DANGER_BG: Color32 = Color32::from_rgb(0x2b, 0x1d, 0x1c);
pub const DANGER_BORDER: Color32 = Color32::from_rgb(0x56, 0x3b, 0x39);
pub const DANGER_TEXT: Color32 = Color32::from_rgb(0xff, 0xc1, 0xb9);
pub const DANGER_BTN_BG: Color32 = Color32::from_rgb(0x6a, 0x34, 0x2f);
pub const DANGER_BTN_HOVER: Color32 = Color32::from_rgb(0x85, 0x41, 0x39);
pub const DANGER_BTN_BORDER: Color32 = Color32::from_rgb(0x89, 0x52, 0x49);

pub const FOCUS_RING: Color32 = Color32::from_rgb(0x78, 0xb2, 0xff);
pub const SELECTION_BG: Color32 = Color32::from_rgb(0x28, 0x6b, 0xb0);
pub const CROP_ORANGE: Color32 = Color32::from_rgb(0xff, 0xad, 0x52);

pub const BUTTON_SUBTLE_BG: Color32 = Color32::from_rgb(0x24, 0x26, 0x2a);
pub const BUTTON_SUBTLE_HOVER: Color32 = Color32::from_rgb(0x25, 0x2e, 0x39);
pub const BUTTON_SUBTLE_BORDER: Color32 = Color32::from_rgb(0x3b, 0x3d, 0x43);
pub const BUTTON_SUBTLE_HOVER_BORDER: Color32 = Color32::from_rgb(0x4e, 0x79, 0xac);
pub const TOOL_HOVER_BG: Color32 = Color32::from_rgb(0x25, 0x27, 0x2b);
pub const TOOL_HOVER_BORDER: Color32 = Color32::from_rgb(0x38, 0x3a, 0x40);
pub const SCROLL_HANDLE: Color32 = Color32::from_rgb(0x4a, 0x51, 0x5c);
pub const SCROLL_HANDLE_HOVER: Color32 = Color32::from_rgb(0x68, 0x71, 0x7e);
pub const INPUT_BG: Color32 = Color32::from_rgb(0x16, 0x17, 0x19);
pub const SPLITTER_BAR: Color32 = Color32::from_rgb(0x45, 0x48, 0x4f);
pub const SPLITTER_BAR_ACTIVE: Color32 = Color32::from_rgb(0x65, 0xa8, 0xfb);

pub const DEFAULT_UI_SCALE: f32 = 1.12;
pub const MIN_UI_SCALE: f32 = 0.85;
pub const MAX_UI_SCALE: f32 = 1.50;

pub const TOPBAR_HEIGHT: f32 = 52.0;
pub const STEPBAR_HEIGHT: f32 = 42.0;
pub const STATUSBAR_HEIGHT: f32 = 28.0;
pub const SPLITTER_SIZE: f32 = 6.0;

pub const FONT_INTER_REGULAR: &[u8] = include_bytes!("../assets/fonts/Inter-Regular.ttf");
pub const FONT_INTER_MEDIUM: &[u8] = include_bytes!("../assets/fonts/Inter-Medium.ttf");
pub const FONT_INTER_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/Inter-SemiBold.ttf");
pub const FONT_LUCIDE: &[u8] = include_bytes!("../assets/icons/lucide.ttf");

pub fn font_medium() -> FontFamily {
    FontFamily::Name("medium".into())
}

pub fn font_semibold() -> FontFamily {
    FontFamily::Name("semibold".into())
}

pub fn font_lucide() -> FontFamily {
    FontFamily::Name("lucide".into())
}

pub fn icon_text(glyph: &str, size: f32, color: Color32) -> RichText {
    RichText::new(glyph)
        .font(FontId::new(size, font_lucide()))
        .color(color)
}

pub fn semibold_text(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text)
        .font(FontId::new(size, font_semibold()))
        .color(color)
}

pub fn medium_text(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text)
        .font(FontId::new(size, font_medium()))
        .color(color)
}

pub fn install_fonts_and_theme(ctx: &Context) {
    let mut fonts = FontDefinitions::empty();
    fonts.font_data.insert(
        "inter-regular".to_owned(),
        Arc::new(FontData::from_static(FONT_INTER_REGULAR)),
    );
    fonts.font_data.insert(
        "inter-medium".to_owned(),
        Arc::new(FontData::from_static(FONT_INTER_MEDIUM)),
    );
    fonts.font_data.insert(
        "inter-semibold".to_owned(),
        Arc::new(FontData::from_static(FONT_INTER_SEMIBOLD)),
    );
    fonts.font_data.insert(
        "lucide".to_owned(),
        Arc::new(FontData::from_static(FONT_LUCIDE)),
    );

    fonts.families.insert(
        FontFamily::Proportional,
        vec!["inter-regular".to_owned(), "lucide".to_owned()],
    );
    fonts.families.insert(
        FontFamily::Monospace,
        vec!["inter-regular".to_owned(), "lucide".to_owned()],
    );
    fonts.families.insert(
        font_medium(),
        vec!["inter-medium".to_owned(), "lucide".to_owned()],
    );
    fonts.families.insert(
        font_semibold(),
        vec!["inter-semibold".to_owned(), "lucide".to_owned()],
    );
    fonts
        .families
        .insert(font_lucide(), vec!["lucide".to_owned()]);
    ctx.set_fonts(fonts);

    ctx.global_style_mut(|style| {
        style.animation_time = 0.13;
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size = egui::vec2(32.0, 27.0);
        style.spacing.combo_height = 220.0;
        style.spacing.scroll = egui::style::ScrollStyle {
            floating: false,
            bar_width: 9.0,
            handle_min_length: 40.0,
            bar_inner_margin: 3.0,
            bar_outer_margin: 2.0,
            ..egui::style::ScrollStyle::solid()
        };

        style
            .text_styles
            .insert(TextStyle::Body, FontId::new(13.0, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Button, FontId::new(12.0, font_medium()));
        style.text_styles.insert(
            TextStyle::Small,
            FontId::new(11.0, FontFamily::Proportional),
        );
        style
            .text_styles
            .insert(TextStyle::Heading, FontId::new(15.0, font_semibold()));
        style.text_styles.insert(
            TextStyle::Monospace,
            FontId::new(12.0, FontFamily::Monospace),
        );

        let mut visuals = Visuals::dark();
        visuals.panel_fill = APP_BG;
        visuals.window_fill = PANEL_BG;
        visuals.extreme_bg_color = INPUT_BG;
        visuals.faint_bg_color = PANEL_INSET;
        visuals.code_bg_color = PANEL_INSET;
        visuals.override_text_color = Some(TEXT);
        visuals.hyperlink_color = BLUE;
        visuals.warn_fg_color = WARN;
        visuals.error_fg_color = DANGER;

        visuals.window_corner_radius = CornerRadius::same(7);
        visuals.window_stroke = Stroke::new(1.0, LINE);
        visuals.window_shadow = Shadow {
            offset: [0, 8],
            blur: 20,
            spread: 0,
            color: Color32::from_black_alpha(150),
        };
        visuals.popup_shadow = visuals.window_shadow;
        visuals.menu_corner_radius = CornerRadius::same(7);

        visuals.selection.bg_fill = SELECTION_BG;
        visuals.selection.stroke = Stroke::new(1.5, FOCUS_RING);
        visuals.text_cursor.stroke = Stroke::new(1.5, BLUE);

        visuals.widgets.noninteractive = WidgetVisuals {
            bg_fill: PANEL_BG,
            weak_bg_fill: PANEL_INSET,
            bg_stroke: Stroke::new(1.0, LINE_SOFT),
            corner_radius: CornerRadius::same(6),
            fg_stroke: Stroke::new(1.0, TEXT),
            expansion: 0.0,
        };
        visuals.widgets.inactive = WidgetVisuals {
            bg_fill: SCROLL_HANDLE,
            weak_bg_fill: INPUT_BG,
            bg_stroke: Stroke::new(1.0, BUTTON_SUBTLE_BORDER),
            corner_radius: CornerRadius::same(5),
            fg_stroke: Stroke::new(1.0, TEXT),
            expansion: 0.0,
        };
        visuals.widgets.hovered = WidgetVisuals {
            bg_fill: SCROLL_HANDLE_HOVER,
            weak_bg_fill: TOOL_HOVER_BG,
            bg_stroke: Stroke::new(1.0, BUTTON_SUBTLE_HOVER_BORDER),
            corner_radius: CornerRadius::same(5),
            fg_stroke: Stroke::new(1.0, BLUE_TEXT_SOFT),
            expansion: 0.0,
        };
        visuals.widgets.active = WidgetVisuals {
            bg_fill: BLUE,
            weak_bg_fill: BLUE_SOFT,
            bg_stroke: Stroke::new(1.0, BLUE),
            corner_radius: CornerRadius::same(5),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 0.0,
        };
        visuals.widgets.open = WidgetVisuals {
            bg_fill: PANEL_RAISED,
            weak_bg_fill: PANEL_RAISED,
            bg_stroke: Stroke::new(1.0, BLUE_BORDER),
            corner_radius: CornerRadius::same(5),
            fg_stroke: Stroke::new(1.0, TEXT),
            expansion: 0.0,
        };

        style.visuals = visuals;
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn channel_lin(c: u8) -> f64 {
        let s = f64::from(c) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }

    fn relative_luminance(c: Color32) -> f64 {
        0.2126 * channel_lin(c.r()) + 0.7152 * channel_lin(c.g()) + 0.0722 * channel_lin(c.b())
    }

    fn contrast_ratio(a: Color32, b: Color32) -> f64 {
        let la = relative_luminance(a);
        let lb = relative_luminance(b);
        let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
        (hi + 0.05) / (lo + 0.05)
    }

    #[test]
    fn theme_text_tokens_pass_wcag_aa() {
        let pairs = [
            ("TEXT on APP_BG", TEXT, APP_BG),
            ("TEXT on PANEL_BG", TEXT, PANEL_BG),
            ("TEXT_SECONDARY on PANEL_BG", TEXT_SECONDARY, PANEL_BG),
            ("TEXT_MUTED on PANEL_BG", TEXT_MUTED, PANEL_BG),
            ("WHITE on BLUE_STRONG", Color32::WHITE, BLUE_STRONG),
            ("DANGER_TEXT on DANGER_BG", DANGER_TEXT, DANGER_BG),
            ("BLUE_TEXT_SOFT on BLUE_SOFT", BLUE_TEXT_SOFT, BLUE_SOFT),
            ("FOCUS_RING on PANEL_BG", FOCUS_RING, PANEL_BG),
        ];
        for (name, fg, bg) in pairs {
            let ratio = contrast_ratio(fg, bg);
            assert!(
                ratio >= 4.5,
                "{name} contrast {ratio:.2}:1 is below WCAG AA 4.5:1"
            );
        }
    }

    // Minimal TrueType cmap parser (format 4 & 12) to guarantee Inter ships Vietnamese glyphs.
    fn ttf_has_codepoint(data: &[u8], target: u32) -> bool {
        let be16 = |off: usize| u16::from_be_bytes([data[off], data[off + 1]]);
        let be32 = |off: usize| {
            u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        let num_tables = be16(4) as usize;
        let mut cmap_off = None;
        for i in 0..num_tables {
            let rec = 12 + i * 16;
            if &data[rec..rec + 4] == b"cmap" {
                cmap_off = Some(be32(rec + 8) as usize);
                break;
            }
        }
        let Some(cmap) = cmap_off else { return false };
        let subtables = be16(cmap + 2) as usize;
        for i in 0..subtables {
            let rec = cmap + 4 + i * 8;
            let sub = cmap + be32(rec + 4) as usize;
            let fmt = be16(sub);
            if fmt == 4 && target <= 0xFFFF {
                let seg_count = (be16(sub + 6) / 2) as usize;
                let end_off = sub + 14;
                let start_off = end_off + seg_count * 2 + 2;
                let t = target as u16;
                for s in 0..seg_count {
                    let end = be16(end_off + s * 2);
                    let start = be16(start_off + s * 2);
                    if t >= start && t <= end && !(start == 0xFFFF && end == 0xFFFF) {
                        return true;
                    }
                }
            } else if fmt == 12 {
                let n_groups = be32(sub + 12) as usize;
                for g in 0..n_groups {
                    let rec = sub + 16 + g * 12;
                    let start = be32(rec);
                    let end = be32(rec + 4);
                    if target >= start && target <= end {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[test]
    fn embedded_inter_fonts_contain_all_vietnamese_test_glyphs() {
        let sample = "ạảấầẩẫậươđƯƠĐăâêôứừửữựớờởỡợịỉĩìíỳỷỹýỵ";
        for (name, bytes) in [
            ("Inter-Regular", FONT_INTER_REGULAR),
            ("Inter-Medium", FONT_INTER_MEDIUM),
            ("Inter-SemiBold", FONT_INTER_SEMIBOLD),
        ] {
            for ch in sample.chars() {
                assert!(
                    ttf_has_codepoint(bytes, ch as u32),
                    "{name} is missing Vietnamese glyph '{ch}' (U+{:04X})",
                    ch as u32
                );
            }
        }
    }

    #[test]
    fn embedded_lucide_font_contains_core_icons() {
        let icons = [
            crate::icons::SCISSORS,
            crate::icons::SETTINGS_2,
            crate::icons::DATABASE,
            crate::icons::FOLDER_OPEN,
            crate::icons::SAVE,
            crate::icons::SPARKLES,
            crate::icons::DOWNLOAD,
            crate::icons::FILE_JSON,
            crate::icons::ALERT_CIRCLE,
        ];
        for glyph in icons {
            let cp = glyph.chars().next().unwrap() as u32;
            assert!(
                ttf_has_codepoint(FONT_LUCIDE, cp),
                "lucide.ttf is missing icon U+{cp:04X}"
            );
        }
    }
}
