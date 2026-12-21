use egui::{
    Align, Align2, Color32, CornerRadius, CursorIcon, Frame, Id, Layout, Margin, Rect, Response,
    Role, Sense, Stroke, StrokeKind, Ui, Vec2, WidgetInfo, vec2,
};

use crate::icons;
use crate::theme::{
    self, BLUE, BLUE_BORDER, BLUE_HOVER, BLUE_ICON, BLUE_SOFT, BLUE_STRONG, BLUE_TEXT_SOFT,
    BUTTON_SUBTLE_BG, BUTTON_SUBTLE_BORDER, BUTTON_SUBTLE_HOVER, BUTTON_SUBTLE_HOVER_BORDER,
    DANGER, DANGER_BG, DANGER_BORDER, DANGER_BTN_BG, DANGER_BTN_BORDER, DANGER_BTN_HOVER,
    DANGER_TEXT, FOCUS_RING, LINE, LINE_SOFT, PANEL_BG, SPLITTER_BAR, SPLITTER_BAR_ACTIVE, TEXT,
    TEXT_DISABLED, TEXT_MUTED, TEXT_SECONDARY, TOOL_HOVER_BG, TOOL_HOVER_BORDER,
};

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix =
        |x: u8, y: u8| -> u8 { (f32::from(x) + (f32::from(y) - f32::from(x)) * t).round() as u8 };
    Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

pub fn draw_focus_ring(ui: &Ui, rect: Rect, radius: CornerRadius) {
    ui.painter().rect_stroke(
        rect.expand(1.5),
        radius,
        Stroke::new(2.0, FOCUS_RING),
        StrokeKind::Outside,
    );
}

pub fn apply_cursor(response: &Response, enabled: bool) {
    if response.hovered() {
        response.ctx.set_cursor_icon(if enabled {
            CursorIcon::PointingHand
        } else {
            CursorIcon::NotAllowed
        });
    }
}

/// A Studio card: rounded, a hairline border and a soft shadow under it.
pub fn panel_frame() -> Frame {
    Frame::new()
        .fill(PANEL_BG)
        .stroke(Stroke::new(1.0, LINE))
        .corner_radius(CornerRadius::same(CARD_RADIUS))
        .shadow(egui::Shadow {
            offset: [0, 8],
            blur: 24,
            spread: 0,
            color: Color32::from_black_alpha(110),
        })
}

pub const CARD_RADIUS: u8 = 12;

/// One row of the sidebar: icon, label and a count on the right.
pub fn nav_item(
    ui: &mut Ui,
    icon: Option<&str>,
    dot: Option<Color32>,
    label: &str,
    count: Option<&str>,
    selected: bool,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 32.0), Sense::click());
    name_button(&response, true, label);
    apply_cursor(&response, true);
    let hover_t = ui
        .ctx()
        .animate_bool_responsive(response.id.with("nav"), response.hovered());
    let bg = if selected {
        BUTTON_SUBTLE_HOVER
    } else {
        lerp_color(Color32::TRANSPARENT, BUTTON_SUBTLE_BG, hover_t)
    };
    ui.painter().rect(
        rect,
        CornerRadius::same(7),
        bg,
        Stroke::new(1.0, if selected { LINE } else { Color32::TRANSPARENT }),
        StrokeKind::Inside,
    );
    let cy = rect.center().y;
    let mut x = rect.left() + 10.0;
    if let Some(glyph) = icon {
        ui.painter().text(
            egui::pos2(x + 8.0, cy),
            Align2::CENTER_CENTER,
            glyph,
            egui::FontId::new(15.0, theme::font_lucide()),
            if selected { BLUE } else { TEXT_MUTED },
        );
        x += 26.0;
    } else if let Some(color) = dot {
        ui.painter()
            .circle_filled(egui::pos2(x + 8.0, cy), 4.0, color);
        x += 26.0;
    }
    let count_w = count.map_or(0.0, |c| {
        ui.painter()
            .layout_no_wrap(
                c.to_owned(),
                egui::FontId::new(12.0, theme::font_medium()),
                TEXT,
            )
            .size()
            .x
            + 8.0
    });
    let text_color = if selected { TEXT } else { TEXT_SECONDARY };
    let galley = ui.painter().layout(
        label.to_owned(),
        egui::FontId::new(13.0, theme::font_medium()),
        text_color,
        rect.right() - 10.0 - count_w - x,
    );
    let row = galley
        .rows
        .first()
        .map(|r| r.text())
        .unwrap_or_default()
        .to_owned();
    let galley = ui.painter().layout_no_wrap(
        if galley.rows.len() > 1 {
            format!("{}…", row.trim_end())
        } else {
            row
        },
        egui::FontId::new(13.0, theme::font_medium()),
        text_color,
    );
    ui.painter().galley(
        egui::pos2(x, cy - galley.size().y * 0.5),
        galley,
        text_color,
    );
    if let Some(c) = count {
        ui.painter().text(
            egui::pos2(rect.right() - 10.0, cy),
            Align2::RIGHT_CENTER,
            c,
            egui::FontId::new(12.0, theme::font_medium()),
            if selected { TEXT } else { TEXT_DISABLED },
        );
    }
    if response.has_focus() {
        draw_focus_ring(ui, rect, CornerRadius::same(7));
    }
    response
}

/// Small caption above a group of sidebar rows.
pub fn side_caption(ui: &mut Ui, text: &str) {
    ui.add_space(12.0);
    ui.horizontal(|ui| {
        ui.add_space(10.0);
        ui.label(theme::semibold_text(text, 11.5, TEXT_DISABLED));
    });
    ui.add_space(2.0);
}

pub fn panel_heading(
    ui: &mut Ui,
    title: &str,
    subtitle: Option<&str>,
    trailing: impl FnOnce(&mut Ui),
) {
    let height = if subtitle.is_some() { 52.0 } else { 44.0 };
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    ui.painter().line_segment(
        [rect.left_bottom(), rect.right_bottom()],
        Stroke::new(1.0, LINE_SOFT),
    );
    let inner = rect.shrink2(vec2(14.0, 0.0));
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inner)
            .layout(Layout::left_to_right(Align::Center)),
    );
    child.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.add_space(if subtitle.is_some() { 9.0 } else { 13.0 });
        ui.label(theme::semibold_text(title, 13.5, TEXT));
        if let Some(sub) = subtitle {
            ui.label(egui::RichText::new(sub).size(12.0).color(TEXT_MUTED));
        }
    });
    child.with_layout(Layout::right_to_left(Align::Center), trailing);
}

#[derive(Clone, Copy)]
pub enum ButtonTone {
    Primary,
    Secondary,
    Ghost,
    Danger,
}

/// Tells screen readers what a button painted by hand is.
fn name_button(response: &Response, enabled: bool, label: &str) {
    response.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, label));
}

pub fn styled_button(
    ui: &mut Ui,
    icon: Option<&str>,
    label: &str,
    tone: ButtonTone,
    enabled: bool,
    full_width: bool,
) -> Response {
    let height = match tone {
        ButtonTone::Primary | ButtonTone::Danger => 32.0,
        ButtonTone::Ghost => 30.0,
        ButtonTone::Secondary => 27.0,
    };
    let font_size = match tone {
        ButtonTone::Primary | ButtonTone::Danger => 12.5,
        ButtonTone::Ghost => 12.0,
        ButtonTone::Secondary => 11.5,
    };
    let font_id = match tone {
        ButtonTone::Primary | ButtonTone::Danger => {
            egui::FontId::new(font_size, theme::font_semibold())
        }
        _ => egui::FontId::new(font_size, theme::font_medium()),
    };

    let text_galley = ui.painter().layout_no_wrap(label.to_owned(), font_id, TEXT);
    let icon_w = if icon.is_some() { 15.0 + 6.0 } else { 0.0 };
    let pad_x = match tone {
        ButtonTone::Ghost => 9.0,
        _ => 12.0,
    };
    let content_w = icon_w + text_galley.size().x;
    let width = if full_width {
        ui.available_width().max(content_w + pad_x * 2.0)
    } else {
        content_w + pad_x * 2.0
    };

    let (rect, response) = ui.allocate_exact_size(
        vec2(width, height),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    name_button(&response, enabled, label);
    apply_cursor(&response, enabled);

    let hover_t = ui
        .ctx()
        .animate_bool_responsive(response.id.with("hover"), enabled && response.hovered());

    let (bg, border, fg, icon_col) = if !enabled {
        match tone {
            ButtonTone::Ghost => (
                Color32::TRANSPARENT,
                Color32::TRANSPARENT,
                TEXT_DISABLED,
                TEXT_DISABLED,
            ),
            _ => (
                Color32::from_rgb(0x24, 0x24, 0x30),
                INPUT_BORDER_DISABLED,
                TEXT_DISABLED,
                TEXT_DISABLED,
            ),
        }
    } else {
        match tone {
            ButtonTone::Primary => (
                lerp_color(BLUE_STRONG, BLUE_HOVER, hover_t),
                BLUE_STRONG,
                Color32::WHITE,
                Color32::WHITE,
            ),
            ButtonTone::Secondary => (
                lerp_color(BUTTON_SUBTLE_BG, BUTTON_SUBTLE_HOVER, hover_t),
                lerp_color(BUTTON_SUBTLE_BORDER, BUTTON_SUBTLE_HOVER_BORDER, hover_t),
                lerp_color(TEXT, BLUE_TEXT_SOFT, hover_t),
                lerp_color(BLUE_ICON, BLUE_TEXT_SOFT, hover_t),
            ),
            ButtonTone::Ghost => (
                lerp_color(Color32::TRANSPARENT, TOOL_HOVER_BG, hover_t),
                lerp_color(Color32::TRANSPARENT, TOOL_HOVER_BORDER, hover_t),
                lerp_color(Color32::from_rgb(0xc9, 0xc9, 0xd0), TEXT, hover_t),
                lerp_color(Color32::from_rgb(0xb5, 0xb5, 0xbc), BLUE_ICON, hover_t),
            ),
            ButtonTone::Danger => (
                lerp_color(DANGER_BTN_BG, DANGER_BTN_HOVER, hover_t),
                DANGER_BTN_BORDER,
                DANGER_TEXT,
                DANGER_TEXT,
            ),
        }
    };

    let radius = CornerRadius::same(8);
    ui.painter().rect(
        rect,
        radius,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if enabled && matches!(tone, ButtonTone::Primary) {
        // The light edge on top that makes the Studio button look raised.
        let top = Rect::from_min_max(
            rect.min + vec2(3.0, 1.0),
            egui::pos2(rect.right() - 3.0, rect.top() + 1.5),
        );
        ui.painter()
            .rect_filled(top, CornerRadius::ZERO, Color32::from_white_alpha(46));
    }

    let start_x = rect.center().x - content_w * 0.5;
    let center_y = rect.center().y;
    let mut x = start_x;
    if let Some(glyph) = icon {
        ui.painter().text(
            egui::pos2(x + 7.5, center_y),
            Align2::CENTER_CENTER,
            glyph,
            egui::FontId::new(14.5, theme::font_lucide()),
            icon_col,
        );
        x += 15.0 + 6.0;
    }
    let text_galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        match tone {
            ButtonTone::Primary | ButtonTone::Danger => {
                egui::FontId::new(font_size, theme::font_semibold())
            }
            _ => egui::FontId::new(font_size, theme::font_medium()),
        },
        fg,
    );
    ui.painter().galley(
        egui::pos2(x, center_y - text_galley.size().y * 0.5),
        text_galley,
        fg,
    );

    if response.has_focus() {
        draw_focus_ring(ui, rect, radius);
    }
    response
}

const INPUT_BORDER_DISABLED: Color32 = Color32::from_rgb(0x33, 0x33, 0x3f);

/// Width `styled_button` will take for this label, so a row of buttons can be centred.
pub fn button_width(ui: &Ui, icon: bool, label: &str, tone: ButtonTone) -> f32 {
    let font = match tone {
        ButtonTone::Primary | ButtonTone::Danger => egui::FontId::new(12.5, theme::font_semibold()),
        ButtonTone::Ghost => egui::FontId::new(12.0, theme::font_medium()),
        ButtonTone::Secondary => egui::FontId::new(11.5, theme::font_medium()),
    };
    let text = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, TEXT)
        .size()
        .x;
    let pad = if matches!(tone, ButtonTone::Ghost) {
        9.0
    } else {
        12.0
    };
    text + if icon { 21.0 } else { 0.0 } + pad * 2.0
}

/// A tool button that stays lit while its tool is on.
pub fn icon_toggle(ui: &mut Ui, glyph: &str, tooltip: &str, on: bool) -> Response {
    let (rect, response) = ui.allocate_exact_size(vec2(32.0, 32.0), Sense::click());
    response.widget_info(|| WidgetInfo::selected(Role::Button, true, on, tooltip));
    apply_cursor(&response, true);
    let hover_t = ui
        .ctx()
        .animate_bool_responsive(response.id.with("tg"), response.hovered());
    let bg = if on {
        BLUE_SOFT
    } else {
        lerp_color(Color32::TRANSPARENT, BUTTON_SUBTLE_HOVER, hover_t)
    };
    let radius = CornerRadius::same(8);
    ui.painter().rect_filled(rect, radius, bg);
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        glyph,
        egui::FontId::new(15.5, theme::font_lucide()),
        if on {
            BLUE
        } else {
            lerp_color(TEXT_SECONDARY, TEXT, hover_t)
        },
    );
    if response.has_focus() {
        draw_focus_ring(ui, rect, radius);
    }
    response.on_hover_text(tooltip)
}

/// A filter button showing its current choice; the choices open in a menu under it.
pub fn dropdown(
    ui: &mut Ui,
    icon: &str,
    label: &str,
    options: &[&str],
    selected: usize,
    set: bool,
) -> Option<usize> {
    let small = egui::FontId::new(12.0, theme::font_medium());
    let value = options.get(selected).copied().unwrap_or_default();
    let label_w = ui
        .painter()
        .layout_no_wrap(label.to_owned(), small.clone(), TEXT)
        .size()
        .x;
    let value_w = ui
        .painter()
        .layout_no_wrap(value.to_owned(), small.clone(), TEXT)
        .size()
        .x;
    let label_gap = if label.is_empty() { 0.0 } else { 5.0 };
    let width = 10.0 + 16.0 + 6.0 + label_w + label_gap + value_w + 6.0 + 12.0 + 10.0;
    let (rect, response) = ui.allocate_exact_size(vec2(width, 30.0), Sense::click());
    name_button(&response, true, &format!("{label} {value}"));
    apply_cursor(&response, true);
    let hover_t = ui
        .ctx()
        .animate_bool_responsive(response.id.with("dd"), response.hovered());
    let (bg, border) = if set {
        (BLUE_SOFT, BLUE_BORDER)
    } else {
        (
            lerp_color(Color32::TRANSPARENT, BUTTON_SUBTLE_BG, hover_t),
            lerp_color(LINE, BUTTON_SUBTLE_HOVER_BORDER, hover_t),
        )
    };
    let radius = CornerRadius::same(8);
    ui.painter().rect(
        rect,
        radius,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    let cy = rect.center().y;
    let mut x = rect.left() + 10.0;
    ui.painter().text(
        egui::pos2(x + 8.0, cy),
        Align2::CENTER_CENTER,
        icon,
        egui::FontId::new(14.0, theme::font_lucide()),
        if set { BLUE } else { TEXT_MUTED },
    );
    x += 22.0;
    if !label.is_empty() {
        ui.painter().text(
            egui::pos2(x, cy),
            Align2::LEFT_CENTER,
            label,
            small.clone(),
            TEXT_MUTED,
        );
        x += label_w + label_gap;
    }
    ui.painter()
        .text(egui::pos2(x, cy), Align2::LEFT_CENTER, value, small, TEXT);
    ui.painter().text(
        egui::pos2(rect.right() - 16.0, cy),
        Align2::CENTER_CENTER,
        icons::CHEVRON_DOWN,
        egui::FontId::new(13.0, theme::font_lucide()),
        TEXT_MUTED,
    );
    if response.has_focus() {
        draw_focus_ring(ui, rect, radius);
    }
    let mut picked = None;
    egui::Popup::menu(&response)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClick)
        .show(|ui| {
            ui.set_min_width(rect.width().max(190.0));
            ui.spacing_mut().item_spacing.y = 2.0;
            for (index, option) in options.iter().enumerate() {
                if nav_item(ui, None, None, option, None, index == selected).clicked() {
                    picked = Some(index);
                }
            }
        });
    picked
}

pub fn icon_button(ui: &mut Ui, glyph: &str, tooltip: &str, enabled: bool) -> Response {
    let (rect, response) = ui.allocate_exact_size(
        vec2(27.0, 27.0),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    name_button(&response, enabled, tooltip);
    apply_cursor(&response, enabled);
    let hover_t = ui
        .ctx()
        .animate_bool_responsive(response.id.with("ih"), enabled && response.hovered());
    let bg = if enabled {
        lerp_color(
            Color32::TRANSPARENT,
            Color32::from_rgb(0x2a, 0x2a, 0x36),
            hover_t,
        )
    } else {
        Color32::TRANSPARENT
    };
    let fg = if enabled {
        lerp_color(Color32::from_rgb(0xae, 0xae, 0xb5), BLUE_TEXT_SOFT, hover_t)
    } else {
        TEXT_DISABLED
    };
    let radius = CornerRadius::same(5);
    ui.painter().rect_filled(rect, radius, bg);
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        glyph,
        egui::FontId::new(14.5, theme::font_lucide()),
        fg,
    );
    if response.has_focus() {
        draw_focus_ring(ui, rect, radius);
    }
    response.on_hover_text(tooltip)
}

pub fn chip(ui: &mut Ui, label: &str, selected: bool) -> Response {
    let font_id = egui::FontId::new(11.5, theme::font_medium());
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_id.clone(), TEXT);
    let size = vec2(galley.size().x + 18.0, 25.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    response.widget_info(|| WidgetInfo::selected(Role::RadioButton, true, selected, label));
    apply_cursor(&response, true);

    let hover_t = ui
        .ctx()
        .animate_bool_responsive(response.id.with("ch"), response.hovered());
    let (bg, border, fg) = if selected {
        (BLUE_SOFT, BLUE_BORDER, BLUE_TEXT_SOFT)
    } else {
        (
            lerp_color(
                Color32::from_rgb(0x20, 0x20, 0x2c),
                BUTTON_SUBTLE_HOVER,
                hover_t,
            ),
            lerp_color(
                Color32::from_rgb(0x38, 0x38, 0x44),
                BUTTON_SUBTLE_HOVER_BORDER,
                hover_t,
            ),
            lerp_color(TEXT_SECONDARY, TEXT, hover_t),
        )
    };
    let radius = CornerRadius::same(5);
    ui.painter().rect(
        rect,
        radius,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    let galley = ui.painter().layout_no_wrap(label.to_owned(), font_id, fg);
    ui.painter().galley(
        egui::pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
    if response.has_focus() {
        draw_focus_ring(ui, rect, radius);
    }
    response
}

pub fn toggle_switch(ui: &mut Ui, value: &mut bool, label: &str) -> Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let (rect, mut response) = ui.allocate_exact_size(vec2(28.0, 16.0), Sense::click());
        apply_cursor(&response, true);
        if response.clicked() {
            *value = !*value;
            response.mark_changed();
        }
        response.widget_info(|| WidgetInfo::selected(Role::Switch, true, *value, label));
        let on_t = ui
            .ctx()
            .animate_bool_responsive(response.id.with("sw"), *value);
        let track_bg = lerp_color(
            Color32::from_rgb(0x33, 0x33, 0x3f),
            Color32::from_rgb(0x63, 0x52, 0xe8),
            on_t,
        );
        let track_border = lerp_color(
            Color32::from_rgb(0x4b, 0x4b, 0x57),
            Color32::from_rgb(0x63, 0x52, 0xe8),
            on_t,
        );
        let radius = CornerRadius::same(8);
        ui.painter().rect(
            rect,
            radius,
            track_bg,
            Stroke::new(1.0, track_border),
            StrokeKind::Inside,
        );

        let knob_x = egui::lerp((rect.left() + 8.0)..=(rect.right() - 8.0), on_t);
        let knob_color = lerp_color(Color32::from_rgb(0xbd, 0xbd, 0xc4), Color32::WHITE, on_t);
        ui.painter()
            .circle_filled(egui::pos2(knob_x, rect.center().y), 4.5, knob_color);
        if response.has_focus() {
            draw_focus_ring(ui, rect, radius);
        }
        let lbl = ui.add(
            egui::Label::new(egui::RichText::new(label).size(12.0).color(TEXT))
                .sense(Sense::click()),
        );
        apply_cursor(&lbl, true);
        if lbl.clicked() {
            *value = !*value;
            response.mark_changed();
        }
        response
    })
    .inner
}

pub fn error_banner(ui: &mut Ui, message: &str) -> bool {
    let mut dismissed = false;
    Frame::new()
        .fill(DANGER_BG)
        .stroke(Stroke::new(1.0, DANGER_BORDER))
        .inner_margin(Margin::symmetric(14, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(theme::icon_text(icons::ALERT_CIRCLE, 15.0, DANGER));
                ui.label(egui::RichText::new(message).size(12.0).color(DANGER_TEXT));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icon_button(ui, icons::X, "Đóng thông báo", true).clicked() {
                        dismissed = true;
                    }
                });
            });
        });
    dismissed
}

pub fn vertical_splitter(
    ui: &mut Ui,
    id: Id,
    rect: Rect,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    invert: bool,
) -> Response {
    let response = ui.interact(rect, id, Sense::drag());
    if response.hovered() || response.dragged() {
        ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
    }
    if response.dragged() {
        let delta = response.drag_delta().x;
        let next = if invert {
            *value - delta
        } else {
            *value + delta
        };
        *value = next.clamp(*range.start(), *range.end());
    }
    let active_t = ui
        .ctx()
        .animate_bool_responsive(id.with("sp"), response.hovered() || response.dragged());
    let bar_color = lerp_color(SPLITTER_BAR, SPLITTER_BAR_ACTIVE, active_t);
    let bar = Rect::from_center_size(rect.center(), vec2(2.0, 24.0));
    ui.painter()
        .rect_filled(bar, CornerRadius::same(1), bar_color);
    response
}

pub fn horizontal_splitter(
    ui: &mut Ui,
    id: Id,
    rect: Rect,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    invert: bool,
) -> Response {
    let response = ui.interact(rect, id, Sense::drag());
    if response.hovered() || response.dragged() {
        ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
    }
    if response.dragged() {
        let delta = response.drag_delta().y;
        let next = if invert {
            *value - delta
        } else {
            *value + delta
        };
        *value = next.clamp(*range.start(), *range.end());
    }
    let active_t = ui
        .ctx()
        .animate_bool_responsive(id.with("sph"), response.hovered() || response.dragged());
    let bar_color = lerp_color(SPLITTER_BAR, SPLITTER_BAR_ACTIVE, active_t);
    let bar = Rect::from_center_size(rect.center(), vec2(40.0, 2.0));
    ui.painter()
        .rect_filled(bar, CornerRadius::same(1), bar_color);
    response
}

pub fn confirm_modal(
    ctx: &egui::Context,
    open: &mut bool,
    title: &str,
    body: &str,
    confirm_label: &str,
    cancel_label: &str,
    danger: bool,
) -> Option<bool> {
    if !*open {
        return None;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        *open = false;
        return Some(false);
    }
    let mut outcome = None;
    let screen = ctx.content_rect();
    egui::Area::new(Id::unique("modal_backdrop"))
        .fixed_pos(screen.min)
        .order(egui::Order::Middle)
        .show(ctx, |ui| {
            let resp = ui.allocate_response(screen.size(), Sense::click());
            ui.painter()
                .rect_filled(screen, CornerRadius::ZERO, Color32::from_black_alpha(150));
            if resp.clicked() {
                *open = false;
                outcome = Some(false);
            }
        });

    egui::Window::new(title)
        .collapsible(false)
        .resizable(false)
        .title_bar(false)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .fixed_size(vec2(380.0, 0.0))
        .order(egui::Order::Foreground)
        .frame(
            Frame::new()
                .fill(PANEL_BG)
                .stroke(Stroke::new(1.0, Color32::from_rgb(0x41, 0x41, 0x4d)))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(18))
                .shadow(egui::Shadow {
                    offset: [0, 14],
                    blur: 28,
                    spread: 0,
                    color: Color32::from_black_alpha(180),
                }),
        )
        .show(ctx, |ui| {
            ui.label(theme::semibold_text(title, 14.5, TEXT));
            ui.add_space(8.0);
            ui.label(egui::RichText::new(body).size(12.5).color(TEXT_SECONDARY));
            ui.add_space(16.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let confirm_tone = if danger {
                    ButtonTone::Danger
                } else {
                    ButtonTone::Primary
                };
                if styled_button(ui, None, confirm_label, confirm_tone, true, false).clicked() {
                    *open = false;
                    outcome = Some(true);
                }
                if styled_button(ui, None, cancel_label, ButtonTone::Secondary, true, false)
                    .clicked()
                {
                    *open = false;
                    outcome = Some(false);
                }
            });
        });

    outcome
}

pub fn empty_state(ui: &mut Ui, icon: &str, title: &str, action_label: Option<&str>) -> bool {
    let mut clicked = false;
    let rect = ui.available_rect_before_wrap().shrink2(vec2(16.0, 12.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    child.vertical_centered(|ui| {
        ui.add_space((rect.height() * 0.32).max(16.0));
        ui.label(theme::icon_text(icon, 24.0, BLUE_ICON));
        ui.add_space(10.0);
        ui.add(egui::Label::new(theme::medium_text(title, 12.5, TEXT_SECONDARY)).wrap());
        if let Some(btn) = action_label {
            ui.add_space(12.0);
            if styled_button(ui, None, btn, ButtonTone::Primary, true, false).clicked() {
                clicked = true;
            }
        }
    });
    clicked
}

pub fn styled_slider(
    ui: &mut Ui,
    value: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    suffix: &str,
) -> Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let readout_w = 38.0;
        let track_w = (ui.available_width() - readout_w - 8.0).max(56.0);
        let (rect, mut response) =
            ui.allocate_exact_size(vec2(track_w, 20.0), Sense::click_and_drag());
        apply_cursor(&response, true);

        let min = *range.start() as f32;
        let max = (*range.end()).max(*range.start() + 1) as f32;
        let usable_left = rect.left() + 6.0;
        let usable_right = rect.right() - 6.0;

        if (response.dragged() || response.clicked())
            && let Some(pos) = response.interact_pointer_pos()
        {
            let t = ((pos.x - usable_left) / (usable_right - usable_left)).clamp(0.0, 1.0);
            let next = (min + t * (max - min)).round() as u32;
            if next != *value {
                *value = next;
                response.mark_changed();
            }
        }

        let frac = ((*value as f32 - min) / (max - min)).clamp(0.0, 1.0);
        let knob_x = egui::lerp(usable_left..=usable_right, frac);
        let cy = rect.center().y;

        let track_rect = Rect::from_min_max(
            egui::pos2(usable_left, cy - 2.0),
            egui::pos2(usable_right, cy + 2.0),
        );
        ui.painter().rect_filled(
            track_rect,
            CornerRadius::same(2),
            Color32::from_rgb(0x33, 0x33, 0x3f),
        );
        let active_rect = Rect::from_min_max(
            egui::pos2(usable_left, cy - 2.0),
            egui::pos2(knob_x, cy + 2.0),
        );
        ui.painter()
            .rect_filled(active_rect, CornerRadius::same(2), BLUE);

        let hover_t = ui.ctx().animate_bool_responsive(
            response.id.with("sl"),
            response.hovered() || response.dragged(),
        );
        let radius = egui::lerp(5.5..=6.5, hover_t);
        let knob_fill = lerp_color(
            Color32::from_rgb(0xa8, 0x9d, 0xff),
            BLUE_TEXT_SOFT,
            hover_t * 0.45,
        );
        ui.painter()
            .circle_filled(egui::pos2(knob_x, cy), radius, knob_fill);
        if response.has_focus() {
            draw_focus_ring(ui, rect, CornerRadius::same(4));
        }

        ui.allocate_ui_with_layout(
            vec2(readout_w, 20.0),
            Layout::right_to_left(Align::Center),
            |ui| {
                ui.label(
                    egui::RichText::new(format!("{}{}", *value, suffix))
                        .size(11.5)
                        .color(TEXT_SECONDARY),
                );
            },
        );
        response
    })
    .inner
}

pub fn crop_preview_box(ui: &Ui, rect: Rect, label: &str) {
    ui.painter().rect(
        rect,
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(0xf1, 0xa3, 0x42, 18),
        Stroke::new(2.0, theme::CROP_ORANGE),
        StrokeKind::Inside,
    );
    let tag_font = egui::FontId::new(11.0, theme::font_medium());
    let galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        tag_font,
        Color32::from_rgb(0xff, 0xe0, 0xb8),
    );
    let tag_rect = Rect::from_min_size(
        egui::pos2(rect.left() + 6.0, rect.top() + 6.0),
        galley.size() + vec2(10.0, 6.0),
    );
    ui.painter().rect(
        tag_rect,
        CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(0x24, 0x1b, 0x12, 232),
        Stroke::new(1.0, Color32::from_rgb(0xa9, 0x6c, 0x32)),
        StrokeKind::Inside,
    );
    ui.painter().galley(
        tag_rect.min + vec2(5.0, 3.0),
        galley,
        Color32::from_rgb(0xff, 0xe0, 0xb8),
    );
}

pub fn progress_bar(ui: &mut Ui, fraction: f32) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 4.0), Sense::hover());
    ui.painter().rect_filled(
        rect,
        CornerRadius::same(2),
        Color32::from_rgb(0x36, 0x36, 0x42),
    );
    let filled = Rect::from_min_size(
        rect.min,
        vec2(rect.width() * fraction.clamp(0.0, 1.0), rect.height()),
    );
    ui.painter()
        .rect_filled(filled, CornerRadius::same(2), BLUE);
}
