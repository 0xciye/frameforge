use egui::{
    Align, Align2, Color32, CornerRadius, Frame, Id, Layout, Margin, ScrollArea, Sense, Stroke,
    StrokeKind, Ui, Vec2, vec2,
};

use crate::icons;
use crate::state::keymap::{KeyAction, KeyGroup, Keymap, capture_key_event};
use crate::theme::{
    self, BLUE, BLUE_BORDER, BLUE_SOFT, BUTTON_SUBTLE_BG, BUTTON_SUBTLE_BORDER,
    BUTTON_SUBTLE_HOVER, BUTTON_SUBTLE_HOVER_BORDER, LINE_SOFT, PANEL_BG, TEXT, TEXT_MUTED,
    TEXT_SECONDARY, WARN,
};
use crate::ui::widgets::{ButtonTone, apply_cursor, icon_button, styled_button};

#[derive(Default)]
pub struct KeymapModalState {
    pub open: bool,
    pub capturing: Option<KeyAction>,
    pub notice: Option<String>,
}

impl KeymapModalState {
    pub fn toggle(&mut self) {
        self.open = !self.open;
        if !self.open {
            self.capturing = None;
            self.notice = None;
        }
    }

    pub fn close(&mut self) {
        self.open = false;
        self.capturing = None;
        self.notice = None;
    }
}

const FIXED_ROWS: &[(&str, &str)] = &[
    ("1-9 / chữ đầu", "Chọn hoặc đổi lớp"),
    ("Mũi tên / Shift", "Dịch box 1 / 10 px"),
    ("Alt + Mũi tên", "Chỉnh cỡ box"),
    ("Esc", "Hủy / bỏ chọn"),
    ("?", "Bảng phím tắt"),
];

/// Renders the interactive keymap modal. Returns `true` when `keymap` changed.
pub fn show_keymap_modal(
    ctx: &egui::Context,
    state: &mut KeymapModalState,
    keymap: &mut Keymap,
) -> bool {
    if !state.open {
        return false;
    }

    let mut changed = false;

    if let Some(action) = state.capturing {
        if let Some(captured) = ctx.input(capture_key_event) {
            state.capturing = None;
            if let Some(binding) = captured {
                let swapped = keymap.set(action, binding);
                state.notice = swapped.map(|other| format!("Đã đổi phím với: {}", other.label()));
                changed = true;
            }
        }
    } else if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.close();
        return false;
    }

    let screen = ctx.content_rect();
    egui::Area::new(Id::unique("keymap_backdrop"))
        .fixed_pos(screen.min)
        .order(egui::Order::Middle)
        .show(ctx, |ui| {
            let resp = ui.allocate_response(screen.size(), Sense::click());
            ui.painter()
                .rect_filled(screen, CornerRadius::ZERO, Color32::from_black_alpha(140));
            if resp.clicked() {
                if state.capturing.is_some() {
                    state.capturing = None;
                } else {
                    state.close();
                }
            }
        });

    let max_h = (screen.height() - 120.0).clamp(300.0, 560.0);

    egui::Window::new("Phím tắt")
        .collapsible(false)
        .resizable(false)
        .title_bar(false)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .fixed_size(vec2(460.0, 0.0))
        .order(egui::Order::Foreground)
        .frame(
            Frame::new()
                .fill(PANEL_BG)
                .stroke(Stroke::new(1.0, Color32::from_rgb(0x3c, 0x42, 0x4d)))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(16)),
        )
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(theme::semibold_text("Phím tắt", 14.0, TEXT));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icon_button(ui, icons::X, "Đóng", true).clicked() {
                        state.close();
                    }
                    if styled_button(
                        ui,
                        Some(icons::REFRESH_CW),
                        "Mặc định",
                        ButtonTone::Secondary,
                        !keymap.is_all_default(),
                        false,
                    )
                    .clicked()
                    {
                        keymap.reset_all();
                        state.capturing = None;
                        state.notice = None;
                        changed = true;
                    }
                });
            });

            if let Some(notice) = &state.notice {
                ui.add_space(6.0);
                ui.label(egui::RichText::new(notice).size(11.5).color(WARN));
            }

            ui.add_space(10.0);
            ScrollArea::vertical()
                .id_salt("keymap_scroll")
                .max_height(max_h)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    let row_w = ui.available_width();
                    ui.spacing_mut().item_spacing.y = 4.0;

                    section_header(ui, "Gán nhãn");
                    for &action in KeyAction::ALL
                        .iter()
                        .filter(|a| a.group() == KeyGroup::Label)
                    {
                        if keymap_row(ui, row_w, action, state, keymap) {
                            changed = true;
                        }
                    }

                    ui.add_space(8.0);
                    section_header(ui, "Chung");
                    for &action in KeyAction::ALL
                        .iter()
                        .filter(|a| a.group() == KeyGroup::Global)
                    {
                        if keymap_row(ui, row_w, action, state, keymap) {
                            changed = true;
                        }
                    }

                    ui.add_space(8.0);
                    section_header(ui, "Cố định");
                    for &(keys, desc) in FIXED_ROWS {
                        fixed_row(ui, row_w, keys, desc);
                    }
                });
        });

    changed
}

fn section_header(ui: &mut Ui, title: &str) {
    ui.add_space(2.0);
    ui.label(theme::semibold_text(title, 11.5, TEXT_MUTED));
    let rect = ui.available_rect_before_wrap();
    ui.painter().line_segment(
        [
            egui::pos2(rect.left(), rect.top()),
            egui::pos2(rect.right(), rect.top()),
        ],
        Stroke::new(1.0, LINE_SOFT),
    );
    ui.add_space(2.0);
}

fn keymap_row(
    ui: &mut Ui,
    row_w: f32,
    action: KeyAction,
    state: &mut KeymapModalState,
    keymap: &mut Keymap,
) -> bool {
    let mut changed = false;
    let is_capturing = state.capturing == Some(action);
    let is_custom = !keymap.is_default(action);

    ui.allocate_ui_with_layout(
        vec2(row_w, 28.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(
                egui::RichText::new(action.label())
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                if is_custom {
                    if icon_button(ui, icons::UNDO_2, "Đặt lại mặc định", true).clicked()
                    {
                        let swapped = keymap.reset(action);
                        state.capturing = None;
                        state.notice =
                            swapped.map(|other| format!("Đã đổi phím với: {}", other.label()));
                        changed = true;
                    }
                } else {
                    ui.add_space(28.0);
                }

                let text = if is_capturing {
                    "Nhấn phím...".to_owned()
                } else {
                    keymap.get(action).display()
                };
                if key_badge_button(ui, &text, is_capturing, is_custom).clicked() {
                    state.capturing = if is_capturing { None } else { Some(action) };
                }
            });
        },
    );
    changed
}

fn key_badge_button(ui: &mut Ui, text: &str, capturing: bool, custom: bool) -> egui::Response {
    let font_id = egui::FontId::new(11.5, theme::font_medium());
    let galley = ui.painter().layout_no_wrap(text.to_owned(), font_id, TEXT);
    let desired = vec2((galley.size().x + 18.0).max(86.0), 24.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    apply_cursor(&resp, true);

    let (bg, border, text_color) = if capturing {
        (BLUE_SOFT, BLUE, TEXT)
    } else if custom {
        (
            if resp.hovered() {
                Color32::from_rgb(0x23, 0x3b, 0x5c)
            } else {
                BLUE_SOFT
            },
            BLUE_BORDER,
            TEXT,
        )
    } else if resp.hovered() {
        (BUTTON_SUBTLE_HOVER, BUTTON_SUBTLE_HOVER_BORDER, TEXT)
    } else {
        (BUTTON_SUBTLE_BG, BUTTON_SUBTLE_BORDER, TEXT)
    };

    ui.painter().rect(
        rect,
        CornerRadius::same(4),
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    let text_pos = egui::pos2(
        rect.center().x - galley.size().x * 0.5,
        rect.center().y - galley.size().y * 0.5,
    );
    let galley = ui.painter().layout_no_wrap(
        text.to_owned(),
        egui::FontId::new(11.5, theme::font_medium()),
        text_color,
    );
    ui.painter().galley(text_pos, galley, text_color);
    resp
}

fn fixed_row(ui: &mut Ui, row_w: f32, keys: &str, desc: &str) {
    ui.allocate_ui_with_layout(
        vec2(row_w, 24.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(egui::RichText::new(desc).size(11.5).color(TEXT_MUTED));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(34.0);
                Frame::new()
                    .fill(BUTTON_SUBTLE_BG)
                    .stroke(Stroke::new(1.0, LINE_SOFT))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(8, 2))
                    .show(ui, |ui| {
                        ui.label(theme::medium_text(keys, 11.0, TEXT_SECONDARY));
                    });
            });
        },
    );
}
