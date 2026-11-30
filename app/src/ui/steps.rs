use egui::{
    Align, Align2, Color32, CornerRadius, Frame, Layout, Margin, Sense, Stroke, StrokeKind, Ui,
    vec2,
};

use crate::icons;
use crate::theme::{
    self, BLUE, BLUE_BORDER, BLUE_ICON, BLUE_SOFT, BLUE_STRONG, BLUE_TEXT_SOFT, LINE,
    STEPBAR_HEIGHT, TEXT, TEXT_MUTED, TEXT_SECONDARY, TOPBAR_BG,
};
use crate::ui::toolbar::ActiveTab;
#[cfg(debug_assertions)]
use crate::ui::widgets::{ButtonTone, styled_button};
use crate::ui::widgets::{apply_cursor, draw_focus_ring};

fn step_button(
    ui: &mut Ui,
    number: &str,
    icon: &str,
    label: &str,
    count_badge: Option<&str>,
    active: bool,
) -> egui::Response {
    let font_id = egui::FontId::new(13.0, theme::font_medium());
    let text_galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_id.clone(), TEXT);
    let badge_w = count_badge
        .map(|b| {
            let g = ui.painter().layout_no_wrap(
                b.to_owned(),
                egui::FontId::new(11.0, theme::font_medium()),
                TEXT,
            );
            g.size().x + 14.0 + 6.0
        })
        .unwrap_or(0.0);
    let width = 8.0 + 20.0 + 8.0 + 15.0 + 7.0 + text_galley.size().x + badge_w + 14.0;
    let (rect, response) = ui.allocate_exact_size(vec2(width, 32.0), Sense::click());
    apply_cursor(&response, true);

    let hover_t = ui
        .ctx()
        .animate_bool_responsive(response.id.with("st"), !active && response.hovered());

    let (bg, border, fg, icon_col) = if active {
        (BLUE_SOFT, BLUE_BORDER, BLUE_TEXT_SOFT, BLUE_ICON)
    } else {
        let hover_bg = Color32::from_rgb(0x1d, 0x21, 0x26);
        let bg = if hover_t > 0.01 {
            Color32::from_rgba_unmultiplied(
                hover_bg.r(),
                hover_bg.g(),
                hover_bg.b(),
                (hover_t * 255.0) as u8,
            )
        } else {
            Color32::TRANSPARENT
        };
        (
            bg,
            Color32::TRANSPARENT,
            if response.hovered() {
                TEXT
            } else {
                TEXT_SECONDARY
            },
            Color32::from_rgb(0x8e, 0x96, 0xa2),
        )
    };

    let radius = CornerRadius::same(7);
    ui.painter().rect(
        rect,
        radius,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    let mut x = rect.left() + 8.0;
    let cy = rect.center().y;

    let circle_center = egui::pos2(x + 10.0, cy);
    if active {
        ui.painter().circle_filled(circle_center, 10.0, BLUE_STRONG);
        ui.painter()
            .circle_stroke(circle_center, 10.0, Stroke::new(1.0, BLUE));
        ui.painter().text(
            circle_center,
            Align2::CENTER_CENTER,
            number,
            egui::FontId::new(11.0, theme::font_semibold()),
            Color32::WHITE,
        );
    } else {
        ui.painter().circle_stroke(
            circle_center,
            10.0,
            Stroke::new(1.0, Color32::from_rgb(0x3a, 0x41, 0x4b)),
        );
        ui.painter().text(
            circle_center,
            Align2::CENTER_CENTER,
            number,
            egui::FontId::new(11.0, theme::font_semibold()),
            TEXT_MUTED,
        );
    }
    x += 20.0 + 8.0;

    ui.painter().text(
        egui::pos2(x + 7.5, cy),
        Align2::CENTER_CENTER,
        icon,
        egui::FontId::new(14.5, theme::font_lucide()),
        icon_col,
    );
    x += 15.0 + 7.0;

    let galley = ui.painter().layout_no_wrap(label.to_owned(), font_id, fg);
    let text_w = galley.size().x;
    ui.painter()
        .galley(egui::pos2(x, cy - galley.size().y * 0.5), galley, fg);
    x += text_w + 6.0;

    if let Some(badge) = count_badge {
        let badge_fg = if active {
            Color32::from_rgb(0xcf, 0xe3, 0xff)
        } else {
            Color32::from_rgb(0x9c, 0xa4, 0xae)
        };
        let badge_bg = if active {
            Color32::from_rgb(0x1e, 0x3b, 0x5c)
        } else {
            Color32::from_rgb(0x26, 0x29, 0x30)
        };
        let bg_galley = ui.painter().layout_no_wrap(
            badge.to_owned(),
            egui::FontId::new(11.0, theme::font_medium()),
            badge_fg,
        );
        let br = egui::Rect::from_min_size(
            egui::pos2(x, cy - 9.0),
            vec2(bg_galley.size().x + 12.0, 18.0),
        );
        ui.painter()
            .rect_filled(br, CornerRadius::same(9), badge_bg);
        ui.painter().galley(
            egui::pos2(
                br.center().x - bg_galley.size().x * 0.5,
                br.center().y - bg_galley.size().y * 0.5,
            ),
            bg_galley,
            badge_fg,
        );
    }

    if response.has_focus() {
        draw_focus_ring(ui, rect, radius);
    }
    response
}

fn step_connector(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(14.0, 20.0), Sense::hover());
    ui.painter().line_segment(
        [
            egui::pos2(rect.left(), rect.center().y),
            egui::pos2(rect.right(), rect.center().y),
        ],
        Stroke::new(1.0, Color32::from_rgb(0x34, 0x3a, 0x42)),
    );
}

pub fn show_step_bar(
    ui: &mut Ui,
    active_tab: &mut ActiveTab,
    total_images: usize,
    todo_images: usize,
    reviewed_images: usize,
) {
    let label_badge = if total_images > 0 {
        Some(if todo_images > 0 {
            format!(
                "còn {}",
                crate::state::project::format_vi_count(todo_images)
            )
        } else {
            crate::state::project::format_vi_count(total_images)
        })
    } else {
        None
    };
    let dataset_badge = if reviewed_images > 0 {
        Some(crate::state::project::format_vi_count(reviewed_images))
    } else {
        None
    };

    Frame::new()
        .fill(TOPBAR_BG)
        .stroke(Stroke::NONE)
        .inner_margin(Margin::symmetric(12, 0))
        .show(ui, |ui| {
            ui.set_height(STEPBAR_HEIGHT);
            let rect = ui.max_rect();
            ui.painter().line_segment(
                [rect.left_bottom(), rect.right_bottom()],
                Stroke::new(1.0, LINE),
            );
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;

                if step_button(
                    ui,
                    "1",
                    icons::SCISSORS,
                    "Trích xuất",
                    None,
                    *active_tab == ActiveTab::Extract,
                )
                .clicked()
                {
                    *active_tab = ActiveTab::Extract;
                }
                step_connector(ui);
                if step_button(
                    ui,
                    "2",
                    icons::SETTINGS_2,
                    "Gán nhãn",
                    label_badge.as_deref(),
                    *active_tab == ActiveTab::Label,
                )
                .clicked()
                {
                    *active_tab = ActiveTab::Label;
                }
                step_connector(ui);
                if step_button(
                    ui,
                    "3",
                    icons::DATABASE,
                    "Dataset",
                    dataset_badge.as_deref(),
                    *active_tab == ActiveTab::Dataset,
                )
                .clicked()
                {
                    *active_tab = ActiveTab::Dataset;
                }

                #[cfg(debug_assertions)]
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let is_gallery = *active_tab == ActiveTab::WidgetGallery;
                    let tone = if is_gallery {
                        ButtonTone::Primary
                    } else {
                        ButtonTone::Secondary
                    };
                    if styled_button(
                        ui,
                        Some(icons::EYE),
                        "F12 · Mẫu giao diện",
                        tone,
                        true,
                        false,
                    )
                    .clicked()
                    {
                        *active_tab = if is_gallery {
                            ActiveTab::Extract
                        } else {
                            ActiveTab::WidgetGallery
                        };
                    }
                });
            });
        });
}
