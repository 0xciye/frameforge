use std::collections::HashMap;

use egui::{
    Align, Color32, CornerRadius, Id, Layout, Rect, ScrollArea, Sense, Stroke, StrokeKind,
    TextEdit, Ui, pos2, vec2,
};

use crate::icons;
use crate::state::project::{ProjectImage, format_vi_count};
use crate::textures::ThumbnailTextureCache;
use crate::theme::{self, BLUE, LINE, OK, PANEL_INSET, TEXT, TEXT_DISABLED, TEXT_MUTED, WARN};
use crate::ui::label::LabelTask;
use crate::ui::label::filters::{BoxCount, ImageQuery, SortOrder, parse_image_jump_index};
use crate::ui::label::geometry::class_color;
use crate::ui::widgets::{ButtonTone, dropdown, icon_button, styled_button};

pub enum ImageListAction {
    SelectImage(String),
    BulkReviewVisible,
}

const CONFIDENCE_LIMITS: [Option<u32>; 6] =
    [None, Some(50), Some(60), Some(70), Some(80), Some(90)];

/// Narrower than this, the filters move to a second row of the header.
const ONE_ROW_WIDTH: f32 = 820.0;

/// Height of the header above the image in a middle card this wide.
pub fn list_header_height(card_width: f32) -> f32 {
    if card_width < ONE_ROW_WIDTH {
        86.0
    } else {
        50.0
    }
}

/// The row above the image: how many images are listed, search, filters and reviewing them all.
#[allow(clippy::too_many_arguments)]
pub fn show_list_header(
    ui: &mut Ui,
    images: &[ProjectImage],
    visible: &[usize],
    query: &mut ImageQuery,
    inference_busy: bool,
    review_task: Option<&LabelTask>,
    bulk_review_message: Option<&str>,
    can_bulk_review: bool,
) -> Option<ImageListAction> {
    let mut action = None;
    // The header rect is inset by 14 px on each side of the card.
    let two_rows = ui.available_width() + 28.0 < ONE_ROW_WIDTH;
    let top = |ui: &mut Ui, query: &mut ImageQuery, action: &mut Option<ImageListAction>| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.label(egui::RichText::new("Gán nhãn").size(13.0).color(TEXT_MUTED));
        ui.label(theme::icon_text(icons::CHEVRON_RIGHT, 12.0, TEXT_DISABLED));
        let count = match bulk_review_message {
            Some(message) => message.to_owned(),
            None => format!("{} ảnh", format_vi_count(visible.len())),
        };
        ui.label(theme::semibold_text(count, 13.0, TEXT));
        ui.add_space(8.0);
        search_field(ui, images, visible, query, action);
    };
    let bulk = |ui: &mut Ui, action: &mut Option<ImageListAction>| {
        if !can_bulk_review {
            return;
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let label = if let Some(task) = review_task {
                format!("Đang duyệt {}%", task.percent())
            } else {
                format!("Duyệt {} ảnh", format_vi_count(visible.len()))
            };
            if styled_button(
                ui,
                Some(icons::CHECK_CHECK),
                &label,
                ButtonTone::Secondary,
                review_task.is_none() && !inference_busy && !visible.is_empty(),
                false,
            )
            .clicked()
            {
                *action = Some(ImageListAction::BulkReviewVisible);
            }
        });
    };
    if two_rows {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            ui.horizontal(|ui| {
                ui.set_height(30.0);
                top(ui, query, &mut action);
                bulk(ui, &mut action);
            });
            ui.horizontal(|ui| {
                ui.set_height(30.0);
                filters(ui, query);
            });
        });
    } else {
        ui.horizontal(|ui| {
            ui.set_height(30.0);
            top(ui, query, &mut action);
            filters(ui, query);
            bulk(ui, &mut action);
        });
    }
    action
}

/// Search by name, or `#N` and Enter to open the Nth image.
fn search_field(
    ui: &mut Ui,
    images: &[ProjectImage],
    visible: &[usize],
    query: &mut ImageQuery,
    action: &mut Option<ImageListAction>,
) {
    let search = ui.add(
        TextEdit::singleline(&mut query.search)
            .id(Id::unique("label_search_input"))
            .desired_width(170.0)
            .margin(vec2(9.0, 6.0))
            .hint_text("Tìm tên ảnh hoặc #123"),
    );
    // A single-line field gives up focus on Enter, so the frame that sees the key has lost it.
    if search.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
        let jump = parse_image_jump_index(&query.search).and_then(|i| images.get(i));
        if let Some(target) = jump.or_else(|| visible.first().map(|&i| &images[i])) {
            *action = Some(ImageListAction::SelectImage(target.path.clone()));
        }
    } else if search.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        query.search.clear();
    }
    if !query.search.is_empty() && icon_button(ui, icons::X, "Xóa tìm kiếm", true).clicked() {
        query.search.clear();
    }
}

/// Box count, AI certainty, order and clearing them.
fn filters(ui: &mut Ui, query: &mut ImageQuery) {
    ui.spacing_mut().item_spacing.x = 6.0;
    let counts: Vec<&str> = BoxCount::ALL.iter().map(|c| c.label()).collect();
    let at = BoxCount::ALL
        .iter()
        .position(|c| *c == query.box_count)
        .unwrap_or(0);
    if let Some(i) = dropdown(ui, icons::SQUARE, "Box", &counts, at, at != 0) {
        query.box_count = BoxCount::ALL[i];
    }
    let limits: Vec<String> = CONFIDENCE_LIMITS
        .iter()
        .map(|l| l.map_or("Tất cả".to_owned(), |p| format!("Dưới {p}%")))
        .collect();
    let limits: Vec<&str> = limits.iter().map(String::as_str).collect();
    let at = CONFIDENCE_LIMITS
        .iter()
        .position(|l| *l == query.confidence_below)
        .unwrap_or(0);
    if let Some(i) = dropdown(ui, icons::SPARKLES, "Tin cậy", &limits, at, at != 0) {
        query.confidence_below = CONFIDENCE_LIMITS[i];
    }
    let orders: Vec<&str> = SortOrder::ALL.iter().map(|o| o.label()).collect();
    let at = SortOrder::ALL
        .iter()
        .position(|o| *o == query.sort)
        .unwrap_or(0);
    if let Some(i) = dropdown(ui, icons::ARROW_UP_DOWN, "", &orders, at, at != 0) {
        query.sort = SortOrder::ALL[i];
    }
    if query.is_filtered()
        && styled_button(ui, None, "Bỏ lọc", ButtonTone::Ghost, true, false).clicked()
    {
        query.clear_filters();
    }
}

const THUMB: f32 = 66.0;
const THUMB_GAP: f32 = 6.0;

/// The listed images in a row under the canvas, drawn only where the row is in view.
pub fn show_strip(
    ui: &mut Ui,
    images: &[ProjectImage],
    visible: &[usize],
    active_path: &str,
    inference_busy: bool,
    thumbs: &mut ThumbnailTextureCache,
    scroll_to_row: &mut Option<usize>,
) -> Option<ImageListAction> {
    let mut action = None;
    let step = THUMB + THUMB_GAP;
    let mut area = ScrollArea::horizontal()
        .id_salt("label_strip")
        .auto_shrink([false, true]);
    if let Some(row) = scroll_to_row.take() {
        let centre = row as f32 * step - (ui.available_width() - THUMB) * 0.5;
        area = area.horizontal_scroll_offset(centre.max(0.0));
    }
    area.show_viewport(ui, |ui, viewport| {
        let total = visible.len() as f32 * step;
        let (rect, _) = ui.allocate_exact_size(
            vec2(total.max(ui.available_width()), THUMB + 8.0),
            Sense::hover(),
        );
        let first = (viewport.min.x / step).floor().max(0.0) as usize;
        let last = (((viewport.max.x / step).ceil() as usize) + 1).min(visible.len());
        for (row, &index) in visible.iter().enumerate().take(last).skip(first) {
            let image = &images[index];
            let cell = Rect::from_min_size(
                pos2(rect.left() + row as f32 * step, rect.top() + 2.0),
                vec2(THUMB, THUMB),
            );
            let response = ui.interact(cell, Id::unique(("label_strip", index)), Sense::click());
            let current = image.path == active_path;
            let radius = CornerRadius::same(8);
            ui.painter().rect_filled(cell, radius, PANEL_INSET);
            if let Some(texture) = thumbs.get_or_request(&image.path) {
                let size = texture.size_vec2();
                let scale = (cell.width() / size.x.max(1.0)).min(cell.height() / size.y.max(1.0));
                let drawn = Rect::from_center_size(cell.center(), size * scale);
                let dim = if current || response.hovered() {
                    255
                } else {
                    150
                };
                ui.painter().image(
                    texture.id(),
                    drawn,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::from_gray(dim),
                );
                let sx = drawn.width() / image.width.max(1) as f32;
                let sy = drawn.height() / image.height.max(1) as f32;
                for a in image
                    .annotations
                    .iter()
                    .filter(|a| a.review_status != "rejected")
                {
                    let r = Rect::from_min_max(
                        pos2(
                            drawn.left() + a.x_min as f32 * sx,
                            drawn.top() + a.y_min as f32 * sy,
                        ),
                        pos2(
                            drawn.left() + a.x_max as f32 * sx,
                            drawn.top() + a.y_max as f32 * sy,
                        ),
                    );
                    ui.painter().rect_stroke(
                        r,
                        CornerRadius::ZERO,
                        Stroke::new(1.0, class_color(a.class_id)),
                        StrokeKind::Outside,
                    );
                }
            }
            let ring = if current {
                Stroke::new(2.0, BLUE)
            } else {
                Stroke::new(1.0, LINE)
            };
            ui.painter()
                .rect_stroke(cell, radius, ring, StrokeKind::Inside);
            let dot = if image.has_pending_ai() || image.has_pending_negative() {
                WARN
            } else if image.status == "reviewed" {
                OK
            } else {
                TEXT_DISABLED
            };
            let at = pos2(cell.right() - 7.0, cell.bottom() - 7.0);
            ui.painter().circle_filled(at, 4.5, theme::PANEL_BG);
            ui.painter().circle_filled(at, 3.0, dot);
            if response.clicked() && !inference_busy {
                action = Some(ImageListAction::SelectImage(image.path.clone()));
            }
            response.on_hover_text(image.file_name());
        }
    });
    action
}

pub fn build_position_map(images: &[ProjectImage]) -> HashMap<String, usize> {
    images
        .iter()
        .enumerate()
        .map(|(i, img)| (img.path.clone(), i))
        .collect()
}
