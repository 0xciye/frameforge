use std::collections::HashMap;

use egui::{
    Align, Color32, ComboBox, CornerRadius, Frame, Id, Layout, Margin, Rect, ScrollArea, Sense,
    Stroke, StrokeKind, TextEdit, Ui, vec2,
};

use crate::icons;
use crate::state::project::{ProjectImage, format_vi_count, shorten_middle};
use crate::theme::{
    self, BLUE_BORDER, BLUE_SOFT, LINE_SOFT, OK, TEXT, TEXT_MUTED, TEXT_SECONDARY, WARN,
};
use crate::ui::label::filters::{ImageFilter, parse_image_jump_index};
use crate::ui::widgets::{
    ButtonTone, apply_cursor, empty_state, icon_button, panel_frame, panel_heading, styled_button,
};

pub const IMAGE_ROW_HEIGHT: f32 = 49.0;

pub enum ImageListAction {
    SelectImage(String),
    BulkReviewVisible,
}

#[allow(clippy::too_many_arguments)]
pub fn show_image_list(
    ui: &mut Ui,
    rect: Rect,
    images: &[ProjectImage],
    visible_indices: &[usize],
    reviewed_count: usize,
    active_path: &str,
    class_names: &[String],
    image_filter: &mut ImageFilter,
    search_query: &mut String,
    list_width: f32,
    inference_busy: bool,
    bulk_reviewing: bool,
    bulk_review_message: Option<&str>,
    can_bulk_review: bool,
    scroll_to_row: &mut Option<usize>,
) -> Option<ImageListAction> {
    let mut action = None;
    let mut list_ui = ui.new_child(egui::UiBuilder::new().max_rect(rect));

    panel_frame().show(&mut list_ui, |ui| {
        ui.set_min_size(rect.size() - vec2(2.0, 2.0));
        let todo_count = images.len().saturating_sub(reviewed_count);
        let subtitle = format!(
            "{} ảnh · {} đã review · {} chưa xong",
            format_vi_count(images.len()),
            format_vi_count(reviewed_count),
            format_vi_count(todo_count),
        );
        panel_heading(ui, "Ảnh trong dự án", Some(&subtitle), |_| {});

        Frame::new()
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 7.0;

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    ui.label(theme::icon_text(icons::SEARCH, 13.5, TEXT_MUTED));
                    let clear_w = if search_query.is_empty() { 0.0 } else { 30.0 };
                    let resp = ui.add(
                        TextEdit::singleline(search_query)
                            .id(Id::unique("label_search_input"))
                            .desired_width((ui.available_width() - clear_w).max(80.0))
                            .hint_text("Tìm tên hoặc #123"),
                    );
                    if resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        if let Some(jump) = parse_image_jump_index(search_query)
                            && let Some(target) = images.get(jump)
                        {
                            action = Some(ImageListAction::SelectImage(target.path.clone()));
                        } else if let Some(&first_idx) = visible_indices.first() {
                            action =
                                Some(ImageListAction::SelectImage(images[first_idx].path.clone()));
                        }
                    } else if resp.has_focus()
                        && !search_query.is_empty()
                        && ui.input(|i| i.key_pressed(egui::Key::Escape))
                    {
                        search_query.clear();
                    }
                    if !search_query.is_empty()
                        && icon_button(ui, icons::X, "Xóa tìm kiếm", true).clicked()
                    {
                        search_query.clear();
                    }
                });

                ui.horizontal(|ui| {
                    let count_text = format!("{} ảnh", format_vi_count(visible_indices.len()));
                    let combo_w = (ui.available_width() - 62.0).max(100.0);
                    ComboBox::from_id_salt("label_image_filter_combo")
                        .width(combo_w)
                        .selected_text(image_filter.label(class_names))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(image_filter, ImageFilter::All, "Tất cả ảnh");
                            ui.selectable_value(image_filter, ImageFilter::Todo, "Chưa xong");
                            ui.selectable_value(image_filter, ImageFilter::Reviewed, "Đã review");
                            ui.selectable_value(
                                image_filter,
                                ImageFilter::PendingAi,
                                "Có gợi ý AI chờ duyệt",
                            );
                            ui.selectable_value(
                                image_filter,
                                ImageFilter::EmptyPending,
                                "Ảnh trống chờ xác nhận",
                            );
                            for (class_id, name) in class_names.iter().enumerate() {
                                ui.selectable_value(
                                    image_filter,
                                    ImageFilter::Class(class_id),
                                    format!("Có box {name}"),
                                );
                            }
                        });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(egui::RichText::new(count_text).size(11.0).color(TEXT_MUTED));
                    });
                });

                if can_bulk_review {
                    let label = if bulk_reviewing {
                        "Đang duyệt...".to_owned()
                    } else {
                        format!("Duyệt {} ảnh", format_vi_count(visible_indices.len()))
                    };
                    if styled_button(
                        ui,
                        Some(if bulk_reviewing {
                            icons::LOADER_CIRCLE
                        } else {
                            icons::CHECK_CHECK
                        }),
                        &label,
                        ButtonTone::Secondary,
                        !bulk_reviewing && !inference_busy && !visible_indices.is_empty(),
                        true,
                    )
                    .clicked()
                    {
                        action = Some(ImageListAction::BulkReviewVisible);
                    }
                    if let Some(msg) = bulk_review_message {
                        ui.label(egui::RichText::new(msg).size(11.0).color(TEXT_SECONDARY));
                    }
                }
            });

        let sep_rect = ui.available_rect_before_wrap();
        ui.painter().line_segment(
            [sep_rect.left_top(), sep_rect.right_top()],
            Stroke::new(1.0, LINE_SOFT),
        );

        if visible_indices.is_empty() {
            let msg = if images.is_empty() {
                "Chưa có ảnh trong dự án"
            } else {
                "Không có ảnh nào khớp bộ lọc"
            };
            empty_state(ui, icons::FILE_IMAGE, msg, None);
            return;
        }

        let max_name_chars = ((list_width - 74.0) / 7.0).floor().max(14.0) as usize;
        let mut scroll = ScrollArea::vertical()
            .id_salt("label_virtual_image_list")
            .auto_shrink([false, false]);

        if let Some(target_row) = scroll_to_row.take() {
            let avail_h = ui.available_height().max(IMAGE_ROW_HEIGHT);
            let target_y = (target_row as f32 * IMAGE_ROW_HEIGHT - avail_h * 0.35).max(0.0);
            scroll = scroll.vertical_scroll_offset(target_y);
        }

        scroll.show_rows(ui, IMAGE_ROW_HEIGHT, visible_indices.len(), |ui, range| {
            ui.spacing_mut().item_spacing.y = 0.0;
            for vis_idx in range {
                let img_idx = visible_indices[vis_idx];
                let item = &images[img_idx];
                let current = item.path == active_path;
                let (row_rect, resp) = ui.allocate_exact_size(
                    vec2(ui.available_width(), IMAGE_ROW_HEIGHT),
                    if inference_busy {
                        Sense::hover()
                    } else {
                        Sense::click()
                    },
                );
                apply_cursor(&resp, !inference_busy);

                let inner = row_rect.shrink2(vec2(6.0, 2.0));
                let bg = if current {
                    BLUE_SOFT
                } else if resp.hovered() && !inference_busy {
                    Color32::from_rgb(0x21, 0x25, 0x2c)
                } else {
                    Color32::TRANSPARENT
                };
                let border = if current {
                    BLUE_BORDER
                } else {
                    Color32::TRANSPARENT
                };
                ui.painter().rect(
                    inner,
                    CornerRadius::same(5),
                    bg,
                    Stroke::new(1.0, border),
                    StrokeKind::Inside,
                );

                let pending_count = item
                    .annotations
                    .iter()
                    .filter(|a| a.source == "ai" && a.review_status == "needs_review")
                    .count()
                    + item
                        .negative_candidates
                        .iter()
                        .filter(|c| c.review_status == "needs_review")
                        .count();
                let dot_color = if pending_count > 0 {
                    WARN
                } else if item.status == "reviewed" {
                    OK
                } else {
                    Color32::from_rgb(0x4a, 0x51, 0x5c)
                };
                ui.painter().circle_filled(
                    egui::pos2(inner.left() + 12.0, inner.center().y),
                    3.8,
                    dot_color,
                );

                let idx_str = format!("{}", img_idx + 1);
                let idx_galley = ui.painter().layout_no_wrap(
                    idx_str,
                    egui::FontId::new(11.0, egui::FontFamily::Proportional),
                    TEXT_MUTED,
                );
                let idx_w = idx_galley.size().x;
                ui.painter().galley(
                    egui::pos2(
                        inner.right() - idx_w - 8.0,
                        inner.center().y - idx_galley.size().y * 0.5,
                    ),
                    idx_galley,
                    TEXT_MUTED,
                );

                let text_left = inner.left() + 24.0;
                let text_right = (inner.right() - idx_w - 14.0).max(text_left + 20.0);
                let name = shorten_middle(item.file_name(), max_name_chars);
                let name_galley = ui.painter().layout_no_wrap(
                    name,
                    egui::FontId::new(12.0, theme::font_medium()),
                    if current {
                        TEXT
                    } else {
                        Color32::from_rgb(0xd8, 0xdc, 0xe2)
                    },
                );
                let clip = Rect::from_min_max(
                    egui::pos2(text_left, inner.top()),
                    egui::pos2(text_right, inner.bottom()),
                );
                let painter = ui.painter().with_clip_rect(clip);
                painter.galley(egui::pos2(text_left, inner.top() + 7.0), name_galley, TEXT);

                let box_count = item.active_box_count();
                let meta = if pending_count > 0 {
                    format!(
                        "{}×{} · {} box · {} AI",
                        item.width, item.height, box_count, pending_count
                    )
                } else {
                    format!("{}×{} · {} box", item.width, item.height, box_count)
                };
                let meta_galley = painter.layout_no_wrap(
                    meta,
                    egui::FontId::new(10.5, egui::FontFamily::Proportional),
                    TEXT_MUTED,
                );
                painter.galley(
                    egui::pos2(text_left, inner.top() + 25.0),
                    meta_galley,
                    TEXT_MUTED,
                );

                if resp.clicked() && !inference_busy {
                    action = Some(ImageListAction::SelectImage(item.path.clone()));
                }
            }
        });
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
