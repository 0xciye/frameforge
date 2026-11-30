use egui::{
    Align, Align2, Color32, CornerRadius, CursorIcon, Frame, Id, Layout, Margin, PointerButton,
    Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};

use crate::icons;
use crate::state::project::{Annotation, ProjectImage, format_vi_count};
use crate::textures::TextureLookup;
use crate::theme::{
    self, BLUE, BLUE_BORDER, BLUE_SOFT, DANGER, LINE_SOFT, OK, PANEL_BG, PANEL_INSET, TEXT,
    TEXT_MUTED, TEXT_SECONDARY,
};
use crate::ui::label::geometry::{
    Point, ResizeHandle, boxes_at, clamp_f64, class_color, class_name_for, move_box, resize_box,
};
use crate::ui::widgets::{ButtonTone, empty_state, icon_button, panel_frame, styled_button};

pub const MIN_ZOOM: f32 = 0.25;
pub const MAX_ZOOM: f32 = 32.0;
pub const ZOOM_STEP: f32 = 1.25;
const WHEEL_ZOOM_STEP: f32 = 1.15;

fn wheel_zoom_factor(unit: egui::MouseWheelUnit, delta_y: f32) -> f32 {
    let notches = match unit {
        egui::MouseWheelUnit::Line => {
            if delta_y.abs() >= 2.0 {
                delta_y / 3.0
            } else {
                delta_y
            }
        }
        egui::MouseWheelUnit::Point => delta_y / 60.0,
        egui::MouseWheelUnit::Page => delta_y,
    };
    WHEEL_ZOOM_STEP.powf(notches.clamp(-2.0, 2.0))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    Select,
    Draw(usize),
    Pan,
}

#[derive(Debug, Clone)]
pub enum Gesture {
    Draw {
        start: Point,
        current: Point,
        class_id: usize,
        start_screen: Pos2,
        click_box_id: Option<String>,
    },
    Move {
        start: Point,
        current: Point,
        original: Annotation,
        start_screen: Pos2,
        cycle_id: Option<String>,
    },
    Resize {
        original: Annotation,
        current: Point,
        handle: ResizeHandle,
    },
    Pan {
        start_screen: Pos2,
        initial_pan: Vec2,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SaveStatus {
    Saved,
    Saving,
    Error(String),
}

pub enum CanvasAction {
    StepImage(isize),
    MarkReviewed,
    ReviewAllSuggestions(bool),
    DeleteCurrentImage,
    RefreshPreview,
    RetrySave,
    ImportImages,
    CommitAnnotations(Vec<Annotation>, Option<String>),
}

const SHORTCUT_ROWS: &[(&str, &str)] = &[
    ("A / D", "Ảnh trước / sau"),
    ("N", "Ảnh chưa xong kế tiếp"),
    ("Enter", "Duyệt ảnh và sang kế tiếp"),
    ("E", "Xác nhận ảnh trống"),
    ("V", "Chọn / sửa"),
    ("W", "Vẽ lớp gần nhất"),
    ("1-9 / chữ đầu", "Chọn hoặc đổi lớp"),
    ("H", "Ẩn / hiện nhãn box"),
    ("Mũi tên / Shift", "Dịch box 1 / 10 px"),
    ("Alt + Mũi tên", "Chỉnh cỡ box"),
    ("Delete / Backspace", "Xóa box đang chọn"),
    ("Shift + Delete", "Xóa ảnh vào Thùng rác"),
    ("Ctrl + Z / Y", "Hoàn tác / Làm lại"),
    ("+ / - / 0", "Phóng to / Thu nhỏ / Vừa khung"),
    ("Space / Chuột phải", "Kéo ảnh"),
    ("Ctrl + S / O / N", "Lưu / Mở / Dự án mới"),
    ("?", "Bảng phím tắt"),
];

pub fn handle_positions(box_item: &Annotation) -> [(ResizeHandle, Point); 8] {
    let x = box_item.x_min;
    let y = box_item.y_min;
    let cx = (box_item.x_min + box_item.x_max) * 0.5;
    let cy = (box_item.y_min + box_item.y_max) * 0.5;
    let x2 = box_item.x_max;
    let y2 = box_item.y_max;
    [
        (ResizeHandle::Nw, Point { x, y }),
        (ResizeHandle::N, Point { x: cx, y }),
        (ResizeHandle::Ne, Point { x: x2, y }),
        (ResizeHandle::E, Point { x: x2, y: cy }),
        (ResizeHandle::Se, Point { x: x2, y: y2 }),
        (ResizeHandle::S, Point { x: cx, y: y2 }),
        (ResizeHandle::Sw, Point { x, y: y2 }),
        (ResizeHandle::W, Point { x, y: cy }),
    ]
}

fn draw_dashed_rect(painter: &egui::Painter, rect: Rect, stroke: Stroke, dash: f32, gap: f32) {
    let edges = [
        [rect.left_top(), rect.right_top()],
        [rect.right_top(), rect.right_bottom()],
        [rect.right_bottom(), rect.left_bottom()],
        [rect.left_bottom(), rect.left_top()],
    ];
    for edge in edges {
        painter.add(Shape::dashed_line(&edge, stroke, dash, gap));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn show_canvas_panel(
    ui: &mut Ui,
    rect: Rect,
    image: Option<&ProjectImage>,
    texture_lookup: Option<TextureLookup<'_>>,
    visible_index: Option<usize>,
    visible_count: usize,
    can_step: bool,
    can_edit: bool,
    inference_busy: bool,
    class_names: &[String],
    selected_annotation_id: &mut Option<String>,
    tool: &mut Tool,
    gesture: &mut Option<Gesture>,
    zoom: &mut f32,
    pan: &mut Vec2,
    zoom_locked: &mut bool,
    show_box_labels: &mut bool,
    show_crosshair: &mut bool,
    show_shortcuts: &mut bool,
    space_held: bool,
    save_status: &SaveStatus,
) -> Option<CanvasAction> {
    let mut action = None;
    let mut canvas_ui = ui.new_child(egui::UiBuilder::new().max_rect(rect));

    panel_frame().show(&mut canvas_ui, |ui| {
        ui.set_min_size(rect.size() - vec2(2.0, 2.0));
        let Some(image) = image else {
            let (stage_rect, _) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
            ui.painter()
                .rect_filled(stage_rect, CornerRadius::same(6), PANEL_INSET);
            let mut empty_ui = ui.new_child(egui::UiBuilder::new().max_rect(stage_rect));
            if empty_state(
                &mut empty_ui,
                icons::CROSSHAIR,
                "Nhập thư mục ảnh hoặc trích xuất từ video để bắt đầu gán nhãn",
                Some("Nhập ảnh"),
            ) {
                action = Some(CanvasAction::ImportImages);
            }
            return;
        };

        let pending_ai_count = image
            .annotations
            .iter()
            .filter(|a| a.source == "ai" && a.review_status == "needs_review")
            .count();
        let pending_neg_count = image
            .negative_candidates
            .iter()
            .filter(|c| c.review_status == "needs_review")
            .count();

        // Top canvas toolbar
        let toolbar_h = 38.0;
        let (tb_rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), toolbar_h), Sense::hover());
        ui.painter().line_segment(
            [tb_rect.left_bottom(), tb_rect.right_bottom()],
            Stroke::new(1.0, LINE_SOFT),
        );
        let mut tb_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(tb_rect.shrink2(vec2(8.0, 0.0)))
                .layout(Layout::left_to_right(Align::Center)),
        );
        tb_ui.spacing_mut().item_spacing.x = 5.0;

        if icon_button(&mut tb_ui, icons::ARROW_LEFT, "Ảnh trước (A)", can_step).clicked() {
            action = Some(CanvasAction::StepImage(-1));
        }
        let pos_text = match visible_index {
            Some(i) => format!(
                "{} / {}",
                format_vi_count(i + 1),
                format_vi_count(visible_count)
            ),
            None => format!("- / {}", format_vi_count(visible_count)),
        };
        tb_ui.label(
            egui::RichText::new(pos_text)
                .size(11.5)
                .color(TEXT_SECONDARY),
        );
        if icon_button(&mut tb_ui, icons::ARROW_RIGHT, "Ảnh kế tiếp (D)", can_step).clicked()
        {
            action = Some(CanvasAction::StepImage(1));
        }

        tb_ui.add_space(6.0);
        if pending_ai_count > 0 {
            if styled_button(
                &mut tb_ui,
                Some(icons::CHECK),
                &format!("Duyệt tất cả ({pending_ai_count})"),
                ButtonTone::Primary,
                can_edit,
                false,
            )
            .clicked()
            {
                action = Some(CanvasAction::ReviewAllSuggestions(true));
            }
            if styled_button(
                &mut tb_ui,
                Some(icons::BAN),
                "Loại tất cả",
                ButtonTone::Danger,
                can_edit,
                false,
            )
            .clicked()
            {
                action = Some(CanvasAction::ReviewAllSuggestions(false));
            }
        }

        let is_reviewed = image.status == "reviewed";
        let can_mark_reviewed =
            can_edit && (is_reviewed || (pending_ai_count == 0 && pending_neg_count == 0));
        let rev_tone = if is_reviewed {
            ButtonTone::Primary
        } else {
            ButtonTone::Secondary
        };
        if styled_button(
            &mut tb_ui,
            Some(if is_reviewed {
                icons::CIRCLE_CHECK
            } else {
                icons::CHECK
            }),
            "Đã review",
            rev_tone,
            can_mark_reviewed,
            false,
        )
        .on_hover_text("Đánh dấu đã review (Enter)")
        .clicked()
        {
            action = Some(CanvasAction::MarkReviewed);
        }

        if icon_button(
            &mut tb_ui,
            icons::TRASH_2,
            "Xóa ảnh vào Thùng rác (Shift+Delete)",
            !inference_busy,
        )
        .clicked()
        {
            action = Some(CanvasAction::DeleteCurrentImage);
        }

        tb_ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if icon_button(ui, icons::CIRCLE_HELP, "Phím tắt (?)", true).clicked() {
                *show_shortcuts = !*show_shortcuts;
            }
            if icon_button(
                ui,
                if *zoom_locked {
                    icons::LOCK
                } else {
                    icons::UNLOCK
                },
                if *zoom_locked {
                    "Đang khóa zoom khi chuyển ảnh"
                } else {
                    "Khóa zoom khi chuyển ảnh"
                },
                true,
            )
            .clicked()
            {
                *zoom_locked = !*zoom_locked;
            }
            if icon_button(ui, icons::MAXIMIZE_2, "Vừa khung (0)", true).clicked() {
                *zoom = 1.0;
                *pan = Vec2::ZERO;
            }
            if icon_button(ui, icons::ZOOM_IN, "Phóng to (+)", *zoom < MAX_ZOOM).clicked() {
                *zoom = (*zoom * ZOOM_STEP).clamp(MIN_ZOOM, MAX_ZOOM);
            }
            ui.label(
                egui::RichText::new(format!("{}%", (*zoom * 100.0).round() as u32))
                    .size(11.5)
                    .color(TEXT_SECONDARY),
            );
            if icon_button(ui, icons::ZOOM_OUT, "Thu nhỏ (-)", *zoom > MIN_ZOOM).clicked() {
                *zoom = (*zoom / ZOOM_STEP).clamp(MIN_ZOOM, MAX_ZOOM);
            }
            if icon_button(ui, icons::CROSSHAIR, "Đường gióng khi vẽ", true).clicked() {
                *show_crosshair = !*show_crosshair;
            }
            if icon_button(
                ui,
                if *show_box_labels {
                    icons::EYE
                } else {
                    icons::EYE_OFF
                },
                "Ẩn/hiện nhãn box (H)",
                true,
            )
            .clicked()
            {
                *show_box_labels = !*show_box_labels;
            }
        });

        // Canvas stage + bottom footer
        let footer_h = 26.0;
        let stage_h = (ui.available_height() - footer_h).max(100.0);
        let (stage_rect, stage_resp) =
            ui.allocate_exact_size(vec2(ui.available_width(), stage_h), Sense::click_and_drag());
        ui.painter()
            .rect_filled(stage_rect, CornerRadius::ZERO, PANEL_INSET);

        match texture_lookup {
            Some(TextureLookup::Loading) | None => {
                ui.painter().text(
                    stage_rect.center(),
                    Align2::CENTER_CENTER,
                    "Đang tải ảnh...",
                    egui::FontId::new(13.0, theme::font_medium()),
                    TEXT_MUTED,
                );
            }
            Some(TextureLookup::Error(err)) => {
                let mut err_ui = ui.new_child(egui::UiBuilder::new().max_rect(stage_rect));
                if empty_state(&mut err_ui, icons::FILE_IMAGE, err, Some("Thử tải lại")) {
                    action = Some(CanvasAction::RefreshPreview);
                }
            }
            Some(TextureLookup::Ready(loaded)) => {
                let size_mismatch = loaded.width != image.width || loaded.height != image.height;
                let img_w = loaded.width as f32;
                let img_h = loaded.height as f32;
                let fit_scale = (stage_rect.width() / img_w).min(stage_rect.height() / img_h);

                // Mouse wheel zoom around pointer (use discrete raw wheel events, not smooth_scroll_delta).
                if stage_resp.hovered() {
                    let wheel_factor = ui.input(|i| {
                        let mut factor = 1.0_f32;
                        for ev in &i.events {
                            if let egui::Event::MouseWheel { unit, delta, .. } = ev
                                && delta.y.abs() > 1e-4
                            {
                                factor *= wheel_zoom_factor(*unit, delta.y);
                            }
                        }
                        factor
                    });
                    if (wheel_factor - 1.0).abs() > 1e-4 {
                        let next_zoom = (*zoom * wheel_factor).clamp(MIN_ZOOM, MAX_ZOOM);
                        if (next_zoom - *zoom).abs() > f32::EPSILON {
                            let pointer = ui
                                .input(|i| i.pointer.hover_pos())
                                .unwrap_or(stage_rect.center());
                            let mx = pointer.x - stage_rect.center().x;
                            let my = pointer.y - stage_rect.center().y;
                            let ratio = next_zoom / *zoom;
                            pan.x = mx - (mx - pan.x) * ratio;
                            pan.y = my - (my - pan.y) * ratio;
                            *zoom = next_zoom;
                        }
                    }
                }

                let total_scale = (fit_scale * *zoom).max(0.01);
                let disp_size = vec2(img_w * total_scale, img_h * total_scale);
                let img_rect = Rect::from_center_size(stage_rect.center() + *pan, disp_size);

                let to_screen = |pt: Point| -> Pos2 {
                    pos2(
                        img_rect.left() + (pt.x as f32) * total_scale,
                        img_rect.top() + (pt.y as f32) * total_scale,
                    )
                };
                let to_image = |s: Pos2| -> Point {
                    Point {
                        x: clamp_f64(
                            ((s.x - img_rect.left()) / total_scale) as f64,
                            0.0,
                            loaded.width as f64,
                        ),
                        y: clamp_f64(
                            ((s.y - img_rect.top()) / total_scale) as f64,
                            0.0,
                            loaded.height as f64,
                        ),
                    }
                };

                // Clip all rendering to stage_rect
                let painter = ui.painter().with_clip_rect(stage_rect);
                painter.image(
                    loaded.texture.id(),
                    img_rect,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );

                // Pointer interaction
                let pointer_pos = ui.input(|i| i.pointer.interact_pos().or(i.pointer.hover_pos()));
                let right_down = ui.input(|i| i.pointer.button_pressed(PointerButton::Secondary));
                let middle_down = ui.input(|i| i.pointer.button_pressed(PointerButton::Middle));
                let primary_down = ui.input(|i| i.pointer.button_pressed(PointerButton::Primary));
                let primary_released =
                    ui.input(|i| i.pointer.button_released(PointerButton::Primary));
                let any_released = ui.input(|i| {
                    i.pointer.button_released(PointerButton::Primary)
                        || i.pointer.button_released(PointerButton::Secondary)
                        || i.pointer.button_released(PointerButton::Middle)
                });

                let pan_mode = space_held || matches!(*tool, Tool::Pan);

                if stage_resp.hovered() && (right_down || middle_down || (primary_down && pan_mode))
                {
                    if let Some(pos) = pointer_pos {
                        *gesture = Some(Gesture::Pan {
                            start_screen: pos,
                            initial_pan: *pan,
                        });
                    }
                } else if !size_mismatch
                    && can_edit
                    && stage_resp.hovered()
                    && primary_down
                    && let Some(pos) = pointer_pos
                {
                    let img_pt = to_image(pos);

                    // 1. Check resize handles on currently selected box
                    let mut hit_handle: Option<(Annotation, ResizeHandle)> = None;
                    if let Some(sel_id) = selected_annotation_id.as_deref()
                        && let Some(sel_ann) = image
                            .annotations
                            .iter()
                            .find(|a| a.id == sel_id && a.review_status != "rejected")
                    {
                        for (h, hp) in handle_positions(sel_ann) {
                            if to_screen(hp).distance(pos) <= 8.0 {
                                hit_handle = Some((sel_ann.clone(), h));
                                break;
                            }
                        }
                    }

                    if let Some((orig, h)) = hit_handle {
                        *gesture = Some(Gesture::Resize {
                            original: orig,
                            current: img_pt,
                            handle: h,
                        });
                    } else {
                        let tol = (2.0 / total_scale) as f64;
                        let hits = boxes_at(&image.annotations, img_pt, tol);
                        match *tool {
                            Tool::Draw(class_id) => {
                                let click_box_id = hits.first().map(|b| b.id.clone());
                                *gesture = Some(Gesture::Draw {
                                    start: img_pt,
                                    current: img_pt,
                                    class_id,
                                    start_screen: pos,
                                    click_box_id,
                                });
                            }
                            Tool::Select => {
                                if let Some(&first) = hits.first() {
                                    let cycle_id = if selected_annotation_id.as_deref()
                                        == Some(first.id.as_str())
                                        && hits.len() > 1
                                    {
                                        Some(hits[1].id.clone())
                                    } else {
                                        None
                                    };
                                    let target = if let Some(sel_id) =
                                        selected_annotation_id.as_deref()
                                        && let Some(found) = hits.iter().find(|b| b.id == sel_id)
                                    {
                                        (*found).clone()
                                    } else {
                                        *selected_annotation_id = Some(first.id.clone());
                                        first.clone()
                                    };
                                    *gesture = Some(Gesture::Move {
                                        start: img_pt,
                                        current: img_pt,
                                        original: target,
                                        start_screen: pos,
                                        cycle_id,
                                    });
                                } else {
                                    *selected_annotation_id = None;
                                }
                            }
                            Tool::Pan => {}
                        }
                    }
                }

                // Update active gesture during drag
                if let Some(pos) = pointer_pos {
                    match gesture.as_mut() {
                        Some(Gesture::Pan {
                            start_screen,
                            initial_pan,
                        }) => {
                            *pan = *initial_pan + (pos - *start_screen);
                        }
                        Some(Gesture::Draw { current, .. }) => {
                            *current = to_image(pos);
                        }
                        Some(Gesture::Move { current, .. }) => {
                            *current = to_image(pos);
                        }
                        Some(Gesture::Resize { current, .. }) => {
                            *current = to_image(pos);
                        }
                        None => {}
                    }
                }

                // Finish active gesture on release
                if any_released && let Some(done) = gesture.take() {
                    match done {
                        Gesture::Pan { .. } => {}
                        Gesture::Draw {
                            start,
                            current,
                            class_id,
                            start_screen,
                            click_box_id,
                        } if primary_released => {
                            let end_screen = pointer_pos.unwrap_or(start_screen);
                            let x_min = start.x.min(current.x);
                            let y_min = start.y.min(current.y);
                            let x_max = start.x.max(current.x);
                            let y_max = start.y.max(current.y);
                            if end_screen.distance(start_screen) < 3.0 {
                                *selected_annotation_id = click_box_id;
                            } else if (x_max - x_min) >= 1.0 && (y_max - y_min) >= 1.0 {
                                let new_id = uuid::Uuid::new_v4().to_string();
                                let mut next = image.annotations.clone();
                                next.push(Annotation {
                                    id: new_id,
                                    class_id,
                                    x_min,
                                    y_min,
                                    x_max,
                                    y_max,
                                    confidence: None,
                                    source: "manual".to_owned(),
                                    review_status: "reviewed".to_owned(),
                                    source_model_id: None,
                                    checkpoint_sha256: None,
                                });
                                // Keep selection empty after drawing so switching class shortcuts starts the next box cleanly.
                                *selected_annotation_id = None;
                                action = Some(CanvasAction::CommitAnnotations(next, None));
                            }
                        }
                        Gesture::Move {
                            start,
                            current,
                            original,
                            start_screen,
                            cycle_id,
                        } if primary_released => {
                            let end_screen = pointer_pos.unwrap_or(start_screen);
                            if end_screen.distance(start_screen) < 3.0 {
                                if let Some(next_id) = cycle_id {
                                    *selected_annotation_id = Some(next_id);
                                }
                            } else {
                                let moved = move_box(
                                    &original,
                                    start,
                                    current,
                                    loaded.width as f64,
                                    loaded.height as f64,
                                );
                                if moved != original {
                                    let next: Vec<Annotation> = image
                                        .annotations
                                        .iter()
                                        .map(|a| {
                                            if a.id == moved.id {
                                                moved.clone()
                                            } else {
                                                a.clone()
                                            }
                                        })
                                        .collect();
                                    action = Some(CanvasAction::CommitAnnotations(next, None));
                                }
                            }
                        }
                        Gesture::Resize {
                            original,
                            current,
                            handle,
                        } if primary_released => {
                            let resized = resize_box(
                                &original,
                                handle,
                                current,
                                loaded.width as f64,
                                loaded.height as f64,
                            );
                            if resized != original {
                                let next: Vec<Annotation> = image
                                    .annotations
                                    .iter()
                                    .map(|a| {
                                        if a.id == resized.id {
                                            resized.clone()
                                        } else {
                                            a.clone()
                                        }
                                    })
                                    .collect();
                                action = Some(CanvasAction::CommitAnnotations(next, None));
                            }
                        }
                        _ => {}
                    }
                }

                // Cursor icon feedback
                if stage_resp.hovered() {
                    let cursor = if matches!(gesture, Some(Gesture::Pan { .. })) {
                        CursorIcon::Grabbing
                    } else if pan_mode {
                        CursorIcon::Grab
                    } else if let Some(Gesture::Resize { handle, .. }) = gesture {
                        handle.cursor_icon()
                    } else if matches!(*tool, Tool::Draw(_)) {
                        CursorIcon::Crosshair
                    } else {
                        let mut hover_cursor = CursorIcon::Default;
                        if let Some(pos) = pointer_pos
                            && let Some(sel_id) = selected_annotation_id.as_deref()
                            && let Some(sel_ann) = image
                                .annotations
                                .iter()
                                .find(|a| a.id == sel_id && a.review_status != "rejected")
                        {
                            for (h, hp) in handle_positions(sel_ann) {
                                if to_screen(hp).distance(pos) <= 8.0 {
                                    hover_cursor = h.cursor_icon();
                                    break;
                                }
                            }
                        }
                        hover_cursor
                    };
                    ui.ctx().set_cursor_icon(cursor);
                }

                // Compute live preview of annotations during move/resize
                if !size_mismatch {
                    for ann in &image.annotations {
                        if ann.review_status == "rejected" {
                            continue;
                        }
                        let effective = match gesture {
                            Some(Gesture::Move {
                                start,
                                current,
                                original,
                                ..
                            }) if original.id == ann.id => move_box(
                                original,
                                *start,
                                *current,
                                loaded.width as f64,
                                loaded.height as f64,
                            ),
                            Some(Gesture::Resize {
                                original,
                                current,
                                handle,
                            }) if original.id == ann.id => resize_box(
                                original,
                                *handle,
                                *current,
                                loaded.width as f64,
                                loaded.height as f64,
                            ),
                            _ => ann.clone(),
                        };

                        let color = class_color(effective.class_id);
                        let is_selected =
                            selected_annotation_id.as_deref() == Some(effective.id.as_str());
                        let box_rect = Rect::from_min_max(
                            to_screen(Point {
                                x: effective.x_min,
                                y: effective.y_min,
                            }),
                            to_screen(Point {
                                x: effective.x_max,
                                y: effective.y_max,
                            }),
                        );
                        let fill_alpha = if is_selected { 42 } else { 15 };
                        let fill = Color32::from_rgba_unmultiplied(
                            color.r(),
                            color.g(),
                            color.b(),
                            fill_alpha,
                        );
                        painter.rect_filled(box_rect, CornerRadius::ZERO, fill);

                        let stroke = Stroke::new(if is_selected { 2.5 } else { 2.0 }, color);
                        if effective.source == "ai" {
                            draw_dashed_rect(&painter, box_rect, stroke, 7.0, 4.0);
                        } else {
                            painter.rect_stroke(
                                box_rect,
                                CornerRadius::ZERO,
                                stroke,
                                StrokeKind::Inside,
                            );
                        }

                        if *show_box_labels {
                            let base = class_name_for(class_names, effective.class_id);
                            let tag = match effective.confidence {
                                Some(c) if effective.source == "ai" => {
                                    format!("{base} {}%", (c * 100.0).round() as u32)
                                }
                                _ => base,
                            };
                            let galley = painter.layout_no_wrap(
                                tag,
                                egui::FontId::new(11.0, theme::font_semibold()),
                                Color32::from_rgb(0x0f, 0x12, 0x16),
                            );
                            let tag_h = galley.size().y + 4.0;
                            let tag_w = galley.size().x + 10.0;
                            let tag_y = (box_rect.top() - tag_h).max(img_rect.top());
                            let tag_rect = Rect::from_min_size(
                                pos2(box_rect.left(), tag_y),
                                vec2(tag_w, tag_h),
                            );
                            painter.rect_filled(tag_rect, CornerRadius::same(2), color);
                            painter.galley(
                                tag_rect.min + vec2(5.0, 2.0),
                                galley,
                                Color32::from_rgb(0x0f, 0x12, 0x16),
                            );
                        }

                        if is_selected {
                            for (_, hp) in handle_positions(&effective) {
                                let center = to_screen(hp);
                                let hrect = Rect::from_center_size(center, vec2(9.0, 9.0));
                                painter.rect(
                                    hrect,
                                    CornerRadius::same(2),
                                    Color32::from_rgb(0xf7, 0xf9, 0xfc),
                                    Stroke::new(1.5, color),
                                    StrokeKind::Inside,
                                );
                            }
                        }
                    }

                    // Draft box while drawing
                    if let Some(Gesture::Draw {
                        start,
                        current,
                        class_id,
                        ..
                    }) = gesture
                    {
                        let r = Rect::from_two_pos(to_screen(*start), to_screen(*current));
                        let col = class_color(*class_id);
                        painter.rect_filled(
                            r,
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 30),
                        );
                        draw_dashed_rect(&painter, r, Stroke::new(2.0, col), 7.0, 4.0);
                    }

                    // Crosshair guides in Draw mode
                    if *show_crosshair
                        && matches!(*tool, Tool::Draw(_))
                        && !pan_mode
                        && stage_resp.hovered()
                        && let Some(pos) = pointer_pos
                        && img_rect.contains(pos)
                    {
                        let guide_stroke = Stroke::new(
                            1.0,
                            Color32::from_rgba_unmultiplied(0x8b, 0xc0, 0xfa, 145),
                        );
                        painter.add(Shape::dashed_line(
                            &[pos2(img_rect.left(), pos.y), pos2(img_rect.right(), pos.y)],
                            guide_stroke,
                            5.0,
                            4.0,
                        ));
                        painter.add(Shape::dashed_line(
                            &[pos2(pos.x, img_rect.top()), pos2(pos.x, img_rect.bottom())],
                            guide_stroke,
                            5.0,
                            4.0,
                        ));
                    }
                } else {
                    painter.text(
                        stage_rect.center(),
                        Align2::CENTER_CENTER,
                        "Kích thước ảnh trên đĩa khác dự án",
                        egui::FontId::new(13.0, theme::font_semibold()),
                        DANGER,
                    );
                }
            }
        }

        // Bottom canvas footer
        let (foot_rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), footer_h), Sense::hover());
        ui.painter().line_segment(
            [foot_rect.left_top(), foot_rect.right_top()],
            Stroke::new(1.0, LINE_SOFT),
        );
        let mut foot_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(foot_rect.shrink2(vec2(10.0, 0.0)))
                .layout(Layout::left_to_right(Align::Center)),
        );
        foot_ui.label(
            egui::RichText::new(format!(
                "{} · {}×{} px · {} box",
                image.file_name(),
                image.width,
                image.height,
                image.active_box_count()
            ))
            .size(11.0)
            .color(TEXT_MUTED),
        );
        foot_ui.with_layout(
            Layout::right_to_left(Align::Center),
            |ui| match save_status {
                SaveStatus::Saved => {
                    ui.label(egui::RichText::new("Đã lưu").size(11.0).color(OK));
                }
                SaveStatus::Saving => {
                    ui.label(egui::RichText::new("Đang lưu...").size(11.0).color(BLUE));
                }
                SaveStatus::Error(err) => {
                    if styled_button(ui, None, "Thử lại", ButtonTone::Secondary, true, false)
                        .clicked()
                    {
                        action = Some(CanvasAction::RetrySave);
                    }
                    ui.label(egui::RichText::new(err).size(11.0).color(DANGER));
                }
            },
        );
    });

    if *show_shortcuts {
        show_shortcuts_modal(ui.ctx(), show_shortcuts);
    }

    action
}

fn show_shortcuts_modal(ctx: &egui::Context, open: &mut bool) {
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        *open = false;
        return;
    }
    let screen = ctx.content_rect();
    egui::Area::new(Id::unique("shortcuts_backdrop"))
        .fixed_pos(screen.min)
        .order(egui::Order::Middle)
        .show(ctx, |ui| {
            let resp = ui.allocate_response(screen.size(), Sense::click());
            ui.painter()
                .rect_filled(screen, CornerRadius::ZERO, Color32::from_black_alpha(140));
            if resp.clicked() {
                *open = false;
            }
        });

    egui::Window::new("Phím tắt")
        .collapsible(false)
        .resizable(false)
        .title_bar(false)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .fixed_size(vec2(390.0, 0.0))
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
                ui.label(theme::semibold_text("Phím tắt gán nhãn", 14.0, TEXT));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icon_button(ui, icons::X, "Đóng", true).clicked() {
                        *open = false;
                    }
                });
            });
            ui.add_space(10.0);
            egui::Grid::new("label_shortcuts_grid")
                .num_columns(2)
                .spacing(vec2(16.0, 6.0))
                .show(ui, |ui| {
                    for (key, desc) in SHORTCUT_ROWS {
                        Frame::new()
                            .fill(BLUE_SOFT)
                            .stroke(Stroke::new(1.0, BLUE_BORDER))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(7, 2))
                            .show(ui, |ui| {
                                ui.label(theme::medium_text(*key, 11.0, TEXT));
                            });
                        ui.label(egui::RichText::new(*desc).size(11.5).color(TEXT_SECONDARY));
                        ui.end_row();
                    }
                });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheel_zoom_steps_are_gentle_and_bounded() {
        let up_one = wheel_zoom_factor(egui::MouseWheelUnit::Line, 3.0);
        assert!((up_one - 1.15).abs() < 1e-4);
        let down_one = wheel_zoom_factor(egui::MouseWheelUnit::Line, -3.0);
        assert!((down_one - (1.0 / 1.15)).abs() < 1e-4);
        let huge = wheel_zoom_factor(egui::MouseWheelUnit::Line, 30.0);
        assert!(huge <= 1.15_f32.powf(2.0) + 1e-4);
    }
}
