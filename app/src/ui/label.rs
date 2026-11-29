use egui::{Align, CornerRadius, Id, Layout, Margin, Rect, Sense, Stroke, Ui, vec2};

use crate::icons;
use crate::theme::{
    self, BLUE_ICON, LINE_SOFT, PANEL_INSET, SPLITTER_SIZE, TEXT, TEXT_MUTED, TEXT_SECONDARY,
};
use crate::ui::widgets::{
    ButtonTone, chip, empty_state, icon_button, panel_frame, panel_heading, styled_button,
    styled_slider, vertical_splitter,
};

pub struct LabelShellState {
    pub list_width: f32,
    pub search_query: String,
    pub active_filter: usize,
    pub confidence: u32,
    pub ai_panel_open: bool,
    pub show_labels: bool,
    pub lock_zoom: bool,
}

impl Default for LabelShellState {
    fn default() -> Self {
        Self {
            list_width: 240.0,
            search_query: String::new(),
            active_filter: 0,
            confidence: 35,
            ai_panel_open: true,
            show_labels: true,
            lock_zoom: false,
        }
    }
}

pub fn show_label_tab(ui: &mut Ui, state: &mut LabelShellState, status_out: &mut String) {
    let outer = ui.available_rect_before_wrap().shrink2(vec2(8.0, 7.0));
    if outer.width() < 260.0 || outer.height() < 160.0 {
        return;
    }

    let tools_w = 276.0;
    let max_list = (outer.width() * 0.32).max(200.0);
    state.list_width = state.list_width.clamp(190.0, max_list);
    let canvas_w = (outer.width() - state.list_width - tools_w - SPLITTER_SIZE * 2.0).max(240.0);

    let list_rect = Rect::from_min_size(outer.min, vec2(state.list_width, outer.height()));
    let split_rect = Rect::from_min_size(
        egui::pos2(list_rect.right(), outer.top()),
        vec2(SPLITTER_SIZE, outer.height()),
    );
    let canvas_rect = Rect::from_min_size(
        egui::pos2(split_rect.right(), outer.top()),
        vec2(canvas_w, outer.height()),
    );
    let tools_rect = Rect::from_min_size(
        egui::pos2(canvas_rect.right() + SPLITTER_SIZE, outer.top()),
        vec2(
            (outer.right() - canvas_rect.right() - SPLITTER_SIZE).max(200.0),
            outer.height(),
        ),
    );

    let mut list_ui = ui.new_child(egui::UiBuilder::new().max_rect(list_rect));
    panel_frame().show(&mut list_ui, |ui| {
        ui.set_min_size(list_rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Danh sách ảnh", Some("0 ảnh"), |_| {});
        egui::Frame::new()
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 7.0;
                ui.horizontal(|ui| {
                    ui.label(theme::icon_text(icons::SEARCH, 13.5, TEXT_MUTED));
                    ui.add(
                        egui::TextEdit::singleline(&mut state.search_query)
                            .desired_width(ui.available_width())
                            .hint_text("Tìm tên ảnh hoặc #N"),
                    );
                });
                let filters = ["Tất cả", "Chưa xong", "Đã review", "Gợi ý AI"];
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
                    for (idx, f) in filters.iter().enumerate() {
                        if chip(ui, f, state.active_filter == idx).clicked() {
                            state.active_filter = idx;
                        }
                    }
                });
            });
        empty_state(ui, icons::FILE_IMAGE, "Chưa có ảnh trong dự án", None);
    });

    vertical_splitter(
        ui,
        Id::unique("label_list_splitter"),
        split_rect,
        &mut state.list_width,
        190.0..=max_list,
        false,
    );

    let mut canvas_ui = ui.new_child(egui::UiBuilder::new().max_rect(canvas_rect));
    panel_frame().show(&mut canvas_ui, |ui| {
        ui.set_min_size(canvas_rect.size() - vec2(2.0, 2.0));
        let toolbar_h = 38.0;
        let (tb_rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), toolbar_h), Sense::hover());
        ui.painter().line_segment(
            [tb_rect.left_bottom(), tb_rect.right_bottom()],
            Stroke::new(1.0, LINE_SOFT),
        );
        let mut tb_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(tb_rect.shrink2(vec2(10.0, 0.0)))
                .layout(Layout::left_to_right(Align::Center)),
        );
        icon_button(&mut tb_ui, icons::MOUSE_POINTER_2, "Chọn (V)", true);
        icon_button(&mut tb_ui, icons::CROSSHAIR, "Vẽ box (W)", true);
        icon_button(&mut tb_ui, icons::UNDO_2, "Hoàn tác", false);
        icon_button(&mut tb_ui, icons::REDO_2, "Làm lại", false);
        tb_ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if icon_button(ui, icons::CIRCLE_HELP, "Phím tắt (?)", true).clicked() {
                *status_out = "Bảng phím tắt đầy đủ sẽ kết nối ở giai đoạn N4.".to_owned();
            }
            if icon_button(
                ui,
                if state.show_labels {
                    icons::EYE
                } else {
                    icons::EYE_OFF
                },
                "Ẩn/hiện nhãn (H)",
                true,
            )
            .clicked()
            {
                state.show_labels = !state.show_labels;
            }
            if icon_button(
                ui,
                if state.lock_zoom {
                    icons::LOCK
                } else {
                    icons::UNLOCK
                },
                "Khóa zoom",
                true,
            )
            .clicked()
            {
                state.lock_zoom = !state.lock_zoom;
            }
            ui.label(egui::RichText::new("100%").size(11.5).color(TEXT_MUTED));
        });

        let (stage_rect, _) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
        ui.painter()
            .rect_filled(stage_rect, CornerRadius::ZERO, PANEL_INSET);
        let mut stage_ui = ui.new_child(egui::UiBuilder::new().max_rect(stage_rect));
        if empty_state(
            &mut stage_ui,
            icons::CROSSHAIR,
            "Nhập thư mục ảnh hoặc trích xuất từ video để bắt đầu gán nhãn",
            Some("Nhập ảnh"),
        ) {
            *status_out = "Nhập thư mục ảnh sẽ nối ở giai đoạn N3.".to_owned();
        }
    });

    let mut tools_ui = ui.new_child(egui::UiBuilder::new().max_rect(tools_rect));
    panel_frame().show(&mut tools_ui, |ui| {
        ui.set_min_size(tools_rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Lớp & Gợi ý AI", None, |_| {});
        egui::Frame::new()
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                ui.label(theme::semibold_text("Lớp của dự án", 12.0, TEXT));
                ui.label(
                    egui::RichText::new("Chưa khai báo lớp")
                        .size(11.5)
                        .color(TEXT_MUTED),
                );
                if styled_button(
                    ui,
                    Some(icons::PLUS),
                    "Khai báo lớp",
                    ButtonTone::Secondary,
                    true,
                    true,
                )
                .clicked()
                {
                    *status_out = "Khai báo lớp sẽ nối với engine ở giai đoạn N4.".to_owned();
                }

                ui.separator();
                ui.horizontal(|ui| {
                    let chev = if state.ai_panel_open {
                        icons::CHEVRON_DOWN
                    } else {
                        icons::CHEVRON_RIGHT
                    };
                    if icon_button(ui, chev, "Thu gọn Gợi ý AI", true).clicked() {
                        state.ai_panel_open = !state.ai_panel_open;
                    }
                    ui.label(theme::icon_text(icons::SPARKLES, 13.5, BLUE_ICON));
                    ui.label(theme::semibold_text("Gợi ý AI", 12.0, TEXT));
                });
                if state.ai_panel_open {
                    if styled_button(
                        ui,
                        Some(icons::UPLOAD),
                        "Nhập model .onnx",
                        ButtonTone::Secondary,
                        true,
                        true,
                    )
                    .clicked()
                    {
                        *status_out = "Nhập model .onnx sẽ nối ở giai đoạn N4.".to_owned();
                    }
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Confidence")
                                .size(11.5)
                                .color(TEXT_SECONDARY),
                        );
                        styled_slider(ui, &mut state.confidence, 1..=99, "%");
                    });
                }
            });
    });
}
