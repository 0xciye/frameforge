use egui::{CornerRadius, Margin, Sense, Stroke, StrokeKind, Ui, vec2};

use crate::icons;
use crate::theme::{self, BLUE_BORDER, BLUE_SOFT, LINE_SOFT, TEXT, TEXT_MUTED, TEXT_SECONDARY};
use crate::ui::widgets::{
    ButtonTone, chip, confirm_modal, crop_preview_box, error_banner, inset_frame, panel_frame,
    panel_heading, styled_button, styled_slider, toggle_switch,
};

pub struct WidgetGalleryState {
    pub vietnamese_input: String,
    pub search_input: String,
    pub selected_option: usize,
    pub slider_value: u32,
    pub toggle_a: bool,
    pub toggle_b: bool,
    pub selected_chip: usize,
    pub selected_row: usize,
    pub show_error: bool,
    pub show_modal: bool,
    pub last_event: String,
}

impl Default for WidgetGalleryState {
    fn default() -> Self {
        Self {
            vietnamese_input: "đầu người, thân người, vũ khí".to_owned(),
            search_input: String::new(),
            selected_option: 0,
            slider_value: 35,
            toggle_a: true,
            toggle_b: false,
            selected_chip: 1,
            selected_row: 0,
            show_error: true,
            show_modal: false,
            last_event: "Sẵn sàng kiểm tra giao diện N1".to_owned(),
        }
    }
}

pub fn show_widget_gallery(ui: &mut Ui, state: &mut WidgetGalleryState) {
    let outer = ui.available_rect_before_wrap().shrink2(vec2(10.0, 8.0));
    let mut area = ui.new_child(egui::UiBuilder::new().max_rect(outer));

    panel_frame().show(&mut area, |ui| {
        ui.set_min_size(outer.size() - vec2(2.0, 2.0));
        panel_heading(
            ui,
            "Trang mẫu giao diện · F12",
            Some(&state.last_event),
            |ui| {
                if styled_button(
                    ui,
                    Some(icons::ALERT_CIRCLE),
                    "Mở modal xác nhận",
                    ButtonTone::Secondary,
                    true,
                    false,
                )
                .clicked()
                {
                    state.show_modal = true;
                }
            },
        );

        egui::ScrollArea::vertical()
            .id_salt("widget_gallery_scroll")
            .show(ui, |ui| {
                egui::Frame::new()
                    .inner_margin(Margin::symmetric(16, 14))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 14.0;

                        if state.show_error
                            && error_banner(
                                ui,
                                "Mẫu thông báo lỗi: không nạp được GPU DirectML trên thiết bị này.",
                            )
                        {
                            state.show_error = false;
                            state.last_event = "Đã đóng thông báo lỗi mẫu".to_owned();
                        }

                        ui.columns(2, |cols| {
                            cols[0].spacing_mut().item_spacing.y = 10.0;
                            cols[0].label(theme::semibold_text("Font & gõ tiếng Việt", 13.0, TEXT));
                            inset_frame()
                                .inner_margin(Margin::same(10))
                                .show(&mut cols[0], |ui| {
                                    ui.label(theme::semibold_text(
                                        "ạ ả ấ ầ ẩ ẫ ậ ư ơ đ Ư Ơ Đ",
                                        15.0,
                                        TEXT,
                                    ));
                                    ui.label(
                                        egui::RichText::new("Inter · 13 px · 0123456789")
                                            .size(13.0)
                                            .color(TEXT_SECONDARY),
                                    );
                                    ui.add_space(6.0);
                                    ui.label(
                                        egui::RichText::new("Tên lớp").size(11.5).color(TEXT_MUTED),
                                    );
                                    ui.add(
                                        egui::TextEdit::singleline(&mut state.vietnamese_input)
                                            .desired_width(ui.available_width()),
                                    );
                                    ui.add_space(4.0);
                                    ui.label(
                                        egui::RichText::new("Tìm ảnh").size(11.5).color(TEXT_MUTED),
                                    );
                                    ui.add(
                                        egui::TextEdit::singleline(&mut state.search_input)
                                            .desired_width(ui.available_width())
                                            .hint_text("Nhập tên tệp hoặc #120"),
                                    );
                                });

                            cols[0].label(theme::semibold_text("Nút bấm & trạng thái", 13.0, TEXT));
                            cols[0].horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = vec2(8.0, 8.0);
                                if styled_button(
                                    ui,
                                    Some(icons::DOWNLOAD),
                                    "Xuất dataset",
                                    ButtonTone::Primary,
                                    true,
                                    false,
                                )
                                .clicked()
                                {
                                    state.last_event = "Đã bấm nút chính".to_owned();
                                }
                                if styled_button(
                                    ui,
                                    Some(icons::FOLDER_OPEN),
                                    "Chọn thư mục",
                                    ButtonTone::Secondary,
                                    true,
                                    false,
                                )
                                .clicked()
                                {
                                    state.last_event = "Đã bấm nút phụ".to_owned();
                                }
                                if styled_button(
                                    ui,
                                    Some(icons::TRASH_2),
                                    "Xóa ảnh",
                                    ButtonTone::Danger,
                                    true,
                                    false,
                                )
                                .clicked()
                                {
                                    state.show_modal = true;
                                }
                                styled_button(
                                    ui,
                                    Some(icons::SAVE),
                                    "Đã khóa",
                                    ButtonTone::Primary,
                                    false,
                                    false,
                                );
                            });

                            cols[0].label(theme::semibold_text("Danh sách ảo hóa", 13.0, TEXT));
                            inset_frame()
                                .inner_margin(Margin::same(6))
                                .show(&mut cols[0], |ui| {
                                    let rows = [
                                        ("train_crop_20260728_000020.png", "640 × 640 · Chưa xong"),
                                        ("train_crop_20260728_000027.png", "640 × 640 · Đã review"),
                                        ("train_crop_20260728_000031.png", "640 × 640 · Gợi ý AI"),
                                    ];
                                    for (idx, (name, meta)) in rows.iter().enumerate() {
                                        let (rect, resp) = ui.allocate_exact_size(
                                            vec2(ui.available_width(), 49.0),
                                            Sense::click(),
                                        );
                                        let selected = state.selected_row == idx;
                                        if resp.clicked() {
                                            state.selected_row = idx;
                                            state.last_event = format!("Đã chọn dòng {}", idx + 1);
                                        }
                                        let bg = if selected {
                                            BLUE_SOFT
                                        } else if resp.hovered() {
                                            egui::Color32::from_rgb(0x22, 0x24, 0x29)
                                        } else {
                                            egui::Color32::TRANSPARENT
                                        };
                                        let stroke = if selected {
                                            Stroke::new(1.0, BLUE_BORDER)
                                        } else {
                                            Stroke::new(1.0, LINE_SOFT)
                                        };
                                        ui.painter().rect(
                                            rect,
                                            CornerRadius::same(5),
                                            bg,
                                            stroke,
                                            StrokeKind::Inside,
                                        );
                                        let mut row_ui = ui.new_child(
                                            egui::UiBuilder::new()
                                                .max_rect(rect.shrink2(vec2(10.0, 6.0))),
                                        );
                                        row_ui.label(theme::medium_text(*name, 12.0, TEXT));
                                        row_ui.label(
                                            egui::RichText::new(*meta).size(11.0).color(TEXT_MUTED),
                                        );
                                    }
                                });

                            cols[1].spacing_mut().item_spacing.y = 10.0;
                            cols[1].label(theme::semibold_text(
                                "Điều khiển, chip & công tắc",
                                13.0,
                                TEXT,
                            ));
                            inset_frame()
                                .inner_margin(Margin::same(12))
                                .show(&mut cols[1], |ui| {
                                    ui.spacing_mut().item_spacing.y = 10.0;
                                    let modes = ["Theo video nguồn", "Theo đoạn 30 giây"];
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("Cách chia")
                                                .size(12.0)
                                                .color(TEXT_SECONDARY),
                                        );
                                        egui::ComboBox::from_id_salt("gallery_select")
                                            .selected_text(modes[state.selected_option])
                                            .width(180.0)
                                            .show_ui(ui, |ui| {
                                                for (i, m) in modes.iter().enumerate() {
                                                    ui.selectable_value(
                                                        &mut state.selected_option,
                                                        i,
                                                        *m,
                                                    );
                                                }
                                            });
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("Confidence")
                                                .size(12.0)
                                                .color(TEXT_SECONDARY),
                                        );
                                        styled_slider(ui, &mut state.slider_value, 1..=99, "%");
                                    });
                                    ui.horizontal_wrapped(|ui| {
                                        for (i, c) in
                                            ["80/10/10", "70/20/10", "70/15/15", "90/10/0"]
                                                .iter()
                                                .enumerate()
                                        {
                                            if chip(ui, c, state.selected_chip == i).clicked() {
                                                state.selected_chip = i;
                                            }
                                        }
                                    });
                                    toggle_switch(ui, &mut state.toggle_a, "Gộp ảnh gần giống");
                                    toggle_switch(ui, &mut state.toggle_b, "Bỏ ảnh mờ");
                                });

                            cols[1].label(theme::semibold_text(
                                "Khung viền Exact Center Crop",
                                13.0,
                                TEXT,
                            ));
                            inset_frame()
                                .inner_margin(Margin::same(12))
                                .show(&mut cols[1], |ui| {
                                    let (frame_rect, _) = ui.allocate_exact_size(
                                        vec2(ui.available_width(), 196.0),
                                        Sense::hover(),
                                    );
                                    let crop = egui::Rect::from_center_size(
                                        frame_rect.center(),
                                        vec2(172.0, 172.0),
                                    );
                                    crop_preview_box(ui, crop, "Vùng crop · 640 × 640 px");
                                });
                        });
                    });
            });
    });

    if let Some(confirmed) = confirm_modal(
        ui.ctx(),
        &mut state.show_modal,
        "Chuyển ảnh vào Thùng rác",
        "Ảnh và tệp JSON cạnh ảnh sẽ được chuyển vào Thùng rác hệ thống.",
        "Chuyển vào Thùng rác",
        "Hủy",
        true,
    ) {
        state.last_event = if confirmed {
            "Đã xác nhận modal mẫu".to_owned()
        } else {
            "Đã hủy modal mẫu".to_owned()
        };
    }
}
