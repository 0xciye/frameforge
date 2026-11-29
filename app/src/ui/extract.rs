use egui::{Align, CornerRadius, Id, Layout, Margin, Rect, Sense, Stroke, Ui, vec2};

use crate::icons;
use crate::theme::{
    self, BLUE_ICON, LINE_SOFT, PANEL_INSET, SPLITTER_SIZE, TEXT, TEXT_MUTED, TEXT_SECONDARY,
};
use crate::ui::widgets::{
    ButtonTone, chip, empty_state, horizontal_splitter, icon_button, panel_frame, panel_heading,
    styled_button, styled_slider, toggle_switch, vertical_splitter,
};

pub struct ExtractShellState {
    pub source_width: f32,
    pub settings_width: f32,
    pub gallery_height: f32,
    pub interval_value: u32,
    pub interval_unit: usize,
    pub filter_duplicates: bool,
    pub similarity_threshold: u32,
    pub filter_blurry: bool,
    pub blur_threshold: u32,
    pub crop_preset: u32,
    pub crop_mode: usize,
    pub image_format: usize,
}

impl Default for ExtractShellState {
    fn default() -> Self {
        Self {
            source_width: 226.0,
            settings_width: 320.0,
            gallery_height: 174.0,
            interval_value: 1,
            interval_unit: 1,
            filter_duplicates: true,
            similarity_threshold: 5,
            filter_blurry: true,
            blur_threshold: 60,
            crop_preset: 640,
            crop_mode: 0,
            image_format: 0,
        }
    }
}

pub fn show_extract_tab(ui: &mut Ui, state: &mut ExtractShellState, status_out: &mut String) {
    let outer = ui.available_rect_before_wrap().shrink2(vec2(8.0, 7.0));
    if outer.width() < 200.0 || outer.height() < 160.0 {
        return;
    }

    let max_gallery = (outer.height() - 220.0).max(110.0);
    state.gallery_height = state.gallery_height.clamp(110.0, max_gallery);
    let top_h = (outer.height() - state.gallery_height - SPLITTER_SIZE).max(180.0);

    let max_left = (outer.width() * 0.28).max(180.0);
    let max_right = (outer.width() * 0.34).max(260.0);
    state.source_width = state.source_width.clamp(180.0, max_left);
    state.settings_width = state.settings_width.clamp(260.0, max_right);
    let center_w =
        (outer.width() - state.source_width - state.settings_width - SPLITTER_SIZE * 2.0)
            .max(240.0);

    let left_rect = Rect::from_min_size(outer.min, vec2(state.source_width, top_h));
    let split_l = Rect::from_min_size(
        egui::pos2(left_rect.right(), outer.top()),
        vec2(SPLITTER_SIZE, top_h),
    );
    let center_rect = Rect::from_min_size(
        egui::pos2(split_l.right(), outer.top()),
        vec2(center_w, top_h),
    );
    let split_r = Rect::from_min_size(
        egui::pos2(center_rect.right(), outer.top()),
        vec2(SPLITTER_SIZE, top_h),
    );
    let right_rect = Rect::from_min_size(
        egui::pos2(split_r.right(), outer.top()),
        vec2((outer.right() - split_r.right()).max(200.0), top_h),
    );

    let split_h = Rect::from_min_size(
        egui::pos2(outer.left(), outer.top() + top_h),
        vec2(outer.width(), SPLITTER_SIZE),
    );
    let gallery_rect = Rect::from_min_size(
        egui::pos2(outer.left(), split_h.bottom()),
        vec2(outer.width(), (outer.bottom() - split_h.bottom()).max(90.0)),
    );

    let mut left_ui = ui.new_child(egui::UiBuilder::new().max_rect(left_rect));
    panel_frame().show(&mut left_ui, |ui| {
        ui.set_min_size(left_rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Nguồn media", Some("0 tệp · 0 đã chọn"), |ui| {
            if icon_button(ui, icons::PLUS, "Thêm media", true).clicked() {
                *status_out = "Chọn nguồn media sẽ nối với engine ở giai đoạn N5.".to_owned();
            }
        });
        egui::Frame::new()
            .inner_margin(Margin::symmetric(9, 8))
            .show(ui, |ui| {
                ui.columns(2, |cols| {
                    cols[0].spacing_mut().item_spacing.x = 5.0;
                    if styled_button(
                        &mut cols[0],
                        Some(icons::IMAGE_PLUS),
                        "Thêm tệp",
                        ButtonTone::Secondary,
                        true,
                        true,
                    )
                    .clicked()
                    {
                        *status_out = "Nhập tệp media sẽ nối ở giai đoạn N5.".to_owned();
                    }
                    if styled_button(
                        &mut cols[1],
                        Some(icons::FOLDER_PLUS),
                        "Thư mục",
                        ButtonTone::Secondary,
                        true,
                        true,
                    )
                    .clicked()
                    {
                        *status_out = "Nhập thư mục media sẽ nối ở giai đoạn N5.".to_owned();
                    }
                });
            });
        empty_state(
            ui,
            icons::FOLDER_OPEN,
            "Thêm video hoặc ảnh để bắt đầu",
            None,
        );
    });

    vertical_splitter(
        ui,
        Id::unique("extract_split_left"),
        split_l,
        &mut state.source_width,
        180.0..=max_left,
        false,
    );

    let mut center_ui = ui.new_child(egui::UiBuilder::new().max_rect(center_rect));
    panel_frame().show(&mut center_ui, |ui| {
        ui.set_min_size(center_rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Preview", None, |ui| {
            ui.label(
                egui::RichText::new("Chưa có nguồn")
                    .size(11.5)
                    .color(TEXT_MUTED),
            );
        });
        let player_h = 42.0;
        let stage_h = (ui.available_height() - player_h).max(80.0);
        let (stage_rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), stage_h), Sense::hover());
        ui.painter()
            .rect_filled(stage_rect, CornerRadius::ZERO, PANEL_INSET);
        let mut stage_ui = ui.new_child(egui::UiBuilder::new().max_rect(stage_rect));
        if empty_state(
            &mut stage_ui,
            icons::FILE_VIDEO_2,
            "Chọn video tối đa 4K hoặc ảnh để xem trước",
            Some("Thêm media"),
        ) {
            *status_out = "Chọn nguồn media sẽ nối ở giai đoạn N5.".to_owned();
        }

        let (bar_rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), player_h), Sense::hover());
        ui.painter().rect_filled(
            bar_rect,
            CornerRadius::ZERO,
            egui::Color32::from_rgb(0x1c, 0x1d, 0x20),
        );
        ui.painter().line_segment(
            [bar_rect.left_top(), bar_rect.right_top()],
            Stroke::new(1.0, LINE_SOFT),
        );
        let mut bar_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(bar_rect.shrink2(vec2(10.0, 0.0)))
                .layout(Layout::left_to_right(Align::Center)),
        );
        icon_button(&mut bar_ui, icons::PLAY, "Phát", false);
        icon_button(&mut bar_ui, icons::CHEVRON_LEFT, "Frame trước", false);
        icon_button(&mut bar_ui, icons::CHEVRON_RIGHT, "Frame sau", false);
        bar_ui.add_space(6.0);
        bar_ui.label(egui::RichText::new("0 / 0").size(11.0).color(TEXT_MUTED));
        bar_ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(egui::RichText::new("00:00.0").size(11.0).color(TEXT_MUTED));
        });
    });

    vertical_splitter(
        ui,
        Id::unique("extract_split_right"),
        split_r,
        &mut state.settings_width,
        260.0..=max_right,
        true,
    );

    let mut right_ui = ui.new_child(egui::UiBuilder::new().max_rect(right_rect));
    panel_frame().show(&mut right_ui, |ui| {
        ui.set_min_size(right_rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Cài đặt trích xuất", None, |ui| {
            ui.label(theme::icon_text(icons::SETTINGS_2, 14.0, TEXT_MUTED));
        });
        let footer_h = 54.0;
        let scroll_h = (ui.available_height() - footer_h).max(60.0);
        ui.allocate_ui_with_layout(
            vec2(ui.available_width(), scroll_h),
            Layout::top_down(Align::LEFT),
            |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("extract_settings_scroll")
                    .max_height(scroll_h)
                    .show(ui, |ui| {
                        egui::Frame::new()
                            .inner_margin(Margin::symmetric(12, 10))
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 8.0;
                                ui.label(theme::semibold_text("Lấy frame", 12.0, TEXT));
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new("Mỗi").size(11.5).color(TEXT_SECONDARY),
                                    );
                                    ui.add(
                                        egui::DragValue::new(&mut state.interval_value)
                                            .range(1..=3600)
                                            .speed(0.2),
                                    );
                                    let units = ["frame", "giây"];
                                    egui::ComboBox::from_id_salt("interval_unit_combo")
                                        .selected_text(units[state.interval_unit])
                                        .width(84.0)
                                        .show_ui(ui, |ui| {
                                            for (idx, u) in units.iter().enumerate() {
                                                ui.selectable_value(
                                                    &mut state.interval_unit,
                                                    idx,
                                                    *u,
                                                );
                                            }
                                        });
                                });
                                ui.separator();
                                ui.label(theme::semibold_text("Lọc ảnh", 12.0, TEXT));
                                toggle_switch(
                                    ui,
                                    &mut state.filter_duplicates,
                                    "Gộp ảnh gần giống",
                                );
                                if state.filter_duplicates {
                                    ui.horizontal(|ui| {
                                        ui.add_space(34.0);
                                        ui.label(
                                            egui::RichText::new("Độ khác biệt")
                                                .size(11.0)
                                                .color(TEXT_MUTED),
                                        );
                                        styled_slider(
                                            ui,
                                            &mut state.similarity_threshold,
                                            1..=30,
                                            "%",
                                        );
                                    });
                                }
                                toggle_switch(ui, &mut state.filter_blurry, "Bỏ ảnh mờ");
                                if state.filter_blurry {
                                    ui.horizontal(|ui| {
                                        ui.add_space(34.0);
                                        ui.label(
                                            egui::RichText::new("Độ nét")
                                                .size(11.0)
                                                .color(TEXT_MUTED),
                                        );
                                        styled_slider(ui, &mut state.blur_threshold, 0..=500, "");
                                    });
                                }

                                ui.separator();
                                ui.label(theme::semibold_text("Chế độ crop", 12.0, TEXT));
                                ui.horizontal(|ui| {
                                    for (idx, label) in ["Cắt giữa", "Lưới"].iter().enumerate()
                                    {
                                        if chip(ui, label, state.crop_mode == idx).clicked() {
                                            state.crop_mode = idx;
                                        }
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
                                    for preset in [192u32, 256, 320, 416, 512, 640] {
                                        if chip(
                                            ui,
                                            &preset.to_string(),
                                            state.crop_preset == preset,
                                        )
                                        .clicked()
                                        {
                                            state.crop_preset = preset;
                                        }
                                    }
                                });

                                ui.separator();
                                ui.label(theme::semibold_text("Định dạng", 12.0, TEXT));
                                ui.horizontal(|ui| {
                                    for (idx, fmt) in ["PNG", "JPG"].iter().enumerate() {
                                        if chip(ui, fmt, state.image_format == idx).clicked() {
                                            state.image_format = idx;
                                        }
                                    }
                                });
                            });
                    });
            },
        );

        let (foot_rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), footer_h), Sense::hover());
        ui.painter().rect_filled(
            foot_rect,
            CornerRadius::ZERO,
            egui::Color32::from_rgb(0x1d, 0x1e, 0x21),
        );
        ui.painter().line_segment(
            [foot_rect.left_top(), foot_rect.right_top()],
            Stroke::new(1.0, LINE_SOFT),
        );
        let mut foot_ui =
            ui.new_child(egui::UiBuilder::new().max_rect(foot_rect.shrink2(vec2(11.0, 10.0))));
        styled_button(
            &mut foot_ui,
            Some(icons::SCISSORS),
            "Trích xuất frame",
            ButtonTone::Primary,
            false,
            true,
        );
    });

    horizontal_splitter(
        ui,
        Id::unique("extract_split_gallery"),
        split_h,
        &mut state.gallery_height,
        110.0..=max_gallery,
        true,
    );

    let mut gal_ui = ui.new_child(egui::UiBuilder::new().max_rect(gallery_rect));
    panel_frame().show(&mut gal_ui, |ui| {
        ui.set_min_size(gallery_rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Gallery dự án", Some("0 ảnh"), |_| {});
        egui::Frame::new()
            .inner_margin(Margin::symmetric(12, 12))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(theme::icon_text(icons::FILE_IMAGE, 16.0, BLUE_ICON));
                    ui.label(
                        egui::RichText::new(
                            "Ảnh sau khi trích xuất hoặc nhập sẽ hiển thị tại đây.",
                        )
                        .size(12.0)
                        .color(TEXT_MUTED),
                    );
                });
            });
    });
}
