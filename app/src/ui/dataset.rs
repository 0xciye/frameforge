use egui::{Margin, Rect, Ui, vec2};

use crate::icons;
use crate::theme::{self, SPLITTER_SIZE, TEXT, TEXT_SECONDARY};
use crate::ui::widgets::{
    ButtonTone, chip, empty_state, icon_button, panel_frame, panel_heading, styled_button,
};

pub struct DatasetShellState {
    pub split_preset: usize,
    pub negative_preset: usize,
    pub advanced_open: bool,
    pub seed: u32,
}

impl Default for DatasetShellState {
    fn default() -> Self {
        Self {
            split_preset: 0,
            negative_preset: 2,
            advanced_open: false,
            seed: 42,
        }
    }
}

pub fn show_dataset_tab(ui: &mut Ui, state: &mut DatasetShellState) {
    let outer = ui.available_rect_before_wrap().shrink2(vec2(8.0, 7.0));
    if outer.width() < 260.0 || outer.height() < 160.0 {
        return;
    }

    let summary_w = 360.0_f32.min(outer.width() * 0.42);
    let left_w = (outer.width() - summary_w - SPLITTER_SIZE).max(240.0);
    let left_rect = Rect::from_min_size(outer.min, vec2(left_w, outer.height()));
    let right_rect = Rect::from_min_size(
        egui::pos2(left_rect.right() + SPLITTER_SIZE, outer.top()),
        vec2(summary_w, outer.height()),
    );

    let mut left_ui = ui.new_child(egui::UiBuilder::new().max_rect(left_rect));
    panel_frame().show(&mut left_ui, |ui| {
        ui.set_min_size(left_rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Cài đặt Dataset YOLO", None, |_| {});
        egui::ScrollArea::vertical()
            .id_salt("dataset_settings_scroll")
            .show(ui, |ui| {
                egui::Frame::new()
                    .inner_margin(Margin::symmetric(14, 12))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 10.0;
                        ui.label(theme::semibold_text("Chia tập", 12.5, TEXT));
                        let presets = ["80/10/10", "70/20/10", "70/15/15", "90/10/0", "Tùy chỉnh"];
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                            for (idx, p) in presets.iter().enumerate() {
                                if chip(ui, p, state.split_preset == idx).clicked() {
                                    state.split_preset = idx;
                                }
                            }
                        });

                        ui.separator();
                        ui.label(theme::semibold_text("Ảnh trống tối đa", 12.5, TEXT));
                        let negs = ["0%", "5%", "10%", "25%", "Tất cả"];
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                            for (idx, n) in negs.iter().enumerate() {
                                if chip(ui, n, state.negative_preset == idx).clicked() {
                                    state.negative_preset = idx;
                                }
                            }
                        });

                        ui.separator();
                        ui.horizontal(|ui| {
                            let chev = if state.advanced_open {
                                icons::CHEVRON_DOWN
                            } else {
                                icons::CHEVRON_RIGHT
                            };
                            if icon_button(ui, chev, "Mở cài đặt nâng cao", true).clicked() {
                                state.advanced_open = !state.advanced_open;
                            }
                            ui.label(theme::semibold_text("Nâng cao", 12.5, TEXT));
                        });
                        if state.advanced_open {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Seed").size(12.0).color(TEXT_SECONDARY),
                                );
                                ui.add(egui::DragValue::new(&mut state.seed).speed(1.0));
                            });
                        }
                    });
            });
    });

    let mut right_ui = ui.new_child(egui::UiBuilder::new().max_rect(right_rect));
    panel_frame().show(&mut right_ui, |ui| {
        ui.set_min_size(right_rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Tổng kết xuất", None, |_| {});
        let footer_h = 56.0;
        let body_h = (ui.available_height() - footer_h).max(80.0);
        let (body_rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), body_h), egui::Sense::hover());
        let mut body_ui = ui.new_child(egui::UiBuilder::new().max_rect(body_rect));
        empty_state(
            &mut body_ui,
            icons::DATABASE,
            "Mở dự án đã có nhãn để kiểm tra và xuất YOLO",
            None,
        );

        let (foot_rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), footer_h), egui::Sense::hover());
        ui.painter().rect_filled(
            foot_rect,
            egui::CornerRadius::ZERO,
            egui::Color32::from_rgb(0x1d, 0x1e, 0x21),
        );
        ui.painter().line_segment(
            [foot_rect.left_top(), foot_rect.right_top()],
            egui::Stroke::new(1.0, theme::LINE_SOFT),
        );
        let mut foot_ui =
            ui.new_child(egui::UiBuilder::new().max_rect(foot_rect.shrink2(vec2(12.0, 12.0))));
        styled_button(
            &mut foot_ui,
            Some(icons::DOWNLOAD),
            "Xuất 0 ảnh",
            ButtonTone::Primary,
            false,
            true,
        );
    });
}
