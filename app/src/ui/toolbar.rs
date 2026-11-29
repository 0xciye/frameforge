use egui::{Align, Frame, Id, Layout, Margin, Popup, PopupCloseBehavior, Stroke, Ui};

use crate::backend::types::EngineStatus;
use crate::icons;
use crate::theme::{self, DANGER, LINE_SOFT, OK, TEXT, TEXT_MUTED, TOPBAR_BG, TOPBAR_HEIGHT, WARN};
use crate::ui::widgets::{
    ButtonTone, draw_brand_mark, icon_button, status_dot, styled_button, toolbar_divider,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ActiveTab {
    Extract,
    Label,
    Dataset,
    #[cfg(debug_assertions)]
    WidgetGallery,
}

pub enum ToolbarAction {
    NewProject,
    OpenProject,
    SaveProject,
    ImportImages,
    OpenAutoLabel,
    OpenDataset,
}

pub fn show_toolbar(
    ui: &mut Ui,
    project_name: &str,
    project_location: &str,
    engine_status: &EngineStatus,
) -> Option<ToolbarAction> {
    let mut action = None;
    Frame::new()
        .fill(TOPBAR_BG)
        .stroke(Stroke::NONE)
        .inner_margin(Margin::symmetric(16, 0))
        .show(ui, |ui| {
            ui.set_height(TOPBAR_HEIGHT);
            let rect = ui.max_rect();
            ui.painter().line_segment(
                [rect.left_bottom(), rect.right_bottom()],
                Stroke::new(1.0, LINE_SOFT),
            );
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                draw_brand_mark(ui);
                ui.add_space(2.0);
                ui.label(theme::semibold_text("FrameForge", 15.0, TEXT));
                ui.label(
                    egui::RichText::new(env!("CARGO_PKG_VERSION"))
                        .size(11.5)
                        .color(TEXT_MUTED),
                );
                ui.add_space(12.0);

                ui.allocate_ui_with_layout(
                    egui::vec2(176.0, TOPBAR_HEIGHT - 8.0),
                    Layout::top_down(Align::LEFT),
                    |ui| {
                        ui.add_space(6.0);
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.add(
                            egui::Label::new(theme::medium_text(project_name, 12.5, TEXT))
                                .truncate(),
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(project_location)
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            )
                            .truncate(),
                        );
                    },
                );

                ui.add_space(6.0);
                if styled_button(ui, Some(icons::PLUS), "Mới", ButtonTone::Ghost, true, false)
                    .clicked()
                {
                    action = Some(ToolbarAction::NewProject);
                }

                if styled_button(
                    ui,
                    Some(icons::FOLDER_OPEN),
                    "Mở",
                    ButtonTone::Ghost,
                    true,
                    false,
                )
                .clicked()
                {
                    action = Some(ToolbarAction::OpenProject);
                }
                let recent_btn = icon_button(ui, icons::CHEVRON_DOWN, "Dự án gần đây", true);
                Popup::from_toggle_button_response(&recent_btn)
                    .id(Id::unique("recent_projects_popup"))
                    .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.set_min_width(220.0);
                        ui.label(
                            egui::RichText::new("Chưa có dự án gần đây")
                                .size(11.5)
                                .color(TEXT_MUTED),
                        );
                    });

                if styled_button(ui, Some(icons::SAVE), "Lưu", ButtonTone::Ghost, true, false)
                    .clicked()
                {
                    action = Some(ToolbarAction::SaveProject);
                }

                toolbar_divider(ui);

                if styled_button(
                    ui,
                    Some(icons::FILE_JSON),
                    "Nhập ảnh",
                    ButtonTone::Ghost,
                    true,
                    false,
                )
                .clicked()
                {
                    action = Some(ToolbarAction::ImportImages);
                }
                if styled_button(
                    ui,
                    Some(icons::SPARKLES),
                    "Auto label",
                    ButtonTone::Ghost,
                    true,
                    false,
                )
                .clicked()
                {
                    action = Some(ToolbarAction::OpenAutoLabel);
                }
                if styled_button(
                    ui,
                    Some(icons::DOWNLOAD),
                    "Xuất YOLO",
                    ButtonTone::Ghost,
                    true,
                    false,
                )
                .clicked()
                {
                    action = Some(ToolbarAction::OpenDataset);
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 7.0;
                    let (dot_color, badge_label, tooltip) = match engine_status {
                        EngineStatus::Checking => (
                            WARN,
                            "Đang kết nối".to_owned(),
                            "Đang kiểm tra engine và GPU DirectML".to_owned(),
                        ),
                        EngineStatus::Ready {
                            version,
                            gpu_ready,
                            gpu_error,
                        } => {
                            if *gpu_ready {
                                (
                                    OK,
                                    "Engine sẵn sàng · DirectML".to_owned(),
                                    format!("Engine Rust v{version} · GPU DirectML sẵn sàng"),
                                )
                            } else {
                                (
                                    WARN,
                                    "Engine sẵn sàng · Chưa có GPU".to_owned(),
                                    gpu_error.clone().unwrap_or_else(|| {
                                        "Không phát hiện GPU DirectML".to_owned()
                                    }),
                                )
                            }
                        }
                        EngineStatus::Error(msg) => (DANGER, "Engine lỗi".to_owned(), msg.clone()),
                    };
                    let lbl = ui.label(
                        egui::RichText::new(badge_label)
                            .size(11.5)
                            .color(TEXT_MUTED),
                    );
                    lbl.on_hover_text(tooltip);
                    status_dot(ui, dot_color);
                });
            });
        });
    action
}
