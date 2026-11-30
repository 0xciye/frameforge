use std::path::Path;

use egui::{
    Align, Color32, CornerRadius, Frame, Id, Layout, Margin, Popup, PopupCloseBehavior, Sense,
    Stroke, StrokeKind, Ui, vec2,
};

use crate::backend::types::EngineStatus;
use crate::icons;
use crate::state::project::{project_name_from_path, shorten_middle};
use crate::theme::{
    self, BLUE_BORDER, BLUE_SOFT, DANGER, LINE_SOFT, OK, TEXT, TEXT_MUTED, TOPBAR_BG,
    TOPBAR_HEIGHT, WARN,
};
use crate::ui::widgets::{
    ButtonTone, apply_cursor, draw_brand_mark, icon_button, status_dot, styled_button,
    toolbar_divider,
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
    OpenRecent(String),
    SaveProject,
    ImportImages,
    OpenAutoLabel,
    OpenDataset,
}

pub fn show_toolbar(
    ui: &mut Ui,
    project_name: &str,
    project_path: Option<&str>,
    dirty: bool,
    recent_projects: &[String],
    engine_status: &EngineStatus,
    importing: bool,
) -> Option<ToolbarAction> {
    let mut action = None;
    let engine_ready = matches!(engine_status, EngineStatus::Ready { .. });
    let location_text = project_path
        .map(|p| shorten_middle(p, 32))
        .unwrap_or_else(|| "Chưa lưu".to_owned());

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
                    vec2(190.0, TOPBAR_HEIGHT - 8.0),
                    Layout::top_down(Align::LEFT),
                    |ui| {
                        ui.add_space(6.0);
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.add(
                                egui::Label::new(theme::medium_text(project_name, 12.5, TEXT))
                                    .truncate(),
                            );
                            if dirty {
                                ui.label(egui::RichText::new("•").size(14.0).color(WARN));
                            }
                        });
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&location_text)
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
                        ui.set_min_width(290.0);
                        ui.set_max_width(320.0);
                        if recent_projects.is_empty() {
                            ui.label(
                                egui::RichText::new("Chưa có dự án gần đây")
                                    .size(11.5)
                                    .color(TEXT_MUTED),
                            );
                        } else {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            for recent in recent_projects {
                                let is_current = project_path
                                    .is_some_and(|cur| cur.eq_ignore_ascii_case(recent));
                                let (row_rect, resp) = ui.allocate_exact_size(
                                    vec2(ui.available_width(), 40.0),
                                    Sense::click(),
                                );
                                apply_cursor(&resp, true);
                                let bg = if is_current {
                                    BLUE_SOFT
                                } else if resp.hovered() {
                                    Color32::from_rgb(0x22, 0x2a, 0x34)
                                } else {
                                    Color32::TRANSPARENT
                                };
                                let border = if is_current {
                                    BLUE_BORDER
                                } else if resp.hovered() {
                                    Color32::from_rgb(0x39, 0x55, 0x7a)
                                } else {
                                    Color32::TRANSPARENT
                                };
                                ui.painter().rect(
                                    row_rect,
                                    CornerRadius::same(5),
                                    bg,
                                    Stroke::new(1.0, border),
                                    StrokeKind::Inside,
                                );
                                let mut row_ui = ui.new_child(
                                    egui::UiBuilder::new()
                                        .max_rect(row_rect.shrink2(vec2(8.0, 4.0))),
                                );
                                row_ui.spacing_mut().item_spacing.y = 1.0;
                                let title = project_name_from_path(Path::new(recent));
                                row_ui.add(
                                    egui::Label::new(theme::medium_text(title, 12.0, TEXT))
                                        .truncate(),
                                );
                                row_ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(shorten_middle(recent, 42))
                                            .size(10.5)
                                            .color(TEXT_MUTED),
                                    )
                                    .truncate(),
                                );
                                if resp.clicked() {
                                    action = Some(ToolbarAction::OpenRecent(recent.clone()));
                                    ui.close();
                                }
                            }
                        }
                    });

                if styled_button(
                    ui,
                    Some(icons::SAVE),
                    "Lưu",
                    ButtonTone::Ghost,
                    engine_ready,
                    false,
                )
                .clicked()
                {
                    action = Some(ToolbarAction::SaveProject);
                }

                toolbar_divider(ui);

                if styled_button(
                    ui,
                    Some(if importing {
                        icons::LOADER_CIRCLE
                    } else {
                        icons::FILE_JSON
                    }),
                    "Nhập ảnh",
                    ButtonTone::Ghost,
                    engine_ready && !importing,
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
                    engine_ready,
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
                    ui.label(
                        egui::RichText::new(badge_label)
                            .size(11.5)
                            .color(TEXT_MUTED),
                    )
                    .on_hover_text(tooltip);
                    status_dot(ui, dot_color);
                });
            });
        });
    action
}
