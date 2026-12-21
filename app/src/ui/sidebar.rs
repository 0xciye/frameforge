//! The Studio sidebar: folder, the three steps, quick filters of the open step and the model.

use egui::{
    Align, Align2, CornerRadius, Frame, Id, Layout, Margin, Popup, PopupCloseBehavior, ScrollArea,
    Sense, Stroke, StrokeKind, Ui, vec2,
};

use crate::backend::types::EngineStatus;
use crate::icons;
use crate::state::project::{ProjectState, folder_name, format_vi_count, shorten_middle};
use crate::theme::{
    self, BLUE, BLUE_STRONG, DANGER, LINE, OK, PANEL_RAISED, TEXT, TEXT_MUTED, TEXT_SECONDARY, WARN,
};
use crate::ui::extract::{ExtractCommand, ExtractWorkspaceState, show_media_list};
use crate::ui::label::LabelWorkspaceState;
use crate::ui::label::filters::{BoxCount, ImageFilter, ImageQuery};
use crate::ui::label::geometry::{class_color, class_name_for};
use crate::ui::widgets::{
    apply_cursor, icon_button, nav_item, panel_frame, progress_bar, side_caption,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ActiveTab {
    Extract,
    Label,
    Dataset,
}

pub enum SidebarAction {
    Folder,
    Recent(String),
    Keymap,
}

pub struct SidebarInfo<'a> {
    pub folder: Option<&'a str>,
    pub recent_folders: &'a [String],
    pub engine_status: &'a EngineStatus,
    pub status_text: &'a str,
    pub status_ok: bool,
    pub project_revision: u64,
    pub image_set_revision: u64,
    pub todo: usize,
    pub reviewed: usize,
}

/// Quick views of the labelling step: (name, icon, query fields they set).
const VIEWS: [(&str, &str); 6] = [
    ("Chưa duyệt", icons::TAG),
    ("AI chưa chắc", icons::SPARKLES),
    ("Nhiều đối tượng", icons::LAYOUT_GRID),
    ("AI không thấy gì", icons::SQUARE),
    ("Đã duyệt", icons::CHECK),
    ("Tất cả ảnh", icons::IMAGES),
];

fn view_query(index: usize) -> (ImageFilter, Option<u32>, BoxCount) {
    match index {
        0 => (ImageFilter::Todo, None, BoxCount::Any),
        1 => (ImageFilter::Todo, Some(60), BoxCount::Any),
        2 => (ImageFilter::Todo, None, BoxCount::Many),
        3 => (ImageFilter::EmptyPending, None, BoxCount::Any),
        4 => (ImageFilter::Reviewed, None, BoxCount::Any),
        _ => (ImageFilter::All, None, BoxCount::Any),
    }
}

fn apply_view(query: &mut ImageQuery, index: usize) {
    (query.status, query.confidence_below, query.box_count) = view_query(index);
}

fn is_view(query: &ImageQuery, index: usize) -> bool {
    (query.status, query.confidence_below, query.box_count) == view_query(index)
}

#[allow(clippy::too_many_arguments)]
pub fn show_sidebar(
    ui: &mut Ui,
    info: &SidebarInfo<'_>,
    tab: &mut ActiveTab,
    project: &ProjectState,
    label: &mut LabelWorkspaceState,
    extract: &mut ExtractWorkspaceState,
    extract_commands: &mut Vec<ExtractCommand>,
) -> Option<SidebarAction> {
    let mut action = None;
    panel_frame()
        .inner_margin(Margin::symmetric(10, 12))
        .show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            ui.spacing_mut().item_spacing.y = 2.0;
            brand(ui, info, project, &mut action);
            ui.add_space(8.0);

            let videos = project.sources.iter().filter(|s| s.kind == "video").count();
            for (target, icon, name, count) in [
                (
                    ActiveTab::Extract,
                    icons::SCISSORS,
                    "Trích ảnh",
                    (videos > 0).then_some(videos),
                ),
                (ActiveTab::Label, icons::TAG, "Gán nhãn", Some(info.todo)),
                (
                    ActiveTab::Dataset,
                    icons::DATABASE,
                    "Dataset",
                    Some(info.reviewed),
                ),
            ] {
                let count = count.map(format_vi_count);
                if nav_item(ui, Some(icon), None, name, count.as_deref(), *tab == target).clicked()
                {
                    *tab = target;
                }
            }

            let footer_h = 100.0;
            let body_h = (ui.available_height() - footer_h).max(60.0);
            ui.allocate_ui_with_layout(
                vec2(ui.available_width(), body_h),
                Layout::top_down(Align::Min),
                |ui| match *tab {
                    ActiveTab::Label => label_views(ui, info, project, label),
                    ActiveTab::Extract => {
                        side_caption(ui, "Video và ảnh");
                        show_media_list(ui, extract, project, info.folder, extract_commands);
                    }
                    ActiveTab::Dataset => {}
                },
            );
            let rest = ui.available_height() - footer_h;
            if rest > 0.0 {
                ui.add_space(rest);
            }
            footer(ui, info, label, &mut action);
        });
    action
}

fn brand(
    ui: &mut Ui,
    info: &SidebarInfo<'_>,
    project: &ProjectState,
    action: &mut Option<SidebarAction>,
) {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 46.0), Sense::click());
    apply_cursor(&response, true);
    if response.hovered() {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(8), PANEL_RAISED);
    }
    let logo = egui::Rect::from_center_size(
        egui::pos2(rect.left() + 21.0, rect.center().y),
        vec2(30.0, 30.0),
    );
    ui.painter()
        .rect_filled(logo, CornerRadius::same(8), BLUE_STRONG);
    ui.painter().rect_filled(
        egui::Rect::from_min_max(logo.center(), logo.max),
        CornerRadius {
            se: 8,
            ..CornerRadius::ZERO
        },
        OK,
    );
    ui.painter().rect_stroke(
        logo.shrink(9.0),
        CornerRadius::same(2),
        Stroke::new(2.0, theme::APP_BG),
        StrokeKind::Middle,
    );
    let (title, sub) = match info.folder {
        Some(folder) => (
            folder_name(folder),
            format!(
                "{} ảnh · {} video",
                format_vi_count(project.images.len()),
                project.sources.iter().filter(|s| s.kind == "video").count()
            ),
        ),
        None => ("Chưa mở thư mục".to_owned(), "Bấm để mở".to_owned()),
    };
    let x = logo.right() + 10.0;
    ui.painter().text(
        egui::pos2(x, rect.center().y - 8.0),
        Align2::LEFT_CENTER,
        shorten_middle(&title, 18),
        egui::FontId::new(14.0, theme::font_semibold()),
        TEXT,
    );
    ui.painter().text(
        egui::pos2(x, rect.center().y + 9.0),
        Align2::LEFT_CENTER,
        sub,
        egui::FontId::new(12.0, egui::FontFamily::Proportional),
        TEXT_MUTED,
    );
    ui.painter().text(
        egui::pos2(rect.right() - 10.0, rect.center().y),
        Align2::RIGHT_CENTER,
        icons::CHEVRON_DOWN,
        egui::FontId::new(14.0, theme::font_lucide()),
        TEXT_MUTED,
    );
    let response = response.on_hover_text("Mở thư mục khác");
    Popup::menu(&response)
        .id(Id::unique("folder_menu"))
        .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_min_width(260.0);
            ui.spacing_mut().item_spacing.y = 2.0;
            if nav_item(
                ui,
                Some(icons::FOLDER_OPEN),
                None,
                "Mở thư mục…",
                Some("Ctrl+O"),
                false,
            )
            .clicked()
            {
                *action = Some(SidebarAction::Folder);
                ui.close();
            }
            let others: Vec<&String> = info
                .recent_folders
                .iter()
                .filter(|r| !info.folder.is_some_and(|f| f.eq_ignore_ascii_case(r)))
                .collect();
            if !others.is_empty() {
                side_caption(ui, "Gần đây");
                for recent in others {
                    if nav_item(
                        ui,
                        Some(icons::FOLDER),
                        None,
                        &folder_name(recent),
                        None,
                        false,
                    )
                    .on_hover_text(recent.as_str())
                    .clicked()
                    {
                        *action = Some(SidebarAction::Recent(recent.clone()));
                        ui.close();
                    }
                }
            }
        });
}

fn label_views(
    ui: &mut Ui,
    info: &SidebarInfo<'_>,
    project: &ProjectState,
    label: &mut LabelWorkspaceState,
) {
    label.ensure_caches(project, info.project_revision, info.image_set_revision);
    let counts = label
        .view_counts(project, info.project_revision, info.image_set_revision)
        .clone();
    ScrollArea::vertical()
        .id_salt("sidebar_views")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            side_caption(ui, "Duyệt");
            for (index, (name, icon)) in VIEWS.iter().enumerate() {
                let selected = is_view(&label.query, index);
                let count = format_vi_count(counts.views[index]);
                if nav_item(ui, Some(icon), None, name, Some(&count), selected).clicked() {
                    apply_view(&mut label.query, index);
                }
            }
            if !label.cached_sources().is_empty() {
                side_caption(ui, "Video");
                let sources = label.cached_sources().to_vec();
                let paths = || sources.iter().map(|(p, _)| p.as_str());
                for (path, count) in &sources {
                    let name = crate::state::project::telling_name(path, paths());
                    let selected = label.query.source.as_deref() == Some(&**path);
                    let count = format_vi_count(*count);
                    if nav_item(
                        ui,
                        Some(icons::FILE_VIDEO),
                        None,
                        name,
                        Some(&count),
                        selected,
                    )
                    .on_hover_text(&**path)
                    .clicked()
                    {
                        label.query.source = (!selected).then(|| path.to_string());
                    }
                }
            }
            if !project.class_names.is_empty() {
                side_caption(ui, "Lớp");
                for id in 0..project.class_names.len() {
                    let name = class_name_for(&project.class_names, id);
                    let selected = label.query.class_id == Some(id);
                    let count = format_vi_count(counts.classes.get(id).copied().unwrap_or(0));
                    if nav_item(
                        ui,
                        None,
                        Some(class_color(id)),
                        &name,
                        Some(&count),
                        selected,
                    )
                    .clicked()
                    {
                        label.query.class_id = (!selected).then_some(id);
                    }
                }
            }
        });
}

fn footer(
    ui: &mut Ui,
    info: &SidebarInfo<'_>,
    label: &LabelWorkspaceState,
    action: &mut Option<SidebarAction>,
) {
    let (dot, gpu_text) = match info.engine_status {
        EngineStatus::Checking => (WARN, "Đang khởi động".to_owned()),
        EngineStatus::Ready {
            gpu_ready: true, ..
        } => (OK, "GPU sẵn sàng".to_owned()),
        EngineStatus::Ready { gpu_error, .. } => (
            WARN,
            gpu_error
                .as_ref()
                .map_or("Không có GPU".to_owned(), |_| "Không có GPU".to_owned()),
        ),
        EngineStatus::Error(_) => (DANGER, "Lỗi khởi động".to_owned()),
    };
    let model = label
        .models
        .iter()
        .find(|m| m.run_id == label.selected_model_id)
        .map(|m| {
            let label = m.short_label();
            label.split(" · ").next().unwrap_or_default().to_owned()
        })
        .unwrap_or_else(|| "Chưa có model".to_owned());
    Frame::new()
        .fill(PANEL_RAISED)
        .stroke(Stroke::new(1.0, LINE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.allocate_ui_with_layout(
                vec2(ui.available_width(), 24.0),
                Layout::right_to_left(Align::Center),
                |ui| {
                    if icon_button(ui, icons::KEYBOARD, "Phím tắt", true).clicked() {
                        *action = Some(SidebarAction::Keymap);
                    }
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        ui.add(
                            egui::Label::new(theme::semibold_text(&model, 12.5, TEXT)).truncate(),
                        );
                    });
                },
            );
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                ui.painter().circle_filled(r.center(), 3.5, dot);
                ui.label(egui::RichText::new(gpu_text).size(12.0).color(TEXT_MUTED));
            });
            if let Some(task) = &label.label_task {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(task.text())
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                    )
                    .truncate(),
                );
                progress_bar(ui, task.fraction());
                return;
            }
            ui.add(
                egui::Label::new(
                    egui::RichText::new(info.status_text)
                        .size(12.0)
                        .color(if info.status_ok { OK } else { TEXT_SECONDARY }),
                )
                .truncate(),
            );
        });
    let _ = BLUE;
}
