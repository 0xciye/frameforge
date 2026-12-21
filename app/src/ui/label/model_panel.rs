use egui::{ComboBox, Ui};
use serde::Deserialize;

use crate::icons;
use crate::state::project::{format_vi_count, shorten_middle};
use crate::theme::{self, BLUE_ICON, DANGER_TEXT, TEXT, TEXT_MUTED, TEXT_SECONDARY, WARN};
use crate::ui::widgets::{ButtonTone, icon_button, progress_bar, styled_button, styled_slider};

pub const DEFAULT_CONFIDENCE_PERCENT: u32 = 35;

#[derive(Debug, Clone, Deserialize)]
pub struct RegisteredModel {
    pub run_id: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub checkpoint_path: Option<String>,
    #[serde(default)]
    pub checkpoint_usable: bool,
    #[serde(default)]
    pub checkpoint_sha256: Option<String>,
    #[serde(default)]
    pub class_names: Vec<String>,
    #[serde(default)]
    pub effective_imgsz: Option<u32>,
    #[serde(default)]
    pub requested_imgsz: Option<u32>,
}

impl RegisteredModel {
    pub fn short_label(&self) -> String {
        let arch = self
            .model
            .as_deref()
            .or(self.architecture.as_deref())
            .unwrap_or("YOLO");
        let name = self
            .display_name
            .as_deref()
            .unwrap_or(&self.run_id[..self.run_id.len().min(8)]);
        format!("{arch} · {name}")
    }

    pub fn dropdown_label(&self, matches_project: bool) -> String {
        let imgsz = self
            .effective_imgsz
            .or(self.requested_imgsz)
            .map(|s| format!("{s} px"))
            .unwrap_or_else(|| "?".to_owned());
        if matches_project {
            format!("{} · {imgsz}", self.short_label())
        } else {
            format!("{} · {imgsz} · lớp khác thư mục", self.short_label())
        }
    }

    pub fn is_usable(&self) -> bool {
        self.checkpoint_usable && self.checkpoint_path.is_some() && !self.class_names.is_empty()
    }

    pub fn matches_classes(&self, project_classes: &[String]) -> bool {
        !self.class_names.is_empty() && self.class_names == project_classes
    }
}

#[derive(Debug, Clone, Default)]
pub struct InferenceProgressState {
    pub stage: String,
    pub completed_images: usize,
    pub total_images: usize,
    pub saved_images: usize,
}

pub enum ModelPanelAction {
    ImportModel,
    DeleteSelectedModel(String),
    RefreshModels,
    AdoptModelClasses(Vec<String>, String),
    PredictCurrent,
    StartBatch,
    CancelInference,
}

#[allow(clippy::too_many_arguments)]
pub fn show_model_panel(
    ui: &mut Ui,
    ai_panel_open: &mut bool,
    available_models: &[RegisteredModel],
    selected_model_id: &mut String,
    project_classes: &[String],
    project_has_labels: bool,
    confidence_percent: &mut u32,
    resuggest_labeled: &mut bool,
    batch_count: usize,
    has_image: bool,
    can_edit: bool,
    models_loading: bool,
    model_import_busy: bool,
    applying_classes: bool,
    inference_busy: bool,
    inference_cancelling: bool,
    inference_progress: Option<&InferenceProgressState>,
    model_error: Option<&str>,
    inference_message: Option<&str>,
    inference_error: Option<&str>,
) -> Option<ModelPanelAction> {
    let mut action = None;
    let model_busy = models_loading || inference_busy || model_import_busy || applying_classes;

    let selected_entry = available_models
        .iter()
        .find(|m| m.run_id == *selected_model_id);
    let selected_usable = selected_entry.filter(|m| m.matches_classes(project_classes));
    let selected_mismatch = selected_entry.filter(|m| !m.matches_classes(project_classes));

    let is_collapsed = has_image
        && !*ai_panel_open
        && selected_usable.is_some()
        && !inference_busy
        && model_error.is_none()
        && inference_error.is_none();

    if is_collapsed && let Some(model) = selected_usable {
        ui.horizontal(|ui| {
            if icon_button(ui, icons::CHEVRON_RIGHT, "Mở Gợi ý AI", true).clicked() {
                *ai_panel_open = true;
            }
            ui.label(theme::icon_text(icons::SPARKLES, 13.0, BLUE_ICON));
            ui.add(
                egui::Label::new(theme::medium_text(model.short_label(), 11.5, TEXT)).truncate(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if styled_button(
                    ui,
                    Some(icons::SPARKLES),
                    "Gợi ý",
                    ButtonTone::Primary,
                    can_edit,
                    false,
                )
                .clicked()
                {
                    action = Some(ModelPanelAction::PredictCurrent);
                }
            });
        });
        if let Some(msg) = inference_message {
            ui.label(egui::RichText::new(msg).size(11.0).color(TEXT_SECONDARY));
        }
        return action;
    }

    ui.horizontal(|ui| {
        if has_image
            && selected_usable.is_some()
            && !inference_busy
            && icon_button(ui, icons::CHEVRON_DOWN, "Thu gọn Gợi ý AI", true).clicked()
        {
            *ai_panel_open = false;
        }
        ui.label(theme::icon_text(icons::SPARKLES, 13.5, BLUE_ICON));
        ui.label(theme::semibold_text("Gợi ý AI", 12.0, TEXT));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_button(
                ui,
                icons::REFRESH_CW,
                "Tải lại danh sách model",
                !models_loading && !inference_busy && !model_import_busy,
            )
            .clicked()
            {
                action = Some(ModelPanelAction::RefreshModels);
            }
        });
    });

    if styled_button(
        ui,
        Some(if model_import_busy {
            icons::LOADER_CIRCLE
        } else {
            icons::UPLOAD
        }),
        if model_import_busy {
            "Đang thêm model..."
        } else {
            "Thêm model .onnx"
        },
        ButtonTone::Secondary,
        !model_busy,
        true,
    )
    .clicked()
    {
        action = Some(ModelPanelAction::ImportModel);
    }

    ui.horizontal(|ui| {
        let full_sel_text = if models_loading {
            "Đang tải model...".to_owned()
        } else if let Some(m) = selected_entry {
            m.dropdown_label(m.matches_classes(project_classes))
        } else {
            "Chọn model".to_owned()
        };
        let short_sel_text = shorten_middle(&full_sel_text, 24);
        let combo_w = (ui.available_width() - 33.0).clamp(110.0, 220.0);
        ui.add_enabled_ui(!model_busy && !available_models.is_empty(), |ui| {
            ComboBox::from_id_salt("label_model_selector")
                .width(combo_w)
                .truncate()
                .selected_text(short_sel_text)
                .show_ui(ui, |ui| {
                    for model in available_models {
                        let ok = model.matches_classes(project_classes);
                        ui.selectable_value(
                            selected_model_id,
                            model.run_id.clone(),
                            model.dropdown_label(ok),
                        );
                    }
                })
                .response
                .on_hover_text(full_sel_text);
        });
        if icon_button(
            ui,
            icons::TRASH_2,
            "Xóa model đang chọn",
            !model_busy && selected_entry.is_some(),
        )
        .clicked()
            && let Some(m) = selected_entry
        {
            action = Some(ModelPanelAction::DeleteSelectedModel(m.run_id.clone()));
        }
    });

    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("Tin cậy từ")
                .size(11.5)
                .color(TEXT_SECONDARY),
        );
        ui.add_enabled_ui(!inference_busy, |ui| {
            styled_slider(ui, confidence_percent, 1..=99, "%");
        });
    });

    if let Some(mismatch) = selected_mismatch {
        ui.add(
            egui::Label::new(
                egui::RichText::new(format!(
                    "Lớp của model: {}",
                    mismatch.class_names.join(", ")
                ))
                .size(11.0)
                .color(WARN),
            )
            .wrap(),
        );
        let proj_str = if project_classes.is_empty() {
            "Chưa có lớp".to_owned()
        } else {
            project_classes.join(", ")
        };
        ui.add(
            egui::Label::new(
                egui::RichText::new(format!("Lớp của thư mục: {proj_str}"))
                    .size(11.0)
                    .color(TEXT_MUTED),
            )
            .wrap(),
        );
        if project_has_labels {
            ui.add(
                egui::Label::new(
                    egui::RichText::new("Không dùng được: lớp của model khác với thư mục")
                        .size(11.0)
                        .color(DANGER_TEXT),
                )
                .wrap(),
            );
        } else if styled_button(
            ui,
            None,
            "Dùng lớp của model",
            ButtonTone::Secondary,
            !model_busy,
            true,
        )
        .clicked()
        {
            action = Some(ModelPanelAction::AdoptModelClasses(
                mismatch.class_names.clone(),
                mismatch.run_id.clone(),
            ));
        }
    }

    if let Some(err) = model_error {
        ui.add(egui::Label::new(egui::RichText::new(err).size(11.0).color(DANGER_TEXT)).wrap());
    }

    if has_image {
        if inference_busy {
            if styled_button(
                ui,
                Some(icons::X),
                if inference_cancelling {
                    "Đang dừng..."
                } else {
                    "Dừng gợi ý"
                },
                ButtonTone::Danger,
                !inference_cancelling,
                true,
            )
            .clicked()
            {
                action = Some(ModelPanelAction::CancelInference);
            }
            if let Some(prog) = inference_progress {
                if prog.total_images > 0 {
                    let frac =
                        (prog.completed_images as f32 / prog.total_images as f32).clamp(0.0, 1.0);
                    progress_bar(ui, frac);
                }
                let text = if inference_cancelling {
                    "Đang dừng và lưu phần đã xong...".to_owned()
                } else if prog.stage.starts_with("project_") {
                    format!(
                        "{}/{} ảnh · đã lưu {}",
                        prog.completed_images, prog.total_images, prog.saved_images
                    )
                } else if prog.stage == "inference_started" {
                    "Đang tìm đối tượng...".to_owned()
                } else {
                    "Đang mở model...".to_owned()
                };
                ui.label(egui::RichText::new(text).size(11.0).color(TEXT_SECONDARY));
            }
        } else {
            if styled_button(
                ui,
                Some(icons::SPARKLES),
                "Gợi ý ảnh này",
                ButtonTone::Primary,
                can_edit && selected_usable.is_some(),
                true,
            )
            .clicked()
            {
                action = Some(ModelPanelAction::PredictCurrent);
            }

            let batch_label = if *resuggest_labeled {
                format!("Gợi ý lại {} ảnh", format_vi_count(batch_count))
            } else {
                format!("Gợi ý {} ảnh chưa có box", format_vi_count(batch_count))
            };
            if styled_button(
                ui,
                Some(icons::SPARKLES),
                &batch_label,
                ButtonTone::Secondary,
                selected_usable.is_some() && batch_count > 0,
                true,
            )
            .clicked()
            {
                action = Some(ModelPanelAction::StartBatch);
            }

            ui.visuals_mut().widgets.inactive.bg_fill = theme::INPUT_BG;
            ui.checkbox(resuggest_labeled, "Làm lại cả ảnh đã có box");
        }
    }

    if let Some(msg) = inference_message {
        ui.add(egui::Label::new(egui::RichText::new(msg).size(11.0).color(TEXT_SECONDARY)).wrap());
    }
    if let Some(err) = inference_error {
        ui.add(egui::Label::new(egui::RichText::new(err).size(11.0).color(DANGER_TEXT)).wrap());
    }

    action
}
