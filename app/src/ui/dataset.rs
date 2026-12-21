use std::collections::HashMap;
use std::time::{Duration, Instant};

use egui::{
    Align, Color32, ComboBox, CornerRadius, DragValue, Frame, Layout, Margin, Rect, ScrollArea,
    Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::icons;
use crate::state::project::{ProjectState, format_vi_count};
use crate::theme::{
    self, BLUE, BLUE_BORDER, BLUE_SOFT, DANGER, DANGER_BG, DANGER_BORDER, DANGER_TEXT, LINE_SOFT,
    OK, TEXT, TEXT_MUTED, TEXT_SECONDARY, WARN,
};
use crate::ui::extract::grid::shorten_middle_path;
use crate::ui::label::filters::ImageFilter;
use crate::ui::label::geometry::display_class_name;
use crate::ui::widgets::{
    ButtonTone, apply_cursor, chip, empty_state, icon_button, panel_frame, panel_heading,
    styled_button,
};

const SPLIT_PRESETS: [(u32, u32, u32); 4] = [(80, 10, 10), (70, 20, 10), (70, 15, 15), (90, 10, 0)];
const NEGATIVE_PRESETS: [u32; 5] = [0, 5, 10, 25, 100];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetConfig {
    pub split_mode: String,
    pub train: u32,
    pub val: u32,
    pub test: u32,
    pub seed: u32,
    pub segment_seconds: u32,
    pub negative_ratio: u32,
    pub required_class_ids: Vec<usize>,
    /// Images exported before stay in the split they had.
    pub keep_splits: bool,
}

impl Default for DatasetConfig {
    fn default() -> Self {
        Self {
            split_mode: "auto".to_owned(),
            train: 80,
            val: 10,
            test: 10,
            seed: 42,
            segment_seconds: 30,
            negative_ratio: 10,
            required_class_ids: Vec::new(),
            keep_splits: true,
        }
    }
}

impl DatasetConfig {
    pub fn ratio_total(&self) -> u32 {
        self.train + self.val + self.test
    }

    pub fn is_valid(&self) -> bool {
        self.ratio_total() == 100 && self.train > 0 && self.negative_ratio <= 100
    }

    pub fn to_validate_args(&self, project_path: &str, class_count: usize) -> Value {
        let req_ids: Vec<usize> = self
            .required_class_ids
            .iter()
            .copied()
            .filter(|&id| id < class_count)
            .collect();
        json!({
            "path": project_path,
            "split_mode": self.split_mode,
            "train_ratio": (self.train as f64) / 100.0,
            "val_ratio": (self.val as f64) / 100.0,
            "test_ratio": (self.test as f64) / 100.0,
            "seed": self.seed,
            "segment_seconds": self.segment_seconds as f64,
            "negative_ratio": (self.negative_ratio as f64) / 100.0,
            "required_class_ids": req_ids,
            "keep_splits": self.keep_splits,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClassDistItem {
    pub name: String,
    #[serde(default)]
    pub box_count: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DatasetReport {
    #[serde(default)]
    pub valid: bool,
    #[serde(default)]
    pub included_image_count: usize,
    #[serde(default)]
    pub reviewed_negative_count: usize,
    #[serde(default)]
    pub negative_samples_excluded_count: usize,
    #[serde(default)]
    pub unreviewed_annotation_excluded_count: usize,
    #[serde(default)]
    pub candidate_negative_excluded_count: usize,
    #[serde(default)]
    pub missing_required_excluded_count: usize,
    #[serde(default)]
    pub pending_ai_image_excluded_count: usize,
    #[serde(default)]
    pub pending_negative_candidate_count: usize,
    #[serde(default)]
    pub annotation_count: usize,
    #[serde(default)]
    pub class_distribution: Vec<ClassDistItem>,
    #[serde(default)]
    pub split_counts: HashMap<String, usize>,
    /// How `auto` was resolved.
    #[serde(default)]
    pub split_mode: String,
    #[serde(default)]
    pub errors: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DatasetExportResult {
    pub path: String,
    #[serde(default)]
    pub image_count: usize,
}

pub enum DatasetCommand {
    Validate {
        config_key: String,
        args: Value,
    },
    PickOutputDir,
    Export {
        args: Value,
        output_dir: Option<String>,
    },
    OpenExportDir(String),
    JumpToLabelFilter(ImageFilter),
    OpenFolder,
    GoExtract,
}

#[derive(Default)]
pub struct DatasetWorkspaceState {
    pub config: DatasetConfig,
    pub custom_split: bool,
    pub custom_negative: bool,
    pub output_directory: String,

    pub report: Option<DatasetReport>,
    pub validated_key: String,
    pub pending_validate_key: String,
    pub validate_debounce_due: Option<Instant>,
    pub validating: bool,
    pub exporting: bool,
    pub exported: Option<DatasetExportResult>,
    pub error: Option<String>,
    pub copied_until: Option<Instant>,
    pub refresh_nonce: u64,
}

impl DatasetWorkspaceState {
    pub fn reset_for_project(&mut self, remembered_dir: Option<&str>) {
        self.output_directory = remembered_dir.unwrap_or("").to_owned();
        // Class numbers mean something else in another folder.
        self.config.required_class_ids.clear();
        self.report = None;
        self.validated_key.clear();
        self.pending_validate_key.clear();
        self.validate_debounce_due = None;
        self.validating = false;
        self.exporting = false;
        self.exported = None;
        self.error = None;
    }

    fn current_config_key(
        &self,
        project_path: &str,
        project_revision: u64,
        class_count: usize,
    ) -> String {
        let req_ids: Vec<usize> = self
            .config
            .required_class_ids
            .iter()
            .copied()
            .filter(|&id| id < class_count)
            .collect();
        format!(
            "{project_path}|{project_revision}|{}|{}:{}:{}|{}|{}|{}|{:?}|{}|{}",
            self.config.split_mode,
            self.config.train,
            self.config.val,
            self.config.test,
            self.config.seed,
            self.config.segment_seconds,
            self.config.negative_ratio,
            req_ids,
            self.config.keep_splits,
            self.refresh_nonce
        )
    }
}

pub fn show_dataset_tab(
    ui: &mut Ui,
    state: &mut DatasetWorkspaceState,
    project: &ProjectState,
    project_path: Option<&str>,
    project_revision: u64,
    engine_ready: bool,
) -> Vec<DatasetCommand> {
    let mut commands = Vec::new();
    let outer = ui.available_rect_before_wrap();
    if outer.width() < 260.0 || outer.height() < 180.0 {
        return commands;
    }

    let Some(proj_path) = project_path else {
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(outer));
        panel_frame().show(&mut child, |ui| {
            ui.set_min_size(outer.size() - vec2(2.0, 2.0));
            if empty_state(
                ui,
                icons::DATABASE,
                "Mở thư mục ảnh để xuất dataset",
                Some("Mở thư mục"),
            ) {
                commands.push(DatasetCommand::OpenFolder);
            }
        });
        return commands;
    };

    if project.images.is_empty() {
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(outer));
        panel_frame().show(&mut child, |ui| {
            ui.set_min_size(outer.size() - vec2(2.0, 2.0));
            let rect = ui.available_rect_before_wrap();
            let mut inner = ui.new_child(egui::UiBuilder::new().max_rect(rect));
            inner.vertical_centered(|ui| {
                ui.add_space((rect.height() * 0.30).max(24.0));
                ui.label(theme::icon_text(icons::DATABASE, 24.0, theme::BLUE_ICON));
                ui.add_space(10.0);
                ui.label(theme::medium_text(
                    "Thư mục chưa có ảnh",
                    13.0,
                    TEXT_SECONDARY,
                ));
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    ui.add_space(((rect.width() - 280.0) * 0.5).max(0.0));
                    if styled_button(ui, None, "Mở thư mục ảnh", ButtonTone::Primary, true, false)
                        .clicked()
                    {
                        commands.push(DatasetCommand::OpenFolder);
                    }
                    if styled_button(
                        ui,
                        None,
                        "Trích ảnh từ video",
                        ButtonTone::Secondary,
                        true,
                        false,
                    )
                    .clicked()
                    {
                        commands.push(DatasetCommand::GoExtract);
                    }
                });
            });
        });
        return commands;
    }

    // Auto-validate with 250 ms debounce whenever config or project changes
    state
        .config
        .required_class_ids
        .retain(|&id| id < project.class_names.len());
    let config_key =
        state.current_config_key(proj_path, project_revision, project.class_names.len());
    if engine_ready && state.config.is_valid() {
        if config_key != state.pending_validate_key {
            state.pending_validate_key = config_key.clone();
            state.validate_debounce_due = Some(Instant::now() + Duration::from_millis(250));
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        } else if let Some(due) = state.validate_debounce_due {
            let now = Instant::now();
            if now >= due {
                state.validate_debounce_due = None;
                state.validating = true;
                commands.push(DatasetCommand::Validate {
                    config_key: config_key.clone(),
                    args: state
                        .config
                        .to_validate_args(proj_path, project.class_names.len()),
                });
            } else {
                ui.ctx().request_repaint_after(due - now);
            }
        }
    } else if !state.config.is_valid() {
        state.report = None;
        state.validate_debounce_due = None;
    }

    let gap = 10.0_f32;
    let left_w = (outer.width() * 0.44).clamp(320.0, 480.0);
    let right_w = (outer.width() - left_w - gap).max(280.0);
    let left_rect = Rect::from_min_size(outer.min, vec2(left_w, outer.height()));
    let right_rect = Rect::from_min_size(
        pos2(left_rect.right() + gap, outer.top()),
        vec2(right_w, outer.height()),
    );

    // Left column: Settings cards
    let mut left_ui = ui.new_child(egui::UiBuilder::new().max_rect(left_rect));
    panel_frame().show(&mut left_ui, |ui| {
        ui.set_min_size(left_rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Cài đặt dataset", None, |_| {});
        ScrollArea::vertical()
            .id_salt("dataset_settings_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let inner_w = (ui.available_width() - 26.0).max(240.0);
                Frame::new()
                    .inner_margin(Margin::symmetric(13, 11))
                    .show(ui, |ui| {
                        ui.set_width(inner_w);
                        ui.set_max_width(inner_w);
                        ui.spacing_mut().item_spacing.y = 10.0;

                        // Split presets
                        ui.label(theme::semibold_text(
                            "Chia ảnh cho Train / Val / Test",
                            12.5,
                            TEXT,
                        ));
                        let preset_idx = SPLIT_PRESETS.iter().position(|&(t, v, ts)| {
                            t == state.config.train
                                && v == state.config.val
                                && ts == state.config.test
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
                            for (idx, &(t, v, ts)) in SPLIT_PRESETS.iter().enumerate() {
                                let selected = !state.custom_split && preset_idx == Some(idx);
                                if chip(ui, &format!("{t} / {v} / {ts}"), selected).clicked() {
                                    state.custom_split = false;
                                    state.config.train = t;
                                    state.config.val = v;
                                    state.config.test = ts;
                                    state.exported = None;
                                }
                            }
                            if chip(ui, "Tùy chỉnh", state.custom_split || preset_idx.is_none())
                                .clicked()
                            {
                                state.custom_split = true;
                            }
                        });

                        if state.custom_split || preset_idx.is_none() {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Train")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                if ui
                                    .add(
                                        DragValue::new(&mut state.config.train)
                                            .range(1..=100)
                                            .suffix("%"),
                                    )
                                    .changed()
                                {
                                    state.exported = None;
                                }
                                ui.label(
                                    egui::RichText::new("Val").size(11.5).color(TEXT_SECONDARY),
                                );
                                if ui
                                    .add(
                                        DragValue::new(&mut state.config.val)
                                            .range(0..=100)
                                            .suffix("%"),
                                    )
                                    .changed()
                                {
                                    state.exported = None;
                                }
                                ui.label(
                                    egui::RichText::new("Test").size(11.5).color(TEXT_SECONDARY),
                                );
                                if ui
                                    .add(
                                        DragValue::new(&mut state.config.test)
                                            .range(0..=100)
                                            .suffix("%"),
                                    )
                                    .changed()
                                {
                                    state.exported = None;
                                }
                            });
                            let total = state.config.ratio_total();
                            if total != 100 {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Tổng đang là {total}%, phải đủ 100%"
                                    ))
                                    .size(11.0)
                                    .color(DANGER_TEXT),
                                );
                            }
                        }

                        ui.separator();

                        // Negative sampling presets
                        ui.label(theme::semibold_text("Ảnh trống tối đa", 12.5, TEXT));
                        let neg_idx = NEGATIVE_PRESETS
                            .iter()
                            .position(|&v| v == state.config.negative_ratio);
                        let is_custom_neg = state.custom_negative || neg_idx.is_none();
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
                            for &val in &NEGATIVE_PRESETS {
                                let lbl = if val == 100 {
                                    "Tất cả".to_owned()
                                } else {
                                    format!("{val}%")
                                };
                                let sel = !is_custom_neg && state.config.negative_ratio == val;
                                if chip(ui, &lbl, sel).clicked() {
                                    state.custom_negative = false;
                                    state.config.negative_ratio = val;
                                    state.exported = None;
                                }
                            }
                            if chip(ui, "Tùy chỉnh", is_custom_neg).clicked() {
                                state.custom_negative = true;
                            }
                        });
                        if is_custom_neg {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("So với số ảnh có box")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                if ui
                                    .add(
                                        DragValue::new(&mut state.config.negative_ratio)
                                            .range(0..=100)
                                            .suffix("%"),
                                    )
                                    .changed()
                                {
                                    state.exported = None;
                                }
                            });
                        }

                        // Required classes
                        if !project.class_names.is_empty() {
                            ui.separator();
                            ui.label(theme::semibold_text(
                                "Chỉ lấy ảnh có đủ các lớp",
                                12.5,
                                TEXT,
                            ));
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
                                for (cid, name) in project.class_names.iter().enumerate() {
                                    let sel = state.config.required_class_ids.contains(&cid);
                                    if chip(ui, &display_class_name(name), sel).clicked() {
                                        if sel {
                                            state.config.required_class_ids.retain(|&id| id != cid);
                                        } else {
                                            state.config.required_class_ids.push(cid);
                                            state.config.required_class_ids.sort_unstable();
                                        }
                                        state.exported = None;
                                    }
                                }
                            });
                        }

                        ui.separator();

                        // Collapsible Advanced settings
                        egui::CollapsingHeader::new(theme::semibold_text("Nâng cao", 12.0, TEXT))
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 7.0;
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new("Chia theo")
                                            .size(11.5)
                                            .color(TEXT_SECONDARY),
                                    );
                                    let by_segment = "Từng đoạn video";
                                    let resolved = state.report.as_ref().map(|r| &*r.split_mode);
                                    let mode_lbl = match (&*state.config.split_mode, resolved) {
                                        ("segment", _) => by_segment,
                                        ("source", _) => "Từng video",
                                        (_, Some("segment")) => "Tự động · theo đoạn",
                                        (_, Some(_)) => "Tự động · theo video",
                                        (_, None) => "Tự động",
                                    };
                                    ComboBox::from_id_salt("dataset_split_mode")
                                        .width(170.0)
                                        .selected_text(mode_lbl)
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_value(
                                                    &mut state.config.split_mode,
                                                    "auto".to_owned(),
                                                    "Tự động",
                                                )
                                                .changed()
                                            {
                                                state.exported = None;
                                            }
                                            if ui
                                                .selectable_value(
                                                    &mut state.config.split_mode,
                                                    "source".to_owned(),
                                                    "Từng video",
                                                )
                                                .changed()
                                            {
                                                state.exported = None;
                                            }
                                            if ui
                                                .selectable_value(
                                                    &mut state.config.split_mode,
                                                    "segment".to_owned(),
                                                    "Từng đoạn video",
                                                )
                                                .changed()
                                            {
                                                state.exported = None;
                                            }
                                        });
                                });
                                if state.config.split_mode != "source" {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("Mỗi đoạn")
                                                .size(11.5)
                                                .color(TEXT_SECONDARY),
                                        );
                                        if ui
                                            .add(
                                                DragValue::new(&mut state.config.segment_seconds)
                                                    .range(1..=3600)
                                                    .suffix(" giây"),
                                            )
                                            .changed()
                                        {
                                            state.exported = None;
                                        }
                                    });
                                }
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new("Số xáo trộn")
                                            .size(11.5)
                                            .color(TEXT_SECONDARY),
                                    );
                                    if ui
                                        .add(
                                            DragValue::new(&mut state.config.seed)
                                                .range(0..=u32::MAX),
                                        )
                                        .changed()
                                    {
                                        state.exported = None;
                                    }
                                });
                                if ui
                                    .checkbox(
                                        &mut state.config.keep_splits,
                                        "Giữ tập của ảnh đã xuất",
                                    )
                                    .on_hover_text(
                                        "Ảnh đã xuất ở lại Train, Val hoặc Test như lần trước, chỉ ảnh mới được chia. Tắt để chia lại tất cả.",
                                    )
                                    .changed()
                                {
                                    state.exported = None;
                                }
                            });
                    });
            });
    });

    // Right column: Live Validation Report & Export
    let mut right_ui = ui.new_child(egui::UiBuilder::new().max_rect(right_rect));
    panel_frame().show(&mut right_ui, |ui| {
        ui.set_min_size(right_rect.size() - vec2(2.0, 2.0));
        let busy = state.validating || state.exporting;
        let report_ref = state.report.as_ref();
        let included = report_ref.map_or(0, |r| r.included_image_count);
        let ann_count = report_ref.map_or(0, |r| r.annotation_count);
        let sub = if report_ref.is_some() {
            format!(
                "{} ảnh sẽ xuất · {} box",
                format_vi_count(included),
                format_vi_count(ann_count)
            )
        } else if state.validating {
            "Đang tính...".to_owned()
        } else {
            "Chưa có số liệu".to_owned()
        };

        panel_heading(ui, "Xuất dataset", Some(&sub), |ui| {
            if icon_button(
                ui,
                if state.validating {
                    icons::LOADER_CIRCLE
                } else {
                    icons::REFRESH_CW
                },
                "Tính lại",
                !busy && engine_ready,
            )
            .clicked()
            {
                state.refresh_nonce = state.refresh_nonce.wrapping_add(1);
                state.validate_debounce_due = Some(Instant::now());
            }
        });

        ScrollArea::vertical()
            .id_salt("dataset_summary_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let inner_w = (ui.available_width() - 26.0).max(240.0);
                Frame::new()
                    .inner_margin(Margin::symmetric(13, 11))
                    .show(ui, |ui| {
                        ui.set_width(inner_w);
                        ui.set_max_width(inner_w);
                        ui.spacing_mut().item_spacing.y = 10.0;

                        if let Some(report) = state.report.clone() {
                            // Split proportional bar
                            let train_c = *report.split_counts.get("train").unwrap_or(&0);
                            let val_c = *report.split_counts.get("val").unwrap_or(&0);
                            let test_c = *report.split_counts.get("test").unwrap_or(&0);
                            let col_train = BLUE;
                            let col_val = OK;
                            let col_test = WARN;

                            if included > 0 {
                                let (bar_rect, _) =
                                    ui.allocate_exact_size(vec2(inner_w, 8.0), Sense::hover());
                                ui.painter().rect_filled(
                                    bar_rect,
                                    CornerRadius::same(4),
                                    Color32::from_rgb(0x29, 0x29, 0x35),
                                );
                                let mut x = bar_rect.left();
                                for (cnt, col) in
                                    [(train_c, col_train), (val_c, col_val), (test_c, col_test)]
                                {
                                    if cnt > 0 {
                                        let w = bar_rect.width() * (cnt as f32 / included as f32);
                                        let seg = Rect::from_min_size(
                                            pos2(x, bar_rect.top()),
                                            vec2(w, bar_rect.height()),
                                        );
                                        ui.painter().rect_filled(seg, CornerRadius::same(2), col);
                                        x += w;
                                    }
                                }
                            }

                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 16.0;
                                for (name, cnt, col) in [
                                    ("Train", train_c, col_train),
                                    ("Val", val_c, col_val),
                                    ("Test", test_c, col_test),
                                ] {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 5.0;
                                        let (dot, _) =
                                            ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                                        ui.painter().circle_filled(dot.center(), 3.8, col);
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{name}: {}",
                                                format_vi_count(cnt)
                                            ))
                                            .size(12.0)
                                            .color(TEXT),
                                        );
                                    });
                                }
                            });

                            ui.separator();

                            // Class distribution
                            ui.label(theme::semibold_text("Số box mỗi lớp", 12.0, TEXT));
                            for item in &report.class_distribution {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(display_class_name(&item.name))
                                            .size(11.5)
                                            .color(TEXT_SECONDARY),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(theme::medium_text(
                                            format_vi_count(item.box_count),
                                            11.5,
                                            TEXT,
                                        ));
                                    });
                                });
                            }
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Ảnh trống")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(theme::medium_text(
                                        format_vi_count(report.reviewed_negative_count),
                                        11.5,
                                        TEXT,
                                    ));
                                });
                            });

                            // Excluded section with jump links to Labeling tab
                            let pending_empty = report.pending_negative_candidate_count;
                            let unlabeled = report
                                .candidate_negative_excluded_count
                                .saturating_sub(pending_empty);
                            let excluded_rows: Vec<(usize, &str, Option<ImageFilter>)> = [
                                (
                                    report.pending_ai_image_excluded_count,
                                    "ảnh còn gợi ý AI chờ duyệt",
                                    Some(ImageFilter::PendingAi),
                                ),
                                (
                                    pending_empty,
                                    "ảnh trống chờ duyệt",
                                    Some(ImageFilter::EmptyPending),
                                ),
                                (unlabeled, "ảnh chưa có box", Some(ImageFilter::Todo)),
                                (
                                    report.unreviewed_annotation_excluded_count,
                                    "ảnh có box chưa duyệt",
                                    Some(ImageFilter::Todo),
                                ),
                                (
                                    report.missing_required_excluded_count,
                                    "ảnh thiếu lớp đã chọn",
                                    Some(ImageFilter::All),
                                ),
                                (
                                    report.negative_samples_excluded_count,
                                    "ảnh trống vượt mức tối đa",
                                    None,
                                ),
                            ]
                            .into_iter()
                            .filter(|(c, _, _)| *c > 0)
                            .collect();

                            if !excluded_rows.is_empty() {
                                ui.separator();
                                ui.label(theme::semibold_text("Ảnh không được xuất", 12.0, TEXT));
                                for (cnt, lbl, filter) in excluded_rows {
                                    let text = format!("{} {lbl}", format_vi_count(cnt));
                                    if let Some(f) = filter {
                                        let (r, resp) = ui.allocate_exact_size(
                                            vec2(inner_w, 26.0),
                                            Sense::click(),
                                        );
                                        apply_cursor(&resp, true);
                                        let bg = if resp.hovered() {
                                            BLUE_SOFT
                                        } else {
                                            theme::ROW_BG
                                        };
                                        ui.painter().rect(
                                            r,
                                            CornerRadius::same(5),
                                            bg,
                                            Stroke::new(
                                                1.0,
                                                if resp.hovered() {
                                                    BLUE_BORDER
                                                } else {
                                                    LINE_SOFT
                                                },
                                            ),
                                            StrokeKind::Inside,
                                        );
                                        let g = ui.painter().layout_no_wrap(
                                            text,
                                            egui::FontId::new(11.5, theme::font_medium()),
                                            TEXT_SECONDARY,
                                        );
                                        ui.painter().galley(
                                            pos2(r.left() + 8.0, r.center().y - g.size().y * 0.5),
                                            g,
                                            TEXT_SECONDARY,
                                        );
                                        ui.painter().text(
                                            pos2(r.right() - 12.0, r.center().y),
                                            egui::Align2::CENTER_CENTER,
                                            icons::ARROW_UP_RIGHT,
                                            egui::FontId::new(12.5, theme::font_lucide()),
                                            TEXT_MUTED,
                                        );
                                        if resp.clicked() {
                                            commands.push(DatasetCommand::JumpToLabelFilter(f));
                                        }
                                    } else {
                                        ui.label(
                                            egui::RichText::new(text).size(11.5).color(TEXT_MUTED),
                                        );
                                    }
                                }
                            }

                            // Errors & collapsible Warnings
                            if !report.errors.is_empty() {
                                ui.separator();
                                for err in &report.errors {
                                    Frame::new()
                                        .fill(DANGER_BG)
                                        .stroke(Stroke::new(1.0, DANGER_BORDER))
                                        .corner_radius(CornerRadius::same(5))
                                        .inner_margin(Margin::symmetric(8, 6))
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(err)
                                                        .size(11.5)
                                                        .color(DANGER_TEXT),
                                                )
                                                .wrap(),
                                            );
                                        });
                                }
                            }

                            if !report.warnings.is_empty() {
                                egui::CollapsingHeader::new(theme::medium_text(
                                    format!("{} lưu ý", report.warnings.len()),
                                    11.5,
                                    WARN,
                                ))
                                .default_open(false)
                                .show(ui, |ui| {
                                    for w in &report.warnings {
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(w)
                                                    .size(11.0)
                                                    .color(TEXT_SECONDARY),
                                            )
                                            .wrap(),
                                        );
                                    }
                                });
                            }
                        }

                        if let Some(err) = state.error.as_deref() {
                            ui.add(
                                egui::Label::new(egui::RichText::new(err).size(11.5).color(DANGER))
                                    .wrap(),
                            );
                        }

                        ui.separator();

                        // Output folder & Export CTA
                        let out_label = if state.output_directory.trim().is_empty() {
                            "Chọn thư mục lưu".to_owned()
                        } else {
                            shorten_middle_path(&state.output_directory, 36)
                        };
                        if styled_button(
                            ui,
                            Some(icons::FOLDER_OPEN),
                            &out_label,
                            ButtonTone::Secondary,
                            !state.exporting,
                            true,
                        )
                        .clicked()
                        {
                            commands.push(DatasetCommand::PickOutputDir);
                        }

                        let validation_current = state
                            .report
                            .as_ref()
                            .is_some_and(|r| r.valid && state.validated_key == config_key);
                        let export_enabled =
                            engine_ready && validation_current && included > 0 && !busy;
                        let export_lbl = if state.exporting {
                            "Đang xuất...".to_owned()
                        } else {
                            format!("Xuất {} ảnh", format_vi_count(included))
                        };
                        if styled_button(
                            ui,
                            Some(if state.exporting {
                                icons::LOADER_CIRCLE
                            } else {
                                icons::DOWNLOAD
                            }),
                            &export_lbl,
                            ButtonTone::Primary,
                            export_enabled,
                            true,
                        )
                        .clicked()
                        {
                            let out_opt = if state.output_directory.trim().is_empty() {
                                None
                            } else {
                                Some(state.output_directory.clone())
                            };
                            commands.push(DatasetCommand::Export {
                                args: state
                                    .config
                                    .to_validate_args(proj_path, project.class_names.len()),
                                output_dir: out_opt,
                            });
                        }

                        // Exported result banner
                        if let Some(exp) = state.exported.clone() {
                            let copied = state
                                .copied_until
                                .is_some_and(|until| Instant::now() < until);
                            if let Some(until) = state.copied_until {
                                let now = Instant::now();
                                if now < until {
                                    ui.ctx().request_repaint_after(until - now);
                                } else {
                                    state.copied_until = None;
                                }
                            }
                            Frame::new()
                                .fill(Color32::from_rgb(0x1d, 0x1d, 0x29))
                                .stroke(Stroke::new(1.0, Color32::from_rgb(0x28, 0x62, 0x45)))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(10))
                                .show(ui, |ui| {
                                    ui.spacing_mut().item_spacing.y = 6.0;
                                    ui.label(theme::semibold_text(
                                        format!("Đã xuất {} ảnh", format_vi_count(exp.image_count)),
                                        12.0,
                                        OK,
                                    ));
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(&exp.path)
                                                .size(11.0)
                                                .color(TEXT_SECONDARY),
                                        )
                                        .wrap(),
                                    );
                                    ui.horizontal(|ui| {
                                        if styled_button(
                                            ui,
                                            Some(icons::FOLDER_OPEN),
                                            "Mở thư mục",
                                            ButtonTone::Secondary,
                                            true,
                                            false,
                                        )
                                        .clicked()
                                        {
                                            commands.push(DatasetCommand::OpenExportDir(
                                                exp.path.clone(),
                                            ));
                                        }
                                        if styled_button(
                                            ui,
                                            Some(if copied { icons::CHECK } else { icons::COPY }),
                                            if copied {
                                                "Đã sao chép"
                                            } else {
                                                "Sao chép đường dẫn"
                                            },
                                            ButtonTone::Secondary,
                                            true,
                                            false,
                                        )
                                        .clicked()
                                        {
                                            ui.ctx().copy_text(exp.path.clone());
                                            state.copied_until =
                                                Some(Instant::now() + Duration::from_millis(1800));
                                        }
                                    });
                                });
                        }
                    });
            });
    });

    commands
}
