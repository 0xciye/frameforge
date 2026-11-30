#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
#[path = "../assets/icons/lucide.rs"]
mod icons;
mod state;
mod textures;
mod theme;
mod ui;

use std::collections::{HashMap, HashSet};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{
    Align, Align2, Color32, CornerRadius, Frame, Id, Key, Layout, Margin, Stroke, StrokeKind, Vec2,
    ViewportBuilder, ViewportCommand,
};
use egui_wgpu::{SurfaceConfig, WgpuConfiguration, WgpuSetup, wgpu};
use serde_json::{Value, json};

use crate::backend::Backend;
use crate::backend::security::{
    open_directory_in_explorer, validate_extension, validate_path_limit,
};
use crate::backend::types::{
    BackendEvent, EngineStatus, HealthResponse, ImportDryRun, InferenceCapabilities, JobId,
};
use crate::backend::worker::WORKER_CANCELLED;
use crate::state::prefs::UiPrefs;
use crate::state::project::{
    Annotation, MediaSource, NegativeCandidate, ProjectImage, ProjectState, format_vi_count,
    project_name_from_path, project_path_for_image_folder,
};
use crate::state::session::{SessionSnapshot, session_save_delay_ms};
use crate::textures::{ImageTextureCache, PreviewTextureLoader, ThumbnailTextureCache};
use crate::theme::{
    APP_BG, BLUE, DEFAULT_UI_SCALE, LINE_SOFT, MAX_UI_SCALE, MIN_UI_SCALE, OK, STATUSBAR_HEIGHT,
    TEXT, TEXT_MUTED, TOPBAR_BG,
};
use crate::ui::dataset::{
    DatasetCommand, DatasetExportResult, DatasetReport, DatasetWorkspaceState, show_dataset_tab,
};
use crate::ui::extract::options::{ExtractionOptions, ExtractionProgress};
use crate::ui::extract::{ExtractCommand, ExtractWorkspaceState, show_extract_tab};
use crate::ui::label::canvas::SaveStatus;
use crate::ui::label::model_panel::{InferenceProgressState, RegisteredModel};
use crate::ui::label::{LabelCommand, LabelWorkspaceState, show_label_tab};
use crate::ui::steps::show_step_bar;
use crate::ui::toolbar::{ActiveTab, ToolbarAction, show_toolbar};
use crate::ui::widgets::{confirm_modal, error_banner};

/// UI preferences are written at most once per second instead of on every image switch.
const PREFS_SAVE_DELAY: Duration = Duration::from_secs(1);

const APP_ICON_PNG: &[u8] = include_bytes!("../assets/icons/icon-128.png");

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    Switch,
    Zoom4k,
    Scroll100k,
}

struct LaunchArgs {
    initial_tab: ActiveTab,
    initial_project: Option<PathBuf>,
    screenshot_out: Option<PathBuf>,
    bench_mode: Option<BenchMode>,
    bench_out: Option<PathBuf>,
}

fn parse_launch_args() -> LaunchArgs {
    let mut initial_tab = ActiveTab::Extract;
    let mut initial_project = None;
    let mut screenshot_out = None;
    let mut bench_mode = None;
    let mut bench_out = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--tab" => {
                if let Some(val) = args.next() {
                    initial_tab = match val.as_str() {
                        "label" => ActiveTab::Label,
                        "dataset" => ActiveTab::Dataset,
                        _ => ActiveTab::Extract,
                    };
                }
            }
            "--project" => {
                if let Some(val) = args.next() {
                    initial_project = Some(PathBuf::from(val));
                }
            }
            "--screenshot" => {
                if let Some(val) = args.next() {
                    screenshot_out = Some(PathBuf::from(val));
                }
            }
            "--bench" => {
                if let Some(val) = args.next() {
                    bench_mode = match val.as_str() {
                        "switch" => Some(BenchMode::Switch),
                        "zoom4k" => Some(BenchMode::Zoom4k),
                        "scroll100k" => Some(BenchMode::Scroll100k),
                        _ => None,
                    };
                    if bench_mode.is_some() {
                        initial_tab = ActiveTab::Label;
                    }
                }
            }
            "--bench-out" => {
                if let Some(val) = args.next() {
                    bench_out = Some(PathBuf::from(val));
                }
            }
            _ => {}
        }
    }
    LaunchArgs {
        initial_tab,
        initial_project,
        screenshot_out,
        bench_mode,
        bench_out,
    }
}

fn load_window_icon() -> Option<Arc<egui::IconData>> {
    let img = image::load_from_memory(APP_ICON_PNG).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    Some(Arc::new(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    }))
}

#[derive(Clone)]
enum PendingJob {
    CreateProject {
        path: String,
        then_import: Option<Vec<String>>,
    },
    RelocateBeforeOpen {
        path: String,
        then_import: Option<Vec<String>>,
    },
    LoadProject {
        path: String,
        then_import: Option<Vec<String>>,
        switch_to_label: bool,
        preserve_active_image: bool,
    },
    SaveProject {
        path: String,
        then_import: Option<Vec<String>>,
    },
    ImportDryRun {
        project_path: String,
        input_paths: Vec<String>,
    },
    ImportCommit {
        project_path: String,
    },
    LoadSession,
    SaveSession,
    SaveAnnotations {
        image_path: String,
        status: String,
    },
    SetProjectClasses {
        class_names: Vec<String>,
        select_model_id: Option<String>,
    },
    DeleteClass {
        project_path: String,
    },
    DeleteImages {
        deleted_path: String,
        next_path: Option<String>,
    },
    BulkReviewImages,
    ListModels,
    ImportModel,
    DeleteModel,
    PredictSingle {
        image_path: String,
        checkpoint: String,
        fingerprint: String,
    },
    SaveAiSuggestions {
        image_path: String,
        skipped_large: i64,
    },
    AutoLabelBatch {
        project_path: String,
    },
    ReviewNegativeCandidate {
        project_path: String,
        action: String,
    },
    InspectSources {
        input_paths: Vec<String>,
    },
    ExtractFrames,
    ValidateDataset {
        config_key: String,
    },
    ExportDataset,
}

enum ActiveModal {
    ConfirmNew,
    ConfirmOpen(Option<String>),
    ConfirmClose,
    MissingImages {
        project_path: String,
        still_missing: usize,
        then_import: Option<Vec<String>>,
    },
    ImportJsonReview {
        project_path: String,
        input_paths: Vec<String>,
        found_images: usize,
        json_images: usize,
    },
    ConfirmDeleteImage {
        image_path: String,
        box_count: usize,
        next_path: Option<String>,
    },
    ConfirmBulkReview {
        image_paths: Vec<String>,
        empty_count: usize,
    },
    ConfirmDeleteModel {
        run_id: String,
        label: String,
    },
    ConfirmAdoptModelClasses {
        run_id: String,
        model_label: String,
        model_classes: Vec<String>,
        project_classes: Vec<String>,
    },
    ConfirmResuggestImage {
        checkpoint: String,
        image_path: String,
        fingerprint: String,
        confidence: f64,
        human_boxes: usize,
    },
    ConfirmResuggestBatch {
        checkpoint: String,
        confidence: f64,
        count: usize,
    },
    ConfirmDeleteClass {
        class_id: usize,
        class_name: String,
        box_count: usize,
    },
    ConfirmImportImagesOrSources {
        input_paths: Vec<String>,
        sources: Vec<MediaSource>,
    },
    ConfirmOverwriteExtract {
        source_paths: Vec<String>,
        output_dir: String,
        options: ExtractionOptions,
    },
}

struct BenchRunner {
    mode: BenchMode,
    out_path: Option<PathBuf>,
    started: bool,
    step: usize,
    switch_started_at: Option<Instant>,
    switch_latencies_ms: Vec<f64>,
    ui_frame_times_ms: Vec<f64>,
    last_frame_end: Option<Instant>,
    frame_intervals_ms: Vec<f64>,
}

impl BenchRunner {
    fn new(mode: BenchMode, out_path: Option<PathBuf>) -> Self {
        Self {
            mode,
            out_path,
            started: false,
            step: 0,
            switch_started_at: None,
            switch_latencies_ms: Vec::new(),
            ui_frame_times_ms: Vec::new(),
            last_frame_end: None,
            frame_intervals_ms: Vec::new(),
        }
    }

    fn write_report_and_close(&self, ctx: &egui::Context, report: &Value) {
        let text = serde_json::to_string_pretty(report).unwrap_or_default();
        if let Some(p) = &self.out_path {
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(p, &text);
        }
        println!("{text}");
        ctx.send_viewport_cmd(ViewportCommand::Close);
    }
}

fn percentile_ms(samples: &[f64], pct: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct FrameForgeApp {
    backend: Backend,
    textures: ImageTextureCache,
    preview_loader: PreviewTextureLoader,
    thumbs: ThumbnailTextureCache,
    engine_status: EngineStatus,
    engine_version: Option<String>,
    gpu_ready: bool,
    gpu_error: Option<String>,

    project: ProjectState,
    project_revision: u64,
    /// Changes only when images are added, removed or replaced; label edits keep it.
    image_set_revision: u64,
    cached_counts: (u64, usize, usize),
    project_path: Option<String>,
    dirty: bool,
    prefs: UiPrefs,
    prefs_save_due: Option<Instant>,

    pending_jobs: HashMap<JobId, PendingJob>,
    active_inference_job: Option<JobId>,
    active_extract_job: Option<JobId>,
    importing: bool,
    opening_project: bool,
    session_loaded: bool,
    user_interacted_project: bool,
    initial_project: Option<PathBuf>,

    session_dirty_since: Option<Instant>,
    session_save_due: Option<Instant>,
    saved_notice_until: Option<Instant>,

    active_modal: Option<ActiveModal>,
    allow_close: bool,

    active_tab: ActiveTab,
    ui_scale: f32,
    gpu_label: String,
    status_text: String,
    error_message: Option<String>,
    extract: ExtractWorkspaceState,
    label: LabelWorkspaceState,
    dataset: DatasetWorkspaceState,
    screenshot_out: Option<PathBuf>,
    frame_counter: u32,
    bench: Option<BenchRunner>,
}

impl FrameForgeApp {
    fn new(cc: &eframe::CreationContext<'_>, launch: LaunchArgs) -> Self {
        theme::install_fonts_and_theme(&cc.egui_ctx);

        let repaint_ctx = cc.egui_ctx.clone();
        let repaint: Arc<dyn Fn() + Send + Sync> = Arc::new(move || repaint_ctx.request_repaint());
        let backend = Backend::new(Arc::clone(&repaint));
        let textures = ImageTextureCache::new(Arc::clone(&repaint));
        let preview_loader = PreviewTextureLoader::new(Arc::clone(&repaint));
        let thumbs = ThumbnailTextureCache::new(repaint);
        let prefs = UiPrefs::load(backend.app_data_dir());
        let ui_scale = prefs.ui_scale.clamp(MIN_UI_SCALE, MAX_UI_SCALE);
        cc.egui_ctx.set_zoom_factor(ui_scale);

        backend.run_short("health", json!({}));
        backend.run_short("inference_capabilities", json!({}));

        let gpu_label = cc
            .wgpu_render_state
            .as_ref()
            .map(|rs| {
                let info = rs.adapter.get_info();
                format!("wgpu {:?} · {}", info.backend, info.name)
            })
            .unwrap_or_else(|| "wgpu".to_owned());

        let extract = ExtractWorkspaceState {
            source_width: prefs.source_width,
            settings_width: prefs.settings_width,
            gallery_height: prefs.gallery_height,
            ..Default::default()
        };
        let mut label = LabelWorkspaceState::default();
        label.list_width = prefs.label_list_width;
        label.ai_panel_open = prefs.ai_panel_open;

        let mut app = Self {
            backend,
            textures,
            preview_loader,
            thumbs,
            engine_status: EngineStatus::Checking,
            engine_version: None,
            gpu_ready: false,
            gpu_error: None,
            project: ProjectState::default(),
            project_revision: 1,
            image_set_revision: 1,
            cached_counts: (0, 0, 0),
            project_path: None,
            dirty: false,
            prefs,
            prefs_save_due: None,
            pending_jobs: HashMap::new(),
            active_inference_job: None,
            active_extract_job: None,
            importing: false,
            opening_project: false,
            session_loaded: false,
            user_interacted_project: false,
            initial_project: launch.initial_project,
            session_dirty_since: None,
            session_save_due: None,
            saved_notice_until: None,
            active_modal: None,
            allow_close: false,
            active_tab: launch.initial_tab,
            ui_scale,
            gpu_label,
            status_text: "Đang kiểm tra engine".to_owned(),
            error_message: None,
            extract,
            label,
            dataset: DatasetWorkspaceState::default(),
            screenshot_out: launch.screenshot_out,
            frame_counter: 0,
            bench: launch
                .bench_mode
                .map(|m| BenchRunner::new(m, launch.bench_out)),
        };

        app.refresh_models();

        if let Some(proj) = app.initial_project.take() {
            app.user_interacted_project = true;
            app.session_loaded = true;
            app.begin_open_project(proj.to_string_lossy().into_owned(), None);
        }

        app
    }

    fn bump_project_revision(&mut self) {
        self.image_set_revision = self.image_set_revision.wrapping_add(1);
        self.bump_label_revision();
    }

    fn bump_label_revision(&mut self) {
        self.project_revision = self.project_revision.wrapping_add(1);
    }

    fn todo_and_reviewed_counts(&mut self) -> (usize, usize) {
        if self.cached_counts.0 != self.project_revision {
            self.cached_counts = (
                self.project_revision,
                self.project.todo_count(),
                self.project.reviewed_count(),
            );
        }
        (self.cached_counts.1, self.cached_counts.2)
    }

    fn image_mut(&mut self, path: &str) -> Option<&mut ProjectImage> {
        let index = self
            .label
            .image_index(path)
            .filter(|&i| {
                self.project
                    .images
                    .get(i)
                    .is_some_and(|img| img.path == path)
            })
            .or_else(|| self.project.images.iter().position(|img| img.path == path))?;
        self.project.images.get_mut(index)
    }

    fn has_pending_label_save(&self, path: &str) -> bool {
        self.pending_jobs.values().any(|job| {
            matches!(job, PendingJob::SaveAnnotations { image_path, .. } if image_path == path)
        })
    }

    fn schedule_prefs_save(&mut self) {
        self.prefs_save_due
            .get_or_insert_with(|| Instant::now() + PREFS_SAVE_DELAY);
    }

    fn tick_prefs_save(&mut self, ctx: &egui::Context) {
        let Some(due) = self.prefs_save_due else {
            return;
        };
        let now = Instant::now();
        if now >= due {
            self.save_prefs();
        } else {
            ctx.request_repaint_after(due - now);
        }
    }

    fn save_prefs(&mut self) {
        self.prefs_save_due = None;
        self.prefs.source_width = self.extract.source_width;
        self.prefs.settings_width = self.extract.settings_width;
        self.prefs.gallery_height = self.extract.gallery_height;
        self.prefs.label_list_width = self.label.list_width;
        self.prefs.ai_panel_open = self.label.ai_panel_open;
        self.prefs.ui_scale = self.ui_scale;
        self.prefs.save(self.backend.app_data_dir());
    }

    fn refresh_models(&mut self) {
        self.label.models_loading = true;
        self.label.model_error = None;
        let id = self.backend.run_short("list_models", json!({}));
        self.pending_jobs.insert(id, PendingJob::ListModels);
    }

    fn schedule_session_save(&mut self) {
        if self.bench.is_some() {
            return;
        }
        let now = Instant::now();
        let first = *self.session_dirty_since.get_or_insert(now);
        let elapsed_ms = now.saturating_duration_since(first).as_millis() as u64;
        let light = self.project_path.is_some() && !self.dirty;
        let delay = session_save_delay_ms(self.project.images.len(), light, elapsed_ms);
        self.session_save_due = Some(now + Duration::from_millis(delay));
    }

    fn tick_session_autosave(&mut self, ctx: &egui::Context) {
        let Some(due) = self.session_save_due else {
            return;
        };
        let now = Instant::now();
        if now < due {
            ctx.request_repaint_after(due.saturating_duration_since(now));
            return;
        }
        self.session_save_due = None;
        self.session_dirty_since = None;

        let light = self.project_path.is_some() && !self.dirty;
        let light_project = light.then(|| {
            json!({
                "id": self.project.id,
                "name": self.project.name,
                "settings_version": self.project.settings_version,
                "sources": [],
                "settings": self.project.settings,
                "images": [],
                "class_names": self.project.class_names,
            })
        });
        let tab_name = match self.active_tab {
            ActiveTab::Extract => "extract",
            ActiveTab::Label => "label",
            ActiveTab::Dataset => "dataset",
        };
        let session_meta = json!({
            "project_path": self.project_path,
            "active_tab": tab_name,
            "light": light,
            "dirty": self.dirty,
        });
        let job_id = match light_project {
            Some(project) => self.backend.run_write(
                "save_session",
                json!({ "project": project, "session": session_meta }),
            ),
            None => self
                .backend
                .save_session(self.project.clone(), session_meta),
        };
        self.pending_jobs.insert(job_id, PendingJob::SaveSession);
    }

    fn has_unsaved_or_active_work(&self) -> bool {
        self.dirty
            || self.backend.has_active_worker_jobs()
            || self.label.inference_busy
            || self.extract.extracting
    }

    fn request_new_project(&mut self) {
        if self.has_unsaved_or_active_work() {
            self.active_modal = Some(ActiveModal::ConfirmNew);
        } else {
            self.pick_and_create_project(None);
        }
    }

    fn pick_and_create_project(&mut self, then_import: Option<Vec<String>>) {
        let picked = rfd::FileDialog::new()
            .set_title("Tạo dự án FrameForge mới")
            .add_filter("Dự án FrameForge", &["ffproj"])
            .set_file_name("du-an.ffproj")
            .save_file();
        let Some(mut path) = picked else {
            return;
        };
        if path.extension().is_none() {
            path.set_extension("ffproj");
        }
        let path_str = path.to_string_lossy().into_owned();
        self.dispatch_create_project(path_str, then_import);
    }

    fn dispatch_create_project(&mut self, path: String, then_import: Option<Vec<String>>) {
        if let Err(err) = validate_extension(Path::new(&path), "ffproj") {
            self.error_message = Some(err);
            return;
        }
        let name = project_name_from_path(Path::new(&path));
        self.user_interacted_project = true;
        self.status_text = format!("Đang tạo dự án {name}");
        let job_id = self.backend.run_write(
            "create_project",
            json!({
                "path": path,
                "name": name,
            }),
        );
        self.pending_jobs
            .insert(job_id, PendingJob::CreateProject { path, then_import });
    }

    fn request_open_project(&mut self, path: Option<String>) {
        if self.has_unsaved_or_active_work() {
            self.active_modal = Some(ActiveModal::ConfirmOpen(path));
        } else {
            self.open_project_or_dialog(path);
        }
    }

    fn open_project_or_dialog(&mut self, path: Option<String>) {
        let target = match path {
            Some(p) => p,
            None => {
                let picked = rfd::FileDialog::new()
                    .set_title("Mở dự án FrameForge")
                    .add_filter("Dự án FrameForge", &["ffproj"])
                    .pick_file();
                let Some(p) = picked else {
                    return;
                };
                p.to_string_lossy().into_owned()
            }
        };
        self.begin_open_project(target, None);
    }

    fn begin_open_project(&mut self, path: String, then_import: Option<Vec<String>>) {
        if let Err(err) = validate_extension(Path::new(&path), "ffproj") {
            self.error_message = Some(err);
            return;
        }
        self.user_interacted_project = true;
        self.opening_project = true;
        self.status_text = format!("Đang mở {}", project_name_from_path(Path::new(&path)));
        let job_id = self
            .backend
            .run_write("relocate_images", json!({ "path": path }));
        self.pending_jobs
            .insert(job_id, PendingJob::RelocateBeforeOpen { path, then_import });
    }

    fn dispatch_load_project(
        &mut self,
        path: String,
        then_import: Option<Vec<String>>,
        switch_to_label: bool,
        preserve_active_image: bool,
    ) {
        let job_id = self.backend.load_project(&path);
        self.pending_jobs.insert(
            job_id,
            PendingJob::LoadProject {
                path,
                then_import,
                switch_to_label,
                preserve_active_image,
            },
        );
    }

    fn request_save_project(&mut self, then_import: Option<Vec<String>>) {
        let target = if let Some(existing) = self.project_path.clone() {
            existing
        } else {
            let picked = rfd::FileDialog::new()
                .set_title("Lưu dự án FrameForge")
                .add_filter("Dự án FrameForge", &["ffproj"])
                .set_file_name("du-an.ffproj")
                .save_file();
            let Some(mut p) = picked else {
                return;
            };
            if p.extension().is_none() {
                p.set_extension("ffproj");
            }
            p.to_string_lossy().into_owned()
        };
        if let Err(err) = validate_extension(Path::new(&target), "ffproj") {
            self.error_message = Some(err);
            return;
        }
        self.project.name = project_name_from_path(Path::new(&target));
        self.status_text = "Đang lưu dự án".to_owned();
        let job_id = self.backend.save_project(&target, self.project.clone());
        self.pending_jobs.insert(
            job_id,
            PendingJob::SaveProject {
                path: target,
                then_import,
            },
        );
    }

    fn request_import_images(&mut self) {
        let Some(folders) = rfd::FileDialog::new()
            .set_title("Chọn thư mục ảnh để nhập")
            .pick_folders()
        else {
            return;
        };
        let input_paths: Vec<String> = folders
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        self.begin_import_paths(input_paths);
    }

    fn begin_import_paths(&mut self, input_paths: Vec<String>) {
        if input_paths.is_empty() {
            return;
        }
        let path_bufs: Vec<PathBuf> = input_paths.iter().map(PathBuf::from).collect();
        if let Err(err) = validate_path_limit(&path_bufs) {
            self.error_message = Some(err);
            return;
        }

        if let Some(proj_path) = self.project_path.clone() {
            self.dispatch_import_dry_run(proj_path, input_paths);
            return;
        }

        let is_empty_workspace = self.project.images.is_empty() && self.project.sources.is_empty();
        if is_empty_workspace {
            let first = Path::new(&input_paths[0]);
            let base_folder = if first.is_dir() {
                first
            } else {
                first.parent().unwrap_or(first)
            };
            let auto_proj = project_path_for_image_folder(base_folder);
            let auto_str = auto_proj.to_string_lossy().into_owned();
            if auto_proj.is_file() {
                self.begin_open_project(auto_str, Some(input_paths));
            } else {
                self.dispatch_create_project(auto_str, Some(input_paths));
            }
        } else {
            self.request_save_project(Some(input_paths));
        }
    }

    fn dispatch_import_dry_run(&mut self, project_path: String, input_paths: Vec<String>) {
        self.importing = true;
        self.status_text = "Đang quét ảnh cần nhập".to_owned();
        let job_id = self.backend.run_short(
            "import_images",
            json!({
                "path": project_path,
                "paths": input_paths,
                "mark_reviewed": false,
                "dry_run": true,
            }),
        );
        self.pending_jobs.insert(
            job_id,
            PendingJob::ImportDryRun {
                project_path,
                input_paths,
            },
        );
    }

    fn dispatch_import_commit(
        &mut self,
        project_path: String,
        input_paths: Vec<String>,
        mark_reviewed: bool,
    ) {
        self.importing = true;
        self.status_text = "Đang nhập ảnh vào dự án".to_owned();
        let job_id = self.backend.run_write(
            "import_images",
            json!({
                "path": project_path,
                "paths": input_paths,
                "mark_reviewed": mark_reviewed,
                "dry_run": false,
            }),
        );
        self.pending_jobs
            .insert(job_id, PendingJob::ImportCommit { project_path });
    }

    fn dispatch_predict_single(
        &mut self,
        checkpoint: String,
        image_path: String,
        fingerprint: String,
        confidence: f64,
    ) {
        self.label.inference_busy = true;
        self.label.inference_cancelling = false;
        self.label.inference_progress = Some(InferenceProgressState {
            stage: "init".to_owned(),
            ..Default::default()
        });
        self.label.inference_message = None;
        self.label.inference_error = None;
        let job_id = self.backend.run_worker(
            "predict_crops",
            json!({
                "checkpoint": checkpoint,
                "images": [image_path],
                "confidence_threshold": confidence,
            }),
        );
        self.active_inference_job = Some(job_id);
        self.pending_jobs.insert(
            job_id,
            PendingJob::PredictSingle {
                image_path,
                checkpoint,
                fingerprint,
            },
        );
    }

    fn dispatch_batch_inference(&mut self, checkpoint: String, confidence: f64, replace: bool) {
        let Some(project_path) = self.project_path.clone() else {
            return;
        };
        if replace {
            self.label.history.clear_all();
            self.label.save_states.clear();
        }
        self.label.inference_busy = true;
        self.label.inference_cancelling = false;
        self.label.inference_progress = Some(InferenceProgressState {
            stage: "project_init".to_owned(),
            ..Default::default()
        });
        self.label.inference_message = None;
        self.label.inference_error = None;
        let job_id = self.backend.run_worker(
            "auto_label_project",
            json!({
                "path": project_path,
                "checkpoint": checkpoint,
                "confidence_threshold": confidence,
                "replace": replace,
            }),
        );
        self.active_inference_job = Some(job_id);
        self.pending_jobs
            .insert(job_id, PendingJob::AutoLabelBatch { project_path });
    }

    fn handle_label_commands(&mut self, commands: Vec<LabelCommand>) {
        for cmd in commands {
            match cmd {
                LabelCommand::SaveAnnotations {
                    image_path,
                    annotations,
                    status,
                    fingerprint,
                } => {
                    // Optimistically update local state so canvas/list respond immediately at 0 ms
                    if let Some(img) = self.image_mut(&image_path) {
                        img.annotations = annotations.clone();
                        img.status = status.clone();
                    }
                    self.bump_label_revision();
                    if let Some(proj_path) = self.project_path.clone() {
                        let job_id = self.backend.run_write(
                            "save_annotations",
                            json!({
                                "path": proj_path,
                                "image_path": image_path,
                                "annotations": annotations,
                                "status": status,
                                "image_fingerprint": fingerprint,
                            }),
                        );
                        self.pending_jobs
                            .insert(job_id, PendingJob::SaveAnnotations { image_path, status });
                    }
                }
                LabelCommand::SetProjectClasses {
                    class_names,
                    select_model_id,
                } => {
                    if let Some(proj_path) = self.project_path.clone() {
                        let job_id = self.backend.run_write(
                            "set_project_classes",
                            json!({
                                "path": proj_path,
                                "class_names": class_names,
                            }),
                        );
                        self.pending_jobs.insert(
                            job_id,
                            PendingJob::SetProjectClasses {
                                class_names,
                                select_model_id,
                            },
                        );
                    } else {
                        self.label.applying_classes = false;
                        self.error_message =
                            Some("Hãy lưu dự án trước khi khai báo lớp.".to_owned());
                    }
                }
                LabelCommand::DeleteClass {
                    class_id,
                    class_name,
                    box_count,
                } => {
                    self.active_modal = Some(ActiveModal::ConfirmDeleteClass {
                        class_id,
                        class_name,
                        box_count,
                    });
                }
                LabelCommand::DeleteImage {
                    image_path,
                    box_count,
                    next_path,
                } => {
                    self.active_modal = Some(ActiveModal::ConfirmDeleteImage {
                        image_path,
                        box_count,
                        next_path,
                    });
                }
                LabelCommand::BulkReviewImages {
                    image_paths,
                    empty_count,
                } => {
                    self.active_modal = Some(ActiveModal::ConfirmBulkReview {
                        image_paths,
                        empty_count,
                    });
                }
                LabelCommand::ImportModel => {
                    if let Some(file) = rfd::FileDialog::new()
                        .set_title("Chọn model YOLO ONNX")
                        .add_filter("YOLO ONNX", &["onnx"])
                        .pick_file()
                    {
                        if let Err(err) = validate_extension(&file, "onnx") {
                            self.label.model_error = Some(err);
                        } else {
                            self.label.model_import_busy = true;
                            self.label.model_error = None;
                            self.label.inference_error = None;
                            self.label.inference_message = None;
                            let id = self.backend.run_write(
                                "import_yolo_checkpoint",
                                json!({
                                    "path": file.to_string_lossy(),
                                    "trust_source": true,
                                }),
                            );
                            self.pending_jobs.insert(id, PendingJob::ImportModel);
                        }
                    }
                }
                LabelCommand::DeleteModel(run_id) => {
                    let label = self
                        .label
                        .models
                        .iter()
                        .find(|m| m.run_id == run_id)
                        .map(RegisteredModel::short_label)
                        .unwrap_or_else(|| run_id.clone());
                    self.active_modal = Some(ActiveModal::ConfirmDeleteModel { run_id, label });
                }
                LabelCommand::RefreshModels => {
                    self.refresh_models();
                }
                LabelCommand::PredictCurrent {
                    checkpoint,
                    image_path,
                    fingerprint,
                    confidence,
                    human_boxes,
                } => {
                    if human_boxes > 0 {
                        self.active_modal = Some(ActiveModal::ConfirmResuggestImage {
                            checkpoint,
                            image_path,
                            fingerprint,
                            confidence,
                            human_boxes,
                        });
                    } else {
                        self.dispatch_predict_single(
                            checkpoint,
                            image_path,
                            fingerprint,
                            confidence,
                        );
                    }
                }
                LabelCommand::StartBatchInference {
                    checkpoint,
                    confidence,
                    replace,
                    count,
                } => {
                    if replace {
                        self.active_modal = Some(ActiveModal::ConfirmResuggestBatch {
                            checkpoint,
                            confidence,
                            count,
                        });
                    } else {
                        self.dispatch_batch_inference(checkpoint, confidence, false);
                    }
                }
                LabelCommand::CancelInference => {
                    if let Some(job_id) = self.active_inference_job {
                        self.label.inference_cancelling = true;
                        if let Err(err) = self.backend.cancel_worker(job_id) {
                            self.label.inference_error = Some(err);
                            self.label.inference_cancelling = false;
                        }
                    }
                }
                LabelCommand::ReviewNegativeCandidate {
                    candidate_id,
                    action,
                    fingerprint,
                } => {
                    if let Some(proj_path) = self.project_path.clone() {
                        let job_id = self.backend.run_write(
                            "review_ai_negative_candidate",
                            json!({
                                "path": proj_path,
                                "candidate_id": candidate_id,
                                "action": action,
                                "image_fingerprint": fingerprint,
                            }),
                        );
                        self.pending_jobs.insert(
                            job_id,
                            PendingJob::ReviewNegativeCandidate {
                                project_path: proj_path,
                                action,
                            },
                        );
                    }
                }
                LabelCommand::ImportImages => {
                    self.request_import_images();
                }
                LabelCommand::ActiveImageChanged(path) => {
                    if let Some(proj_path) = self.project_path.clone() {
                        self.prefs.set_last_image(&proj_path, &path);
                        self.schedule_prefs_save();
                    }
                }
            }
        }
    }

    fn dispatch_inspect_sources(&mut self, input_paths: Vec<String>) {
        if input_paths.is_empty() {
            return;
        }
        self.status_text = "Đang kiểm tra nguồn media".to_owned();
        let id = self
            .backend
            .run_short("inspect_sources", json!({ "paths": input_paths }));
        self.pending_jobs
            .insert(id, PendingJob::InspectSources { input_paths });
    }

    fn add_media_sources(&mut self, sources: Vec<MediaSource>) {
        let mut added_count = 0usize;
        for src in sources {
            let p = src.path.clone();
            if !self.project.sources.iter().any(|s| s.path == p) {
                self.project.sources.push(src);
                added_count += 1;
            }
            self.extract.selected_paths.insert(p.clone());
            if self.extract.active_source_path.is_none() {
                self.extract.active_source_path = Some(p);
                self.extract.frame_index = 0;
            }
        }
        if added_count > 0 {
            self.dirty = true;
            self.bump_project_revision();
            self.schedule_session_save();
            self.status_text = format!("Đã thêm {} nguồn media", format_vi_count(added_count));
        }
    }

    fn dispatch_extract_frames(
        &mut self,
        source_paths: Vec<String>,
        output_dir: String,
        options: ExtractionOptions,
    ) {
        self.extract.output_directory = output_dir.clone();
        self.extract.extracting = true;
        self.extract.progress = Some(ExtractionProgress::default());
        self.error_message = None;
        self.status_text = "Đang trích xuất frame".to_owned();
        let job_id = self.backend.run_worker(
            "extract_frames",
            json!({
                "paths": source_paths,
                "output_dir": output_dir,
                "options": options.to_json_value(),
            }),
        );
        self.active_extract_job = Some(job_id);
        self.pending_jobs.insert(job_id, PendingJob::ExtractFrames);
    }

    fn allowed_open_roots(&self) -> Vec<PathBuf> {
        let mut roots = Vec::new();
        if let Some(pp) = self.project_path.as_deref()
            && let Some(parent) = Path::new(pp).parent()
        {
            roots.push(parent.to_path_buf());
        }
        if !self.extract.output_directory.trim().is_empty() {
            roots.push(PathBuf::from(&self.extract.output_directory));
        }
        if let Some(def) = self
            .extract
            .default_output_dir(self.project_path.as_deref())
        {
            roots.push(PathBuf::from(def));
        }
        if !self.dataset.output_directory.trim().is_empty() {
            roots.push(PathBuf::from(&self.dataset.output_directory));
        }
        if let Some(exp) = self.dataset.exported.as_ref() {
            roots.push(PathBuf::from(&exp.path));
        }
        roots
    }

    fn handle_dataset_commands(&mut self, commands: Vec<DatasetCommand>) {
        for cmd in commands {
            match cmd {
                DatasetCommand::Validate { config_key, args } => {
                    let id = self.backend.run_short("validate_dataset", args);
                    self.pending_jobs
                        .insert(id, PendingJob::ValidateDataset { config_key });
                }
                DatasetCommand::PickOutputDir => {
                    if let Some(dir) = rfd::FileDialog::new()
                        .set_title("Chọn thư mục lưu dataset YOLO")
                        .pick_folder()
                    {
                        let s = dir.to_string_lossy().into_owned();
                        self.dataset.output_directory = s.clone();
                        if let Some(pp) = self.project_path.as_deref() {
                            self.prefs
                                .export_dir_by_project
                                .insert(pp.to_lowercase(), s);
                            self.save_prefs();
                        }
                    }
                }
                DatasetCommand::Export {
                    mut args,
                    output_dir,
                } => {
                    let dest = match output_dir {
                        Some(d) => d,
                        None => {
                            let Some(dir) = rfd::FileDialog::new()
                                .set_title("Chọn thư mục lưu dataset YOLO")
                                .pick_folder()
                            else {
                                continue;
                            };
                            let s = dir.to_string_lossy().into_owned();
                            self.dataset.output_directory = s.clone();
                            if let Some(pp) = self.project_path.as_deref() {
                                self.prefs
                                    .export_dir_by_project
                                    .insert(pp.to_lowercase(), s.clone());
                                self.save_prefs();
                            }
                            s
                        }
                    };
                    if let Some(obj) = args.as_object_mut() {
                        obj.insert("output_dir".to_owned(), json!(dest));
                    }
                    self.dataset.exporting = true;
                    self.dataset.exported = None;
                    self.dataset.error = None;
                    self.status_text = "Đang xuất dataset YOLO".to_owned();
                    let id = self.backend.run_short("export_yolo_dataset", args);
                    self.pending_jobs.insert(id, PendingJob::ExportDataset);
                }
                DatasetCommand::OpenExportDir(dir) => {
                    let roots = self.allowed_open_roots();
                    if let Err(err) = open_directory_in_explorer(Path::new(&dir), &roots) {
                        self.dataset.error = Some(err);
                    }
                }
                DatasetCommand::JumpToLabelFilter(filter) => {
                    self.label.image_filter = filter;
                    self.label.search_query.clear();
                    self.active_tab = ActiveTab::Label;
                }
                DatasetCommand::SaveProject => self.request_save_project(None),
                DatasetCommand::ImportImages => self.request_import_images(),
                DatasetCommand::GoExtract => self.active_tab = ActiveTab::Extract,
            }
        }
    }

    fn handle_extract_commands(&mut self, commands: Vec<ExtractCommand>) {
        for cmd in commands {
            match cmd {
                ExtractCommand::AddMediaFiles => {
                    if let Some(files) = rfd::FileDialog::new()
                        .set_title("Thêm video và ảnh")
                        .add_filter(
                            "Video và ảnh",
                            &[
                                "mp4", "mov", "mkv", "avi", "webm", "jpg", "jpeg", "png", "bmp",
                                "tif", "tiff", "webp",
                            ],
                        )
                        .pick_files()
                    {
                        let paths: Vec<String> = files
                            .into_iter()
                            .map(|p| p.to_string_lossy().into_owned())
                            .collect();
                        self.dispatch_inspect_sources(paths);
                    }
                }
                ExtractCommand::AddMediaFolder => {
                    if let Some(folders) = rfd::FileDialog::new()
                        .set_title("Chọn thư mục media")
                        .pick_folders()
                    {
                        let paths: Vec<String> = folders
                            .into_iter()
                            .map(|p| p.to_string_lossy().into_owned())
                            .collect();
                        self.dispatch_inspect_sources(paths);
                    }
                }
                ExtractCommand::RemoveSource(path) => {
                    self.project.sources.retain(|s| s.path != path);
                    self.extract.selected_paths.remove(&path);
                    if self.extract.active_source_path.as_deref() == Some(path.as_str()) {
                        self.extract.active_source_path =
                            self.project.sources.first().map(|s| s.path.clone());
                        self.extract.frame_index = 0;
                        self.extract.playing = false;
                        self.preview_loader.clear();
                    }
                    self.dirty = true;
                    self.bump_project_revision();
                    self.schedule_session_save();
                }
                ExtractCommand::ChooseOutputDir => {
                    if let Some(dir) = rfd::FileDialog::new()
                        .set_title("Chọn thư mục lưu frame")
                        .pick_folder()
                    {
                        self.extract.output_directory = dir.to_string_lossy().into_owned();
                    }
                }
                ExtractCommand::OpenOutputDir(dir) => {
                    let roots = self.allowed_open_roots();
                    if let Err(err) = open_directory_in_explorer(Path::new(&dir), &roots) {
                        self.error_message = Some(err);
                    }
                }
                ExtractCommand::StartExtraction {
                    source_paths,
                    output_dir,
                    options,
                } => {
                    let destination = match output_dir {
                        Some(d) if !d.trim().is_empty() => d,
                        _ => {
                            let Some(picked) = rfd::FileDialog::new()
                                .set_title("Chọn thư mục lưu frame")
                                .pick_folder()
                            else {
                                continue;
                            };
                            picked.to_string_lossy().into_owned()
                        }
                    };
                    if options.existing_file_behavior == "overwrite" {
                        self.active_modal = Some(ActiveModal::ConfirmOverwriteExtract {
                            source_paths,
                            output_dir: destination,
                            options,
                        });
                    } else {
                        self.dispatch_extract_frames(source_paths, destination, options);
                    }
                }
                ExtractCommand::CancelExtraction => {
                    if let Some(job_id) = self.active_extract_job {
                        let _ = self.backend.cancel_worker(job_id);
                        self.status_text = "Đang dừng trích xuất...".to_owned();
                    }
                }
                ExtractCommand::OptionsChanged(opts) => {
                    self.project.settings = opts.to_json_value();
                    self.dirty = true;
                    self.schedule_session_save();
                }
                ExtractCommand::OpenImageInLabel(path) => {
                    self.label.image_filter = crate::ui::label::filters::ImageFilter::All;
                    self.label.search_query.clear();
                    self.label.active_path = path.clone();
                    self.label.selected_annotation_id = None;
                    self.active_tab = ActiveTab::Label;
                    if let Some(pp) = self.project_path.clone() {
                        self.prefs.set_last_image(&pp, &path);
                        self.save_prefs();
                    }
                }
            }
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let hovered = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if hovered {
            let rect = ctx.content_rect();
            egui::Area::new(Id::unique("drop_overlay"))
                .fixed_pos(rect.min)
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    let painter = ui.painter();
                    painter.rect_filled(
                        rect,
                        CornerRadius::ZERO,
                        Color32::from_rgba_unmultiplied(0x10, 0x18, 0x24, 185),
                    );
                    let inset = rect.shrink(28.0);
                    painter.rect(
                        inset,
                        CornerRadius::same(12),
                        Color32::from_rgba_unmultiplied(0x1e, 0x3b, 0x5c, 90),
                        Stroke::new(2.0, BLUE),
                        StrokeKind::Inside,
                    );
                    painter.text(
                        inset.center(),
                        Align2::CENTER_CENTER,
                        "Thả tệp .ffproj để mở hoặc thư mục ảnh để nhập",
                        egui::FontId::new(16.0, theme::font_semibold()),
                        TEXT,
                    );
                });
        }

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        });
        if dropped.is_empty() {
            return;
        }
        if let Some(proj) = dropped.iter().find(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("ffproj"))
        }) {
            self.request_open_project(Some(proj.to_string_lossy().into_owned()));
            return;
        }
        let paths: Vec<String> = dropped
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        if self.active_tab == ActiveTab::Extract {
            self.dispatch_inspect_sources(paths);
        } else {
            self.begin_import_paths(paths);
        }
    }

    fn poll_backend_events(&mut self) {
        for event in self.backend.poll_events() {
            match event {
                BackendEvent::Progress { job_id, payload } => {
                    if self.active_extract_job == Some(job_id) {
                        if let Ok(prog) = serde_json::from_value::<ExtractionProgress>(payload) {
                            self.extract.progress = Some(prog);
                        }
                    } else if self.active_inference_job == Some(job_id) {
                        let stage = payload
                            .get("stage")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let completed = payload
                            .get("completed_images")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        let total = payload
                            .get("total_images")
                            .or_else(|| payload.get("eligible_images"))
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        let saved = payload
                            .get("saved_images")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        self.label.inference_progress = Some(InferenceProgressState {
                            stage,
                            completed_images: completed,
                            total_images: total,
                            saved_images: saved,
                        });
                    }
                }
                BackendEvent::ProjectLoaded { job_id, result } => {
                    if let Some(PendingJob::LoadProject {
                        path,
                        then_import,
                        switch_to_label,
                        preserve_active_image,
                    }) = self.pending_jobs.remove(&job_id)
                    {
                        self.apply_loaded_project(
                            path,
                            then_import,
                            switch_to_label,
                            preserve_active_image,
                            result,
                        );
                    }
                }
                BackendEvent::Finished {
                    job_id,
                    command,
                    result,
                } => {
                    if let Some(pending) = self.pending_jobs.remove(&job_id) {
                        self.handle_pending_job(job_id, pending, result);
                        continue;
                    }

                    match command.as_str() {
                        "health" => match result.and_then(|v| {
                            serde_json::from_value::<HealthResponse>(v).map_err(|e| e.to_string())
                        }) {
                            Ok(info) if info.status == "ok" && info.runtime == "rust" => {
                                self.engine_version = Some(info.engine_version.clone());
                                self.engine_status = EngineStatus::Ready {
                                    version: info.engine_version,
                                    gpu_ready: self.gpu_ready,
                                    gpu_error: self.gpu_error.clone(),
                                };
                                if !self.opening_project && !self.importing {
                                    self.status_text = "Sẵn sàng".to_owned();
                                }
                                if !self.session_loaded && !self.user_interacted_project {
                                    self.session_loaded = true;
                                    let sid = self.backend.run_short("load_session", json!({}));
                                    self.pending_jobs.insert(sid, PendingJob::LoadSession);
                                }
                            }
                            Ok(_) => {
                                self.engine_status =
                                    EngineStatus::Error("Phản hồi health không hợp lệ.".to_owned());
                            }
                            Err(err) => {
                                self.engine_status = EngineStatus::Error(err.clone());
                                self.error_message = Some(err);
                            }
                        },
                        "inference_capabilities" => {
                            if let Ok(val) = result
                                && let Ok(caps) =
                                    serde_json::from_value::<InferenceCapabilities>(val)
                            {
                                self.gpu_ready = caps.available
                                    && caps.preferred_device.as_deref() == Some("directml");
                                self.gpu_error = caps.gpu_error;
                                if let Some(version) = self.engine_version.clone() {
                                    self.engine_status = EngineStatus::Ready {
                                        version,
                                        gpu_ready: self.gpu_ready,
                                        gpu_error: self.gpu_error.clone(),
                                    };
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn apply_loaded_project(
        &mut self,
        path: String,
        then_import: Option<Vec<String>>,
        switch_to_label: bool,
        preserve_active_image: bool,
        result: Result<Box<ProjectState>, String>,
    ) {
        self.opening_project = false;
        let mut loaded = match result {
            Ok(loaded) => *loaded,
            Err(err) => {
                if !Path::new(&path).is_file() {
                    self.prefs.forget_project(&path);
                    self.save_prefs();
                }
                self.error_message = Some(err);
                self.status_text = "Không đọc được dự án".to_owned();
                return;
            }
        };
        let count = loaded.images.len();
        let same_project = self
            .project_path
            .as_deref()
            .is_some_and(|p| p.eq_ignore_ascii_case(&path));
        if same_project {
            self.keep_unsaved_labels(&mut loaded);
        }
        self.project = loaded;
        self.project_path = Some(path.clone());
        self.dirty = false;
        self.bump_project_revision();

        if !preserve_active_image || !same_project {
            self.textures.clear();
            self.preview_loader.clear();
            self.thumbs.clear();
            self.extract.sync_from_project(&self.project);
            self.extract.output_directory.clear();
            self.extract.progress = None;
            let saved_export = self
                .prefs
                .export_dir_by_project
                .get(&path.to_lowercase())
                .map(String::as_str);
            self.dataset.reset_for_project(saved_export);
            let saved_last = self.prefs.last_image(&path).map(str::to_owned);
            self.label
                .reset_for_new_project(saved_last.as_deref(), &self.project);
        }

        if self.bench.is_none() {
            self.prefs.remember_project(&path);
            self.save_prefs();
            self.schedule_session_save();
        }
        if switch_to_label {
            self.active_tab = ActiveTab::Label;
        }
        self.status_text = format!(
            "Đã mở {} · {} ảnh",
            self.project.name,
            format_vi_count(count)
        );
        if let Some(inputs) = then_import {
            self.dispatch_import_dry_run(path, inputs);
        }
    }

    /// A reload must not undo label edits whose save is still queued or failed and can be retried.
    fn keep_unsaved_labels(&self, loaded: &mut ProjectState) {
        let mut unsaved: HashSet<&str> = self
            .pending_jobs
            .values()
            .filter_map(|job| match job {
                PendingJob::SaveAnnotations { image_path, .. } => Some(image_path.as_str()),
                _ => None,
            })
            .collect();
        unsaved.extend(
            self.label
                .save_states
                .iter()
                .filter(|(_, status)| matches!(status, SaveStatus::Error(_)))
                .map(|(path, _)| path.as_str()),
        );
        merge_local_labels(&self.project.images, loaded, &unsaved);
    }

    /// Returns `false` when the reviewed image is not in the open project.
    fn apply_candidate_review(&mut self, data: &Value) -> bool {
        let Some(image) = data
            .get("image_path")
            .and_then(Value::as_str)
            .and_then(|path| self.project.images.iter_mut().find(|i| i.path == path))
        else {
            return false;
        };
        let reviewed: Option<NegativeCandidate> = data
            .get("negative_candidate")
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        if let Some(reviewed) = reviewed
            && let Some(slot) = image
                .negative_candidates
                .iter_mut()
                .find(|c| c.id == reviewed.id)
        {
            *slot = reviewed;
        }
        if image.active_box_count() == 0
            && let Some(status) = data.get("status").and_then(Value::as_str)
        {
            image.status = status.to_owned();
        }
        self.project_revision = self.project_revision.wrapping_add(1);
        true
    }

    fn handle_pending_job(
        &mut self,
        job_id: JobId,
        pending: PendingJob,
        result: Result<Value, String>,
    ) {
        match pending {
            PendingJob::CreateProject { path, then_import } => match result {
                Ok(_) => {
                    self.textures.clear();
                    self.preview_loader.clear();
                    self.thumbs.clear();
                    self.project = ProjectState {
                        name: project_name_from_path(Path::new(&path)),
                        ..Default::default()
                    };
                    self.project_path = Some(path.clone());
                    self.dirty = false;
                    self.bump_project_revision();
                    self.extract.sync_from_project(&self.project);
                    self.extract.output_directory.clear();
                    self.extract.progress = None;
                    self.dataset.reset_for_project(None);
                    self.label.reset_for_new_project(None, &self.project);
                    self.prefs.remember_project(&path);
                    self.save_prefs();
                    self.schedule_session_save();
                    self.status_text = format!("Đã tạo dự án {}", self.project.name);
                    if let Some(inputs) = then_import {
                        self.dispatch_import_dry_run(path, inputs);
                    }
                }
                Err(err) => {
                    self.error_message = Some(err);
                    self.status_text = "Tạo dự án thất bại".to_owned();
                }
            },
            PendingJob::RelocateBeforeOpen { path, then_import } => match result {
                Ok(data) => {
                    let still_missing = data
                        .get("still_missing_count")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    let relocated = data
                        .get("relocated_count")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    if relocated > 0 {
                        self.status_text = format!(
                            "Đã cập nhật đường dẫn cho {} ảnh",
                            format_vi_count(relocated)
                        );
                    }
                    if still_missing > 0 && self.bench.is_none() && self.screenshot_out.is_none() {
                        self.opening_project = false;
                        self.active_modal = Some(ActiveModal::MissingImages {
                            project_path: path,
                            still_missing,
                            then_import,
                        });
                    } else {
                        self.dispatch_load_project(path, then_import, false, false);
                    }
                }
                Err(err) => {
                    self.opening_project = false;
                    if !Path::new(&path).is_file() {
                        self.prefs.forget_project(&path);
                        self.save_prefs();
                    }
                    self.error_message = Some(err);
                    self.status_text = "Không mở được dự án".to_owned();
                }
            },
            // Delivered as `BackendEvent::ProjectLoaded`.
            PendingJob::LoadProject { .. } => {}
            PendingJob::SaveProject { path, then_import } => match result {
                Ok(_) => {
                    self.project_path = Some(path.clone());
                    self.dirty = false;
                    self.saved_notice_until = Some(Instant::now() + Duration::from_millis(2500));
                    self.prefs.remember_project(&path);
                    self.save_prefs();
                    self.schedule_session_save();
                    self.status_text = "Đã lưu".to_owned();
                    if let Some(inputs) = then_import {
                        self.dispatch_import_dry_run(path, inputs);
                    }
                }
                Err(err) => {
                    self.error_message = Some(err);
                    self.status_text = "Lưu dự án thất bại".to_owned();
                }
            },
            PendingJob::ImportDryRun {
                project_path,
                input_paths,
            } => match result
                .and_then(|data| serde_json::from_value(data).map_err(|err| err.to_string()))
            {
                Ok(ImportDryRun {
                    found_images,
                    new_images,
                    json_images,
                }) => {
                    if new_images == 0 {
                        self.importing = false;
                        self.status_text = if found_images == 0 {
                            "Không tìm thấy ảnh hợp lệ trong thư mục đã chọn".to_owned()
                        } else {
                            "Tất cả ảnh trong thư mục đã có trong dự án".to_owned()
                        };
                    } else if json_images > 0 {
                        self.importing = false;
                        self.active_modal = Some(ActiveModal::ImportJsonReview {
                            project_path,
                            input_paths,
                            found_images: new_images,
                            json_images,
                        });
                    } else {
                        self.dispatch_import_commit(project_path, input_paths, false);
                    }
                }
                Err(err) => {
                    self.importing = false;
                    self.error_message = Some(err);
                    self.status_text = "Quét ảnh thất bại".to_owned();
                }
            },
            PendingJob::ImportCommit { project_path } => {
                self.importing = false;
                match result {
                    Ok(data) => {
                        let imported = data
                            .get("imported_images")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        let labeled = data
                            .get("labeled_images")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        self.status_text = format!(
                            "Đã nhập {} ảnh ({} có nhãn)",
                            format_vi_count(imported),
                            format_vi_count(labeled)
                        );
                        self.dispatch_load_project(project_path, None, true, false);
                    }
                    Err(err) => {
                        self.error_message = Some(err);
                        self.status_text = "Nhập ảnh thất bại".to_owned();
                    }
                }
            }
            PendingJob::LoadSession => {
                if self.user_interacted_project {
                    return;
                }
                if let Ok(val) = result
                    && let Ok(snap) = serde_json::from_value::<SessionSnapshot>(val)
                    && snap.available
                {
                    let light = snap
                        .session
                        .as_ref()
                        .and_then(|s| s.get("light"))
                        .and_then(Value::as_bool)
                        == Some(true);
                    let orig_path = snap
                        .session
                        .as_ref()
                        .and_then(|s| s.get("project_path"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);

                    if light
                        && snap.original_project_exists
                        && let Some(pp) = orig_path
                    {
                        self.begin_open_project(pp, None);
                    } else if let Some(proj) = snap.project {
                        self.project = proj;
                        self.bump_project_revision();
                        let saved_last = orig_path
                            .as_deref()
                            .and_then(|p| self.prefs.last_image(p))
                            .map(str::to_owned);
                        self.label
                            .reset_for_new_project(saved_last.as_deref(), &self.project);
                        if snap.original_project_exists
                            && snap.original_project_unchanged
                            && let Some(pp) = orig_path
                        {
                            self.project_path = Some(pp);
                            self.dirty = false;
                        } else {
                            self.project_path = None;
                            self.dirty =
                                !self.project.images.is_empty() || !self.project.sources.is_empty();
                        }
                        self.status_text = format!(
                            "Đã khôi phục phiên · {} ảnh",
                            format_vi_count(self.project.images.len())
                        );
                    }
                }
            }
            PendingJob::SaveSession => {
                let _ = result;
            }
            PendingJob::SaveAnnotations { image_path, status } => {
                // A newer edit of this image is still being saved: this response is older than what
                // the user sees, so applying it would drop the boxes drawn since.
                if self.has_pending_label_save(&image_path) {
                    return;
                }
                match result {
                    Ok(data) => {
                        if let Some(anns_val) = data.get("annotations")
                            && let Ok(anns) =
                                serde_json::from_value::<Vec<Annotation>>(anns_val.clone())
                            && let Some(img) = self.image_mut(&image_path)
                            && (img.annotations != anns || img.status != status)
                        {
                            img.annotations = anns;
                            img.status = status;
                            self.bump_label_revision();
                        }
                        self.label.save_states.insert(image_path, SaveStatus::Saved);
                    }
                    Err(err) => {
                        self.label
                            .save_states
                            .insert(image_path, SaveStatus::Error(err));
                    }
                }
            }
            PendingJob::SetProjectClasses {
                class_names,
                select_model_id,
            } => {
                self.label.applying_classes = false;
                match result {
                    Ok(data) => {
                        self.project.class_names = class_names;
                        self.label.class_draft = None;
                        self.label.class_error = None;
                        if let Some(mid) = select_model_id {
                            self.label.selected_model_id = mid;
                            self.label.inference_message = Some(format!(
                                "Dự án dùng class của model: {}",
                                self.project.class_names.join(", ")
                            ));
                        }
                        if data.get("images").is_some()
                            && let Some(pp) = self.project_path.clone()
                        {
                            self.dispatch_load_project(pp, None, false, true);
                        } else {
                            self.bump_project_revision();
                        }
                    }
                    Err(err) => {
                        self.label.class_error = Some(err.clone());
                        self.label.model_error = Some(err);
                    }
                }
            }
            PendingJob::DeleteClass { project_path } => {
                self.label.applying_classes = false;
                match result {
                    Ok(data) => {
                        let deleted_name = data
                            .get("deleted_class")
                            .and_then(Value::as_str)
                            .unwrap_or("lớp");
                        let deleted_boxes = data
                            .get("deleted_boxes")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        self.label.selected_annotation_id = None;
                        self.label.gesture = None;
                        self.label.tool = crate::ui::label::canvas::Tool::Select;
                        self.label.history.clear_all();
                        self.status_text = if deleted_boxes > 0 {
                            format!(
                                "Đã xóa lớp {deleted_name} ({} box)",
                                format_vi_count(deleted_boxes as usize)
                            )
                        } else {
                            format!("Đã xóa lớp {deleted_name}")
                        };
                        self.dispatch_load_project(project_path, None, false, true);
                    }
                    Err(err) => {
                        self.label.class_error = Some(err.clone());
                        self.error_message = Some(err);
                    }
                }
            }
            PendingJob::DeleteImages {
                deleted_path,
                next_path,
            } => match result {
                Ok(_) => {
                    self.textures.invalidate(&deleted_path);
                    self.label.history.delete_for_path(&deleted_path);
                    self.project.images.retain(|img| img.path != deleted_path);
                    self.bump_project_revision();
                    if let Some(next) = next_path {
                        self.label.active_path = next;
                    }
                    self.label.selected_annotation_id = None;
                    self.status_text = "Đã chuyển ảnh vào Thùng rác".to_owned();
                }
                Err(err) => {
                    self.error_message = Some(err);
                }
            },
            PendingJob::BulkReviewImages => {
                self.label.bulk_reviewing = false;
                match result {
                    Ok(data) => {
                        self.label.bulk_review_message = Some(bulk_review_summary(&data));
                        if let Some(pp) = self.project_path.clone() {
                            self.dispatch_load_project(pp, None, false, true);
                        }
                    }
                    Err(err) => {
                        self.label.bulk_review_message = Some(err);
                    }
                }
            }
            PendingJob::ListModels => {
                self.label.models_loading = false;
                match result {
                    Ok(data) => {
                        if let Some(runs) = data.get("runs")
                            && let Ok(parsed) =
                                serde_json::from_value::<Vec<RegisteredModel>>(runs.clone())
                        {
                            self.label.models = parsed;
                            self.label.sync_selected_model(&self.project.class_names);
                        }
                    }
                    Err(err) => {
                        self.label.model_error = Some(err);
                    }
                }
            }
            PendingJob::ImportModel => {
                self.label.model_import_busy = false;
                match result {
                    Ok(data) => {
                        let run_id = data
                            .get("run_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let model_label = data
                            .get("model")
                            .or_else(|| data.get("architecture"))
                            .and_then(Value::as_str)
                            .unwrap_or("ONNX")
                            .to_owned();
                        let class_names: Vec<String> = data
                            .get("class_names")
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| v.as_str().map(str::to_owned))
                                    .collect()
                            })
                            .unwrap_or_default();
                        self.label.selected_model_id = run_id.clone();
                        self.refresh_models();

                        if class_names == self.project.class_names {
                            self.label.inference_message =
                                Some(format!("Đã nhập {model_label} · sẵn sàng gợi ý box"));
                        } else if !self.project.has_any_labels_or_candidates()
                            && self.project_path.is_some()
                        {
                            self.active_modal = Some(ActiveModal::ConfirmAdoptModelClasses {
                                run_id,
                                model_label,
                                model_classes: class_names,
                                project_classes: self.project.class_names.clone(),
                            });
                        } else {
                            self.label.inference_message =
                                Some(format!("Đã nhập {model_label} · lớp không khớp dự án"));
                        }
                    }
                    Err(err) => {
                        self.label.model_error = Some(err);
                    }
                }
            }
            PendingJob::DeleteModel => match result {
                Ok(_) => {
                    self.label.selected_model_id.clear();
                    self.refresh_models();
                }
                Err(err) => {
                    self.label.model_error = Some(err);
                }
            },
            PendingJob::PredictSingle {
                image_path,
                checkpoint,
                fingerprint,
            } => {
                if self.active_inference_job == Some(job_id) {
                    self.active_inference_job = None;
                }
                match result {
                    Ok(data) => {
                        if data.get("status").and_then(Value::as_str) == Some("cancelled") {
                            self.label.inference_busy = false;
                            self.label.inference_cancelling = false;
                            self.label.inference_message =
                                Some("Đã dừng inference; không lưu gợi ý.".to_owned());
                            return;
                        }
                        let first = data
                            .get("results")
                            .and_then(Value::as_array)
                            .and_then(|a| a.first())
                            .cloned()
                            .unwrap_or_else(|| json!({}));
                        let predictions = first
                            .get("predictions")
                            .cloned()
                            .unwrap_or_else(|| json!([]));
                        let skipped_large = first
                            .get("skipped_large_objects")
                            .and_then(Value::as_i64)
                            .unwrap_or(0);
                        if let Some(proj_path) = self.project_path.clone() {
                            let sid = self.backend.run_write(
                                "save_ai_suggestions",
                                json!({
                                    "path": proj_path,
                                    "image_path": image_path,
                                    "predictions": predictions,
                                    "image_fingerprint": fingerprint,
                                    "checkpoint": checkpoint,
                                    "skipped_large_objects": skipped_large,
                                    // AI suggestions always overwrite every box of the image.
                                    "replace": true,
                                }),
                            );
                            self.pending_jobs.insert(
                                sid,
                                PendingJob::SaveAiSuggestions {
                                    image_path,
                                    skipped_large,
                                },
                            );
                        } else {
                            self.label.inference_busy = false;
                            self.label.inference_cancelling = false;
                        }
                    }
                    Err(err) => {
                        self.label.inference_busy = false;
                        self.label.inference_cancelling = false;
                        self.label.inference_error = Some(err);
                    }
                }
            }
            PendingJob::SaveAiSuggestions {
                image_path,
                skipped_large,
            } => {
                self.label.inference_busy = false;
                self.label.inference_cancelling = false;
                match result {
                    Ok(data) => {
                        self.label.history.delete_for_path(&image_path);
                        // A failed older save must not bring back the boxes just overwritten.
                        self.label.save_states.remove(&image_path);
                        let ann_count = data
                            .get("annotations")
                            .and_then(Value::as_array)
                            .map(Vec::len)
                            .unwrap_or(0);
                        let has_neg = data.get("negative_candidate").is_some_and(|v| !v.is_null());
                        if skipped_large > 0 && ann_count == 0 {
                            self.label.inference_message =
                                Some(format!("Bỏ qua {skipped_large} box chạm biên crop."));
                        } else {
                            let base = if has_neg {
                                "Không phát hiện box.".to_owned()
                            } else {
                                format!("{ann_count} gợi ý.")
                            };
                            self.label.inference_message = Some(if skipped_large > 0 {
                                format!("{base} Bỏ qua {skipped_large} box chạm biên crop.")
                            } else {
                                base
                            });
                        }
                        if let Some(pp) = self.project_path.clone() {
                            self.dispatch_load_project(pp, None, false, true);
                        }
                    }
                    Err(err) => {
                        self.label.inference_error = Some(err);
                    }
                }
            }
            PendingJob::AutoLabelBatch { project_path } => {
                if self.active_inference_job == Some(job_id) {
                    self.active_inference_job = None;
                }
                self.label.inference_busy = false;
                self.label.inference_cancelling = false;
                match result {
                    Ok(data) => {
                        let status = data
                            .get("status")
                            .and_then(Value::as_str)
                            .unwrap_or("completed");
                        let processed = data
                            .get("processed_images")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let with_det = data
                            .get("images_with_detections")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let neg = data
                            .get("candidate_negative_count")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let prefix = if status == "cancelled" {
                            "Đã dừng"
                        } else {
                            "Xong"
                        };
                        self.label.inference_message = Some(format!(
                            "{prefix}: {processed} ảnh · {with_det} có box · {neg} không phát hiện"
                        ));
                        self.dispatch_load_project(project_path, None, false, true);
                    }
                    Err(err) => {
                        self.label.inference_error = Some(err);
                    }
                }
            }
            PendingJob::ReviewNegativeCandidate {
                project_path,
                action,
            } => {
                self.label.reviewing_candidate_id = None;
                match result {
                    Ok(data) => {
                        self.label.inference_message = Some(if action == "confirmed_negative" {
                            "Đã xác nhận ảnh trống.".to_owned()
                        } else {
                            "Đã loại candidate âm tính.".to_owned()
                        });
                        if self.project_path.as_deref() == Some(project_path.as_str())
                            && !self.apply_candidate_review(&data)
                        {
                            self.dispatch_load_project(project_path, None, false, true);
                        }
                    }
                    Err(err) => {
                        self.label.inference_error = Some(err);
                    }
                }
            }
            PendingJob::InspectSources { input_paths } => match result {
                Ok(data) => {
                    let sources: Vec<MediaSource> = data
                        .get("sources")
                        .and_then(|v| serde_json::from_value(v.clone()).ok())
                        .unwrap_or_default();
                    let unsupported = data
                        .get("unsupported_count")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let first_err = data
                        .get("errors")
                        .and_then(Value::as_array)
                        .and_then(|a| a.first())
                        .and_then(|e| e.get("message"))
                        .and_then(Value::as_str)
                        .map(str::to_owned);

                    if sources.is_empty() {
                        self.error_message =
                            Some(first_err.unwrap_or_else(|| {
                                "Không tìm thấy video hoặc ảnh hợp lệ.".to_owned()
                            }));
                        self.status_text = "Không có nguồn hợp lệ".to_owned();
                    } else if sources.iter().all(|s| s.kind == "image") {
                        self.active_modal = Some(ActiveModal::ConfirmImportImagesOrSources {
                            input_paths,
                            sources,
                        });
                    } else {
                        self.add_media_sources(sources);
                        if unsupported > 0 || first_err.is_some() {
                            let mut parts = Vec::new();
                            if unsupported > 0 {
                                parts.push(format!("{unsupported} tệp không hỗ trợ đã bỏ qua."));
                            }
                            if let Some(msg) = first_err {
                                parts.push(msg);
                            }
                            self.error_message = Some(parts.join(" "));
                        }
                    }
                }
                Err(err) => {
                    self.error_message = Some(err);
                    self.status_text = "Kiểm tra nguồn thất bại".to_owned();
                }
            },
            PendingJob::ExtractFrames => {
                if self.active_extract_job == Some(job_id) {
                    self.active_extract_job = None;
                }
                self.extract.extracting = false;
                match result {
                    Ok(data) => {
                        if let Ok(prog) = serde_json::from_value::<ExtractionProgress>(data.clone())
                        {
                            self.extract.progress = Some(prog);
                        }
                        let ext_settings = data.get("extraction_settings").cloned();
                        let written_arr = data
                            .get("images")
                            .and_then(Value::as_array)
                            .cloned()
                            .unwrap_or_default();
                        let mut existing_by_path: HashMap<String, usize> = self
                            .project
                            .images
                            .iter()
                            .enumerate()
                            .map(|(i, img)| (img.path.clone(), i))
                            .collect();
                        let mut overwritten_labeled = 0usize;

                        for item in written_arr {
                            let overwritten = item
                                .get("overwritten")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let Ok(mut parsed) = serde_json::from_value::<ProjectImage>(item)
                            else {
                                continue;
                            };
                            parsed.extraction_settings = ext_settings.clone();
                            let img_path = parsed.path.clone();
                            if overwritten {
                                self.textures.invalidate(&img_path);
                                self.thumbs.invalidate(&img_path);
                                self.label.history.delete_for_path(&img_path);
                            }
                            if let Some(&idx) = existing_by_path.get(&img_path) {
                                if overwritten {
                                    let prev = &self.project.images[idx];
                                    if !prev.annotations.is_empty()
                                        || !prev.negative_candidates.is_empty()
                                        || prev.status == "reviewed"
                                    {
                                        overwritten_labeled += 1;
                                    }
                                    parsed.status = "ready".to_owned();
                                    parsed.annotations.clear();
                                    parsed.negative_candidates.clear();
                                    parsed.inference_attempts.clear();
                                    self.project.images[idx] = parsed;
                                } else {
                                    let prev = &self.project.images[idx];
                                    parsed.status = prev.status.clone();
                                    parsed.annotations = prev.annotations.clone();
                                    parsed.negative_candidates = prev.negative_candidates.clone();
                                    parsed.inference_attempts = prev.inference_attempts.clone();
                                    self.project.images[idx] = parsed;
                                }
                            } else {
                                existing_by_path.insert(img_path, self.project.images.len());
                                self.project.images.push(parsed);
                            }
                        }

                        self.dirty = true;
                        self.bump_project_revision();
                        self.schedule_session_save();

                        let exported = data
                            .get("exported_images")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        self.status_text =
                            format!("Đã trích xuất {} ảnh", format_vi_count(exported));
                        if overwritten_labeled > 0 {
                            self.error_message = Some(format!(
                                "{overwritten_labeled} ảnh bị ghi đè đã được xóa nhãn và gợi ý AI cũ."
                            ));
                        } else if let Some(first_err) = data
                            .get("errors")
                            .and_then(Value::as_array)
                            .and_then(|a| a.first())
                            .and_then(|e| e.get("message"))
                            .and_then(Value::as_str)
                        {
                            self.error_message = Some(first_err.to_owned());
                        }
                    }
                    Err(err) => {
                        if err == WORKER_CANCELLED {
                            self.status_text = "Đã dừng trích xuất".to_owned();
                        } else {
                            self.error_message = Some(err);
                            self.status_text = "Trích xuất thất bại".to_owned();
                        }
                    }
                }
            }
            PendingJob::ValidateDataset { config_key } => {
                if self.dataset.pending_validate_key == config_key {
                    self.dataset.validating = false;
                    match result.and_then(|v| {
                        serde_json::from_value::<DatasetReport>(v).map_err(|e| e.to_string())
                    }) {
                        Ok(report) => {
                            self.dataset.validated_key = config_key;
                            self.dataset.report = Some(report);
                            self.dataset.error = None;
                        }
                        Err(err) => {
                            self.dataset.report = None;
                            self.dataset.error = Some(err);
                        }
                    }
                }
            }
            PendingJob::ExportDataset => {
                self.dataset.exporting = false;
                match result.and_then(|v| {
                    serde_json::from_value::<DatasetExportResult>(v).map_err(|e| e.to_string())
                }) {
                    Ok(exp) => {
                        self.status_text = format!(
                            "Đã xuất dataset YOLO · {} ảnh",
                            format_vi_count(exp.image_count)
                        );
                        self.dataset.exported = Some(exp);
                        self.dataset.error = None;
                    }
                    Err(err) => {
                        self.dataset.error = Some(err);
                        self.status_text = "Xuất dataset thất bại".to_owned();
                    }
                }
            }
        }
    }

    fn show_active_modal(&mut self, ctx: &egui::Context) {
        let Some(modal) = self.active_modal.take() else {
            return;
        };
        let mut open = true;
        match modal {
            ActiveModal::ConfirmNew => {
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Tạo dự án mới",
                    "Thay đổi chưa lưu hoặc tác vụ đang chạy sẽ bị hủy.",
                    "Tạo mới",
                    "Hủy",
                    true,
                ) {
                    Some(true) => {
                        self.backend.cancel_all_workers();
                        self.pick_and_create_project(None);
                    }
                    Some(false) => {}
                    None => self.active_modal = Some(ActiveModal::ConfirmNew),
                }
            }
            ActiveModal::ConfirmOpen(target) => {
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Mở dự án khác",
                    "Thay đổi chưa lưu hoặc tác vụ đang chạy sẽ bị hủy.",
                    "Mở dự án",
                    "Hủy",
                    true,
                ) {
                    Some(true) => {
                        self.backend.cancel_all_workers();
                        self.open_project_or_dialog(target);
                    }
                    Some(false) => {}
                    None => self.active_modal = Some(ActiveModal::ConfirmOpen(target)),
                }
            }
            ActiveModal::ConfirmClose => {
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Thoát FrameForge",
                    "Dự án còn thay đổi chưa lưu hoặc tác vụ đang chạy.",
                    "Thoát",
                    "Ở lại",
                    true,
                ) {
                    Some(true) => {
                        self.backend.cancel_all_workers();
                        self.save_prefs();
                        self.allow_close = true;
                        ctx.send_viewport_cmd(ViewportCommand::Close);
                    }
                    Some(false) => {}
                    None => self.active_modal = Some(ActiveModal::ConfirmClose),
                }
            }
            ActiveModal::MissingImages {
                project_path,
                still_missing,
                then_import,
            } => {
                let body = format!(
                    "Còn {} ảnh chưa tìm thấy ở vị trí cũ. Chọn thư mục mới để tự cập nhật đường dẫn?",
                    format_vi_count(still_missing)
                );
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Ảnh bị di chuyển",
                    &body,
                    "Chọn thư mục",
                    "Mở luôn",
                    false,
                ) {
                    Some(true) => {
                        if let Some(folder) = rfd::FileDialog::new()
                            .set_title("Chọn thư mục chứa ảnh đã di chuyển")
                            .pick_folder()
                        {
                            self.opening_project = true;
                            let job_id = self.backend.run_write(
                                "relocate_images",
                                json!({
                                    "path": project_path,
                                    "root": folder.to_string_lossy(),
                                }),
                            );
                            self.pending_jobs.insert(
                                job_id,
                                PendingJob::RelocateBeforeOpen {
                                    path: project_path,
                                    then_import,
                                },
                            );
                        } else {
                            self.dispatch_load_project(project_path, then_import, false, false);
                        }
                    }
                    Some(false) => {
                        self.dispatch_load_project(project_path, then_import, false, false);
                    }
                    None => {
                        self.active_modal = Some(ActiveModal::MissingImages {
                            project_path,
                            still_missing,
                            then_import,
                        });
                    }
                }
            }
            ActiveModal::ImportJsonReview {
                project_path,
                input_paths,
                found_images,
                json_images,
            } => {
                let body = format!(
                    "Tìm thấy {} ảnh mới, trong đó {} ảnh có nhãn JSON cạnh tệp. Đánh dấu các ảnh có JSON là Đã review?",
                    format_vi_count(found_images),
                    format_vi_count(json_images)
                );
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Nhập ảnh có nhãn JSON",
                    &body,
                    "Đã review",
                    "Chưa review",
                    false,
                ) {
                    Some(mark_reviewed) => {
                        self.dispatch_import_commit(project_path, input_paths, mark_reviewed);
                    }
                    None => {
                        self.active_modal = Some(ActiveModal::ImportJsonReview {
                            project_path,
                            input_paths,
                            found_images,
                            json_images,
                        });
                    }
                }
            }
            ActiveModal::ConfirmDeleteImage {
                image_path,
                box_count,
                next_path,
            } => {
                let name = Path::new(&image_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&image_path);
                let body = format!(
                    "Chuyển \"{name}\" ({box_count} box) và tệp JSON cạnh nó vào Thùng rác hệ thống?"
                );
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Xóa ảnh vào Thùng rác",
                    &body,
                    "Chuyển vào Thùng rác",
                    "Hủy",
                    true,
                ) {
                    Some(true) => {
                        if let Some(proj_path) = self.project_path.clone() {
                            let id = self.backend.run_write(
                                "delete_images",
                                json!({
                                    "path": proj_path,
                                    "image_paths": [image_path],
                                }),
                            );
                            self.pending_jobs.insert(
                                id,
                                PendingJob::DeleteImages {
                                    deleted_path: image_path,
                                    next_path,
                                },
                            );
                        }
                    }
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::ConfirmDeleteImage {
                            image_path,
                            box_count,
                            next_path,
                        });
                    }
                }
            }
            ActiveModal::ConfirmBulkReview {
                image_paths,
                empty_count,
            } => {
                let mut body = format!(
                    "Đánh dấu Đã review cho {} ảnh trong danh sách đang lọc?",
                    format_vi_count(image_paths.len())
                );
                if empty_count > 0 {
                    body.push_str(&format!(
                        "\n{} ảnh không có nhãn sẽ thành ảnh trống.",
                        format_vi_count(empty_count)
                    ));
                }
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Duyệt hàng loạt",
                    &body,
                    "Duyệt tất cả",
                    "Hủy",
                    false,
                ) {
                    Some(true) => {
                        if let Some(proj_path) = self.project_path.clone() {
                            self.label.bulk_reviewing = true;
                            self.label.bulk_review_message = None;
                            let id = self.backend.run_write(
                                "review_images",
                                json!({
                                    "path": proj_path,
                                    "image_paths": image_paths,
                                }),
                            );
                            self.pending_jobs.insert(id, PendingJob::BulkReviewImages);
                        }
                    }
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::ConfirmBulkReview {
                            image_paths,
                            empty_count,
                        });
                    }
                }
            }
            ActiveModal::ConfirmDeleteModel { run_id, label } => {
                let body = format!(
                    "Xóa model \"{label}\" khỏi FrameForge? Tệp .onnx gốc và các box đã gán vẫn được giữ nguyên."
                );
                match confirm_modal(ctx, &mut open, "Xóa model", &body, "Xóa model", "Hủy", true)
                {
                    Some(true) => {
                        let id = self
                            .backend
                            .run_write("delete_model", json!({ "run_id": run_id }));
                        self.pending_jobs.insert(id, PendingJob::DeleteModel);
                    }
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::ConfirmDeleteModel { run_id, label });
                    }
                }
            }
            ActiveModal::ConfirmAdoptModelClasses {
                run_id,
                model_label,
                model_classes,
                project_classes,
            } => {
                let proj_str = if project_classes.is_empty() {
                    "Chưa khai báo lớp".to_owned()
                } else {
                    project_classes.join(", ")
                };
                let body = format!(
                    "Model {model_label} dùng lớp: {}.\nDự án đang dùng: {proj_str}.\n\nĐổi lớp dự án theo model?",
                    model_classes.join(", ")
                );
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Dùng lớp của model",
                    &body,
                    "Dùng lớp của model",
                    "Giữ nguyên",
                    false,
                ) {
                    Some(true) => {
                        if let Some(proj_path) = self.project_path.clone() {
                            self.label.applying_classes = true;
                            let id = self.backend.run_write(
                                "set_project_classes",
                                json!({
                                    "path": proj_path,
                                    "class_names": model_classes,
                                }),
                            );
                            self.pending_jobs.insert(
                                id,
                                PendingJob::SetProjectClasses {
                                    class_names: model_classes,
                                    select_model_id: Some(run_id),
                                },
                            );
                        }
                    }
                    Some(false) => {
                        self.label.inference_message =
                            Some(format!("Đã nhập {model_label} · lớp không khớp dự án"));
                    }
                    None => {
                        self.active_modal = Some(ActiveModal::ConfirmAdoptModelClasses {
                            run_id,
                            model_label,
                            model_classes,
                            project_classes,
                        });
                    }
                }
            }
            ActiveModal::ConfirmResuggestImage {
                checkpoint,
                image_path,
                fingerprint,
                confidence,
                human_boxes,
            } => {
                let body = format!(
                    "Gợi ý AI sẽ ghi đè {human_boxes} box bạn đã vẽ hoặc duyệt trên ảnh này."
                );
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Ghi đè box của ảnh",
                    &body,
                    "Ghi đè",
                    "Hủy",
                    true,
                ) {
                    Some(true) => {
                        self.dispatch_predict_single(
                            checkpoint,
                            image_path,
                            fingerprint,
                            confidence,
                        );
                    }
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::ConfirmResuggestImage {
                            checkpoint,
                            image_path,
                            fingerprint,
                            confidence,
                            human_boxes,
                        });
                    }
                }
            }
            ActiveModal::ConfirmResuggestBatch {
                checkpoint,
                confidence,
                count,
            } => {
                let body = format!(
                    "Gợi ý lại {} ảnh sẽ xóa mọi box hiện có của các ảnh đó.",
                    format_vi_count(count)
                );
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Gợi ý lại tất cả",
                    &body,
                    "Gợi ý lại",
                    "Hủy",
                    true,
                ) {
                    Some(true) => {
                        self.dispatch_batch_inference(checkpoint, confidence, true);
                    }
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::ConfirmResuggestBatch {
                            checkpoint,
                            confidence,
                            count,
                        });
                    }
                }
            }
            ActiveModal::ConfirmDeleteClass {
                class_id,
                class_name,
                box_count,
            } => {
                let body = if box_count > 0 {
                    format!(
                        "Xóa lớp \"{class_name}\" khỏi dự án? Toàn bộ {} box thuộc lớp này sẽ bị xóa và mã lớp phía sau sẽ tự dồn lại.",
                        format_vi_count(box_count)
                    )
                } else {
                    format!("Xóa lớp \"{class_name}\" khỏi dự án?")
                };
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Xóa lớp của dự án",
                    &body,
                    "Xóa lớp",
                    "Hủy",
                    true,
                ) {
                    Some(true) => {
                        if let Some(proj_path) = self.project_path.clone() {
                            self.label.applying_classes = true;
                            let id = self.backend.run_write(
                                "delete_project_class",
                                json!({
                                    "path": proj_path,
                                    "class_id": class_id,
                                }),
                            );
                            self.pending_jobs.insert(
                                id,
                                PendingJob::DeleteClass {
                                    project_path: proj_path,
                                },
                            );
                        }
                    }
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::ConfirmDeleteClass {
                            class_id,
                            class_name,
                            box_count,
                        });
                    }
                }
            }
            ActiveModal::ConfirmImportImagesOrSources {
                input_paths,
                sources,
            } => {
                let body = format!(
                    "Đã chọn {} ảnh. Thêm thẳng vào dự án để gán nhãn tại chỗ hay đưa vào danh sách nguồn để cắt crop?",
                    format_vi_count(sources.len())
                );
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Thêm ảnh",
                    &body,
                    "Thêm để gán nhãn",
                    "Nguồn cắt frame",
                    false,
                ) {
                    Some(true) => {
                        self.begin_import_paths(input_paths);
                    }
                    Some(false) => {
                        self.add_media_sources(sources);
                    }
                    None => {
                        self.active_modal = Some(ActiveModal::ConfirmImportImagesOrSources {
                            input_paths,
                            sources,
                        });
                    }
                }
            }
            ActiveModal::ConfirmOverwriteExtract {
                source_paths,
                output_dir,
                options,
            } => {
                let body =
                    format!("Các tệp ảnh trùng tên trong thư mục sau sẽ bị ghi đè:\n{output_dir}");
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Xác nhận ghi đè",
                    &body,
                    "Ghi đè tệp trùng",
                    "Hủy",
                    true,
                ) {
                    Some(true) => {
                        self.dispatch_extract_frames(source_paths, output_dir, options);
                    }
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::ConfirmOverwriteExtract {
                            source_paths,
                            output_dir,
                            options,
                        });
                    }
                }
            }
        }
    }

    fn handle_close_guard(&mut self, ctx: &egui::Context) {
        if !ctx.input(|i| i.viewport().close_requested()) {
            return;
        }
        if !self.allow_close && self.bench.is_none() && self.has_unsaved_or_active_work() {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.active_modal = Some(ActiveModal::ConfirmClose);
        } else if self.bench.is_none() {
            self.save_prefs();
        }
    }

    fn handle_screenshot(&mut self, ctx: &egui::Context) {
        if self.screenshot_out.is_none() {
            return;
        }
        if self.opening_project || self.importing {
            ctx.request_repaint();
            return;
        }
        if self.active_tab == ActiveTab::Label
            && !self.label.active_path.is_empty()
            && self
                .textures
                .cached_fingerprint(&self.label.active_path)
                .is_none()
        {
            ctx.request_repaint();
            return;
        }
        if self.active_tab == ActiveTab::Dataset
            && self.project_path.is_some()
            && !self.project.images.is_empty()
            && self.dataset.error.is_none()
            && (self.dataset.report.is_none() || self.dataset.validating)
        {
            ctx.request_repaint();
            return;
        }
        self.frame_counter = self.frame_counter.saturating_add(1);
        if self.frame_counter < 5 {
            ctx.request_repaint();
            return;
        }
        if let Some(target) = self.screenshot_out.take() {
            let ctx_close = ctx.clone();
            ctx.request_screenshot(move |img| {
                if let Some(parent) = target.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let [w, h] = img.size;
                let raw: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                let _ =
                    image::save_buffer(&target, &raw, w as u32, h as u32, image::ColorType::Rgba8);
                ctx_close.send_viewport_cmd(ViewportCommand::Close);
            });
        }
    }

    fn tick_bench_before_ui(&mut self, ctx: &egui::Context) {
        let Some(bench) = self.bench.as_mut() else {
            return;
        };
        if self.opening_project || self.project.images.is_empty() {
            ctx.request_repaint();
            return;
        }
        if !bench.started {
            if self
                .textures
                .cached_fingerprint(&self.label.active_path)
                .is_none()
            {
                ctx.request_repaint();
                return;
            }
            bench.started = true;
            bench.step = 0;
            bench.last_frame_end = Some(Instant::now());
        }

        match bench.mode {
            BenchMode::Switch => {
                if let Some(start) = bench.switch_started_at
                    && self
                        .textures
                        .cached_fingerprint(&self.label.active_path)
                        .is_some()
                {
                    bench
                        .switch_latencies_ms
                        .push(start.elapsed().as_secs_f64() * 1000.0);
                    bench.switch_started_at = None;
                    bench.step += 1;
                }
                if bench.switch_started_at.is_none() {
                    let max_steps = 20.min(self.project.images.len().saturating_sub(1));
                    if bench.step >= max_steps {
                        let report = json!({
                            "mode": "switch",
                            "image_count": self.project.images.len(),
                            "samples": bench.switch_latencies_ms.len(),
                            "p50_ms": percentile_ms(&bench.switch_latencies_ms, 0.50),
                            "p95_ms": percentile_ms(&bench.switch_latencies_ms, 0.95),
                            "max_ms": percentile_ms(&bench.switch_latencies_ms, 1.0),
                            "first_ms": bench.switch_latencies_ms.first().copied().unwrap_or(0.0),
                        });
                        bench.write_report_and_close(ctx, &report);
                        return;
                    }
                    // Step to next image; wait 2 frames between steps so prefetch can warm neighbors naturally
                    let mut cmds = Vec::new();
                    self.label.step_image(&self.project, 1, false, &mut cmds);
                    bench.switch_started_at = Some(Instant::now());
                }
                ctx.request_repaint();
            }
            BenchMode::Zoom4k => {
                if bench.step >= 60 {
                    let report = json!({
                        "mode": "zoom4k",
                        "boxes": self.project.images.first().map(|i| i.annotations.len()).unwrap_or(0),
                        "frames": bench.ui_frame_times_ms.len(),
                        "ui_p50_ms": percentile_ms(&bench.ui_frame_times_ms, 0.50),
                        "ui_p95_ms": percentile_ms(&bench.ui_frame_times_ms, 0.95),
                        "ui_max_ms": percentile_ms(&bench.ui_frame_times_ms, 1.0),
                        "interval_p50_ms": percentile_ms(&bench.frame_intervals_ms, 0.50),
                        "interval_p95_ms": percentile_ms(&bench.frame_intervals_ms, 0.95),
                    });
                    bench.write_report_and_close(ctx, &report);
                    return;
                }
                let t = bench.step as f32 / 60.0;
                self.label.zoom = 1.0 + t * 3.0;
                self.label.pan = Vec2::new(
                    (t * std::f32::consts::TAU).sin() * 180.0,
                    (t * std::f32::consts::TAU).cos() * 120.0,
                );
                bench.step += 1;
                ctx.request_repaint();
            }
            BenchMode::Scroll100k => {
                if bench.step >= 60 {
                    let report = json!({
                        "mode": "scroll100k",
                        "rows": self.label.visible_count(),
                        "frames": bench.ui_frame_times_ms.len(),
                        "ui_p50_ms": percentile_ms(&bench.ui_frame_times_ms, 0.50),
                        "ui_p95_ms": percentile_ms(&bench.ui_frame_times_ms, 0.95),
                        "ui_max_ms": percentile_ms(&bench.ui_frame_times_ms, 1.0),
                        "interval_p50_ms": percentile_ms(&bench.frame_intervals_ms, 0.50),
                        "interval_p95_ms": percentile_ms(&bench.frame_intervals_ms, 0.95),
                    });
                    bench.write_report_and_close(ctx, &report);
                    return;
                }
                let total = self.label.visible_count().max(1);
                let target_row = (bench.step * (total / 60).max(1)).min(total - 1);
                self.label.scroll_to_row = Some(target_row);
                bench.step += 1;
                ctx.request_repaint();
            }
        }
    }

    fn tick_bench_after_ui(&mut self, ui_start: Instant) {
        let Some(bench) = self.bench.as_mut() else {
            return;
        };
        if !bench.started {
            return;
        }
        let now = Instant::now();
        if matches!(bench.mode, BenchMode::Zoom4k | BenchMode::Scroll100k) {
            bench
                .ui_frame_times_ms
                .push(now.duration_since(ui_start).as_secs_f64() * 1000.0);
            if let Some(prev) = bench.last_frame_end {
                bench
                    .frame_intervals_ms
                    .push(now.duration_since(prev).as_secs_f64() * 1000.0);
            }
            bench.last_frame_end = Some(now);
        }
    }

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context) {
        if self.active_modal.is_some() {
            return;
        }
        let mut scale_delta = 0.0_f32;
        let mut reset_scale = false;
        let mut cmd_new = false;
        let mut cmd_open = false;
        let mut cmd_save = false;

        ctx.input(|i| {
            if i.modifiers.command {
                if i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals) {
                    scale_delta += 0.06;
                }
                if i.key_pressed(Key::Minus) {
                    scale_delta -= 0.06;
                }
                if i.key_pressed(Key::Num0) {
                    reset_scale = true;
                }
                if i.key_pressed(Key::N) {
                    cmd_new = true;
                }
                if i.key_pressed(Key::O) {
                    cmd_open = true;
                }
                if i.key_pressed(Key::S) {
                    cmd_save = true;
                }
            }
        });

        if reset_scale {
            self.ui_scale = DEFAULT_UI_SCALE;
            ctx.set_zoom_factor(self.ui_scale);
            self.save_prefs();
        } else if scale_delta.abs() > f32::EPSILON {
            self.ui_scale = (self.ui_scale + scale_delta).clamp(MIN_UI_SCALE, MAX_UI_SCALE);
            ctx.set_zoom_factor(self.ui_scale);
            self.save_prefs();
        }

        if cmd_new {
            self.request_new_project();
        } else if cmd_open {
            self.request_open_project(None);
        } else if cmd_save {
            self.request_save_project(None);
        }
    }
}

impl eframe::App for FrameForgeApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ui_start = Instant::now();
        let ctx = ui.ctx().clone();
        self.poll_backend_events();
        let keep_path = if self.label.active_path.is_empty() {
            None
        } else {
            Some(self.label.active_path.as_str())
        };
        self.textures.poll(&ctx, keep_path);
        self.preview_loader.poll(&ctx);
        self.thumbs.poll(&ctx);
        self.handle_close_guard(&ctx);
        self.handle_global_shortcuts(&ctx);
        self.tick_session_autosave(&ctx);
        self.tick_prefs_save(&ctx);
        self.tick_bench_before_ui(&ctx);
        self.handle_screenshot(&ctx);

        let total_images = self.project.images.len();
        let (todo_images, reviewed_images) = self.todo_and_reviewed_counts();
        let prev_tab = self.active_tab;

        egui::Panel::top("topbar_and_steps")
            .frame(Frame::new().fill(TOPBAR_BG))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                if let Some(action) = show_toolbar(
                    ui,
                    &self.project.name,
                    self.project_path.as_deref(),
                    self.dirty,
                    &self.prefs.recent_projects,
                    &self.engine_status,
                    self.importing,
                ) {
                    match action {
                        ToolbarAction::NewProject => self.request_new_project(),
                        ToolbarAction::OpenProject => self.request_open_project(None),
                        ToolbarAction::OpenRecent(p) => self.request_open_project(Some(p)),
                        ToolbarAction::SaveProject => self.request_save_project(None),
                        ToolbarAction::ImportImages => self.request_import_images(),
                        ToolbarAction::OpenAutoLabel => {
                            self.active_tab = ActiveTab::Label;
                        }
                        ToolbarAction::OpenDataset => {
                            self.active_tab = ActiveTab::Dataset;
                        }
                    }
                }
                show_step_bar(
                    ui,
                    &mut self.active_tab,
                    total_images,
                    todo_images,
                    reviewed_images,
                );
                if let Some(err) = self.error_message.clone()
                    && error_banner(ui, &err)
                {
                    self.error_message = None;
                }
            });

        if self.active_tab != prev_tab && self.project_path.is_some() {
            self.schedule_session_save();
        }

        let show_saved_badge = self
            .saved_notice_until
            .is_some_and(|until| Instant::now() < until);
        if let Some(until) = self.saved_notice_until {
            let now = Instant::now();
            if now < until {
                ctx.request_repaint_after(until.saturating_duration_since(now));
            } else {
                self.saved_notice_until = None;
            }
        }

        egui::Panel::bottom("statusbar")
            .exact_size(STATUSBAR_HEIGHT)
            .frame(
                Frame::new()
                    .fill(TOPBAR_BG)
                    .inner_margin(Margin::symmetric(13, 0)),
            )
            .show(ui, |ui| {
                let rect = ui.max_rect();
                ui.painter().line_segment(
                    [rect.left_top(), rect.right_top()],
                    Stroke::new(1.0, LINE_SOFT),
                );
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let status_color = if show_saved_badge { OK } else { TEXT_MUTED };
                    ui.label(
                        egui::RichText::new(&self.status_text)
                            .size(11.0)
                            .color(status_color),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            egui::RichText::new(format!(
                                "{}%",
                                (self.ui_scale * 100.0).round() as u32
                            ))
                            .size(11.0)
                            .color(TEXT_MUTED),
                        );
                        ui.label(egui::RichText::new("·").size(11.0).color(TEXT_MUTED));
                        ui.label(
                            egui::RichText::new(&self.gpu_label)
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                    });
                });
            });

        let mut extract_commands = Vec::new();
        let mut label_commands = Vec::new();
        let mut dataset_commands = Vec::new();
        let has_saved_project = self.project_path.is_some();
        let engine_ready = matches!(self.engine_status, EngineStatus::Ready { .. });
        let modal_open = self.active_modal.is_some();
        egui::CentralPanel::default()
            .frame(Frame::new().fill(APP_BG))
            .show(ui, |ui| match self.active_tab {
                ActiveTab::Extract => {
                    extract_commands = show_extract_tab(
                        ui,
                        &mut self.extract,
                        &self.project,
                        self.project_path.as_deref(),
                        engine_ready,
                        &mut self.preview_loader,
                        &mut self.thumbs,
                        modal_open,
                    );
                }
                ActiveTab::Label => {
                    label_commands = show_label_tab(
                        ui,
                        &mut self.label,
                        &self.project,
                        self.project_revision,
                        self.image_set_revision,
                        has_saved_project,
                        &mut self.textures,
                        modal_open,
                    );
                }
                ActiveTab::Dataset => {
                    dataset_commands = show_dataset_tab(
                        ui,
                        &mut self.dataset,
                        &self.project,
                        self.project_path.as_deref(),
                        self.project_revision,
                        engine_ready,
                    );
                }
            });

        if !extract_commands.is_empty() {
            self.handle_extract_commands(extract_commands);
        }
        if !label_commands.is_empty() {
            self.handle_label_commands(label_commands);
        }
        if !dataset_commands.is_empty() {
            self.handle_dataset_commands(dataset_commands);
        }

        self.handle_dropped_files(&ctx);
        self.show_active_modal(&ctx);
        self.tick_bench_after_ui(ui_start);
    }
}

fn bulk_review_summary(data: &Value) -> String {
    let count = |key: &str| data.get(key).and_then(Value::as_u64).unwrap_or(0) as usize;
    let mut parts = vec![format!(
        "Đã duyệt {} ảnh",
        format_vi_count(count("reviewed_image_count"))
    )];
    for (key, label) in [
        ("reviewed_empty_count", "ảnh trống"),
        ("skipped_not_empty_count", "ảnh giữ lại vì có thể còn vật"),
        ("skipped_changed_count", "ảnh đã đổi hoặc mất"),
    ] {
        let n = count(key);
        if n > 0 {
            parts.push(format!("{} {label}", format_vi_count(n)));
        }
    }
    parts.join(" · ")
}

fn merge_local_labels(local: &[ProjectImage], loaded: &mut ProjectState, unsaved: &HashSet<&str>) {
    if unsaved.is_empty() {
        return;
    }
    let mut local: HashMap<&str, &ProjectImage> = local
        .iter()
        .filter(|img| unsaved.contains(img.path.as_str()))
        .map(|img| (img.path.as_str(), img))
        .collect();
    for img in &mut loaded.images {
        if let Some(mine) = local.remove(img.path.as_str()) {
            img.annotations = mine.annotations.clone();
            img.status = mine.status.clone();
        }
    }
}

fn build_wgpu_config() -> WgpuConfiguration {
    let mut cfg = WgpuConfiguration {
        surface: SurfaceConfig::LOW_LATENCY,
        ..Default::default()
    };
    if let WgpuSetup::CreateNew(ref mut create_new) = cfg.wgpu_setup {
        create_new.instance_descriptor.backends = wgpu::Backends::DX12 | wgpu::Backends::VULKAN;
        // Prefer DirectX 12 on Windows; fall back to Vulkan if no DX12 adapter supports the surface.
        create_new.native_adapter_selector = Some(Arc::new(|adapters, surface| {
            let compatible: Vec<&wgpu::Adapter> = adapters
                .iter()
                .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
                .collect();
            let chosen = compatible
                .iter()
                .find(|a| {
                    let info = a.get_info();
                    info.backend == wgpu::Backend::Dx12
                        && info.device_type == wgpu::DeviceType::DiscreteGpu
                })
                .or_else(|| {
                    compatible
                        .iter()
                        .find(|a| a.get_info().backend == wgpu::Backend::Dx12)
                })
                .or_else(|| compatible.first())
                .copied();
            chosen
                .cloned()
                .ok_or_else(|| "Không tìm thấy GPU hỗ trợ DirectX 12 hoặc Vulkan.".to_owned())
        }));
    }
    cfg
}

fn run_engine_worker_loop() {
    let stdout = std::io::stdout();
    let _ = frameforge_engine::serve_json_lines(
        std::io::stdin().lock(),
        std::io::BufWriter::new(stdout.lock()),
    );
}

fn main() {
    if env::args().nth(1).as_deref() == Some("--engine-worker") {
        run_engine_worker_loop();
        return;
    }
    let launch = parse_launch_args();
    let mut viewport = ViewportBuilder::default()
        .with_title("FrameForge")
        .with_inner_size([1440.0, 960.0])
        .with_min_inner_size([1024.0, 700.0]);
    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(icon);
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: build_wgpu_config(),
        ..Default::default()
    };

    let result = eframe::run_native(
        "FrameForge",
        options,
        Box::new(move |cc| Ok(Box::new(FrameForgeApp::new(cc, launch)))),
    );

    if let Err(err) = result {
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("FrameForge: Lỗi khởi tạo đồ họa GPU")
            .set_description(format!(
                "Không thể tạo thiết bị đồ họa DirectX 12 hoặc Vulkan để mở FrameForge.\n\nChi tiết: {err}"
            ))
            .set_buttons(rfd::MessageButtons::Ok)
            .show();
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(path: &str, boxes: usize) -> ProjectImage {
        let annotations: Vec<Value> = (0..boxes)
            .map(|i| {
                json!({ "id": i.to_string(), "class_id": 0, "x_min": 0.0, "y_min": 0.0, "x_max": 5.0, "y_max": 5.0 })
            })
            .collect();
        serde_json::from_value(json!({
            "path": path, "width": 10, "height": 10, "status": "ready", "annotations": annotations,
        }))
        .unwrap()
    }

    #[test]
    fn reload_keeps_labels_whose_save_is_still_pending() {
        let local = [image("a.png", 3), image("b.png", 3)];
        let mut loaded = ProjectState {
            images: vec![image("a.png", 1), image("b.png", 1)],
            ..Default::default()
        };
        merge_local_labels(&local, &mut loaded, &HashSet::from(["a.png"]));
        assert_eq!(loaded.images[0].annotations.len(), 3);
        assert_eq!(loaded.images[1].annotations.len(), 1);
    }
}
