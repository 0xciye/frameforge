#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod child_process;
mod cli;
#[path = "../assets/icons/lucide.rs"]
mod icons;
mod state;
mod textures;
mod theme;
mod ui;
mod watcher;

use std::collections::{HashMap, HashSet};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{
    Align2, Color32, CornerRadius, Frame, Id, Margin, Stroke, StrokeKind, Vec2, ViewportBuilder,
    ViewportCommand,
};
use egui_wgpu::{SurfaceConfig, WgpuConfiguration, WgpuSetup, wgpu};
use serde_json::{Value, json};

use crate::backend::Backend;
use crate::backend::security::{open_directory_in_explorer, validate_extension};
use crate::backend::types::{
    BackendEvent, EngineStatus, HealthResponse, InferenceCapabilities, JobId,
};
use crate::backend::worker::WORKER_CANCELLED;
use crate::state::keymap::KeyAction;
use crate::state::prefs::UiPrefs;
use crate::state::project::{
    Annotation, MediaSource, NegativeCandidate, ProjectImage, ProjectState, folder_name,
    format_vi_count, is_inside,
};
use crate::textures::{ImageTextureCache, PreviewTextureLoader, ThumbnailTextureCache};
use crate::theme::{APP_BG, BLUE, DEFAULT_UI_SCALE, MAX_UI_SCALE, MIN_UI_SCALE, TEXT};
use crate::ui::dataset::{
    DatasetCommand, DatasetExportResult, DatasetReport, DatasetWorkspaceState, show_dataset_tab,
};
use crate::ui::extract::options::{ExtractionOptions, ExtractionProgress};
use crate::ui::extract::{ExtractCommand, ExtractWorkspaceState, FilterModels, show_extract_tab};
use crate::ui::keymap_modal::{KeymapModalState, show_keymap_modal};
use crate::ui::label::canvas::SaveStatus;
use crate::ui::label::filters::ImageQuery;
use crate::ui::label::model_panel::{InferenceProgressState, RegisteredModel};
use crate::ui::label::{LabelCommand, LabelTask, LabelWorkspaceState, show_label_tab};
use crate::ui::sidebar::{ActiveTab, SidebarAction, SidebarInfo, show_sidebar};
use crate::ui::widgets::{confirm_modal, error_banner};
use crate::watcher::{FolderChange, FolderWatcher};

/// UI preferences are written at most once per second instead of on every image switch.
const SIDEBAR_WIDTH: f32 = 236.0;
const PREFS_SAVE_DELAY: Duration = Duration::from_secs(1);
const SETTINGS_SAVE_DELAY: Duration = Duration::from_millis(500);
/// JSON files written by the app itself must not look like edits made by another tool.
const OWN_JSON_WRITE: Duration = Duration::from_secs(2);
/// Images still being copied cannot be read yet and are tried again.
const SYNC_RETRY_DELAY: Duration = Duration::from_secs(2);
const MAX_SYNC_RETRIES: u32 = 5;

#[derive(Clone)]
struct Workspace {
    folder: String,
    /// Database inside the folder, the `path` of every engine command.
    project_path: String,
}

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
    OpenWorkspace {
        requested: String,
        then_sources: Vec<String>,
    },
    SyncWorkspace {
        workspace: Workspace,
        opening: bool,
        then_sources: Vec<String>,
    },
    LoadProject {
        workspace: Workspace,
        then_sources: Vec<String>,
        preserve_active_image: bool,
    },
    SaveProject,
    SaveSettings,
    SaveAnnotations {
        image_path: String,
        status: String,
    },
    SetProjectClasses {
        class_names: Vec<String>,
        select_model_id: Option<String>,
    },
    DeleteClass,
    DeleteImages {
        deleted_path: String,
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
    AutoLabelBatch,
    ReviewNegativeCandidate {
        project_path: String,
        action: String,
    },
    InspectSources,
    ExtractFrames,
    ValidateDataset {
        config_key: String,
    },
    ExportDataset,
}

enum ActiveModal {
    Open(Option<String>),
    Close,
    DeleteImage {
        image_path: String,
        box_count: usize,
        next_path: Option<String>,
    },
    BulkReview {
        image_paths: Vec<String>,
        empty_count: usize,
    },
    DeleteModel {
        run_id: String,
        label: String,
    },
    AdoptModelClasses {
        run_id: String,
        model_label: String,
        model_classes: Vec<String>,
        project_classes: Vec<String>,
    },
    ResuggestImage {
        checkpoint: String,
        image_path: String,
        fingerprint: String,
        confidence: f64,
        human_boxes: usize,
    },
    ResuggestBatch {
        checkpoint: String,
        confidence: f64,
        count: usize,
    },
    DeleteClass {
        class_id: usize,
        class_name: String,
        box_count: usize,
    },
    OverwriteExtract {
        source_paths: Vec<String>,
        output_dir: String,
        options: Box<ExtractionOptions>,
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
    egui_ctx: egui::Context,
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
    workspace: Option<Workspace>,
    watcher: Option<FolderWatcher>,
    sync_retry_due: Option<Instant>,
    sync_retries: u32,
    /// The command line changed this folder: load it again even when its files are in line.
    database_changed: bool,
    last_own_write: Instant,
    settings_save_due: Option<Instant>,
    prefs: UiPrefs,
    prefs_save_due: Option<Instant>,

    pending_jobs: HashMap<JobId, PendingJob>,
    active_inference_job: Option<JobId>,
    active_extract_job: Option<JobId>,
    opening_project: bool,
    restore_checked: bool,
    saved_notice_until: Option<Instant>,

    active_modal: Option<ActiveModal>,
    keymap_modal: KeymapModalState,
    allow_close: bool,
    closing: bool,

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
            egui_ctx: cc.egui_ctx.clone(),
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
            workspace: None,
            watcher: None,
            sync_retry_due: None,
            sync_retries: 0,
            database_changed: false,
            last_own_write: Instant::now(),
            settings_save_due: None,
            prefs,
            prefs_save_due: None,
            pending_jobs: HashMap::new(),
            active_inference_job: None,
            active_extract_job: None,
            opening_project: false,
            restore_checked: false,
            saved_notice_until: None,
            active_modal: None,
            keymap_modal: KeymapModalState::default(),
            allow_close: false,
            closing: false,
            active_tab: launch.initial_tab,
            ui_scale,
            gpu_label,
            status_text: "Đang khởi động".to_owned(),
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

        if let Some(folder) = launch.initial_project {
            app.begin_open_workspace(folder.to_string_lossy().into_owned(), Vec::new());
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

    fn project_path(&self) -> Option<&str> {
        self.workspace.as_ref().map(|w| w.project_path.as_str())
    }

    fn folder(&self) -> Option<&str> {
        self.workspace.as_ref().map(|w| w.folder.as_str())
    }

    fn schedule_settings_save(&mut self) {
        if self.workspace.is_some() && self.bench.is_none() {
            self.settings_save_due = Some(Instant::now() + SETTINGS_SAVE_DELAY);
        }
    }

    fn tick_settings_save(&mut self, ctx: &egui::Context) {
        let Some(due) = self.settings_save_due else {
            return;
        };
        let now = Instant::now();
        if now < due {
            ctx.request_repaint_after(due - now);
        } else {
            self.flush_settings();
        }
    }

    fn flush_settings(&mut self) {
        if self.settings_save_due.take().is_none() {
            return;
        }
        let Some(workspace) = &self.workspace else {
            return;
        };
        let sources: Vec<&MediaSource> = self
            .project
            .sources
            .iter()
            .filter(|s| !is_inside(&workspace.folder, &s.path))
            .collect();
        let id = self.backend.run_write(
            "save_workspace",
            json!({
                "path": workspace.project_path,
                "settings": self.project.settings,
                "sources": sources,
            }),
        );
        self.pending_jobs.insert(id, PendingJob::SaveSettings);
    }

    fn has_active_work(&self) -> bool {
        self.backend.has_active_worker_jobs()
            || self.label.inference_busy
            || self.extract.extracting
    }

    fn has_pending_saves(&self) -> bool {
        self.settings_save_due.is_some()
            || self.pending_jobs.values().any(|job| {
                matches!(
                    job,
                    PendingJob::SaveAnnotations { .. }
                        | PendingJob::SaveSettings
                        | PendingJob::SaveProject
                        | PendingJob::SetProjectClasses { .. }
                        | PendingJob::DeleteClass
                        | PendingJob::DeleteImages { .. }
                        | PendingJob::BulkReviewImages
                        | PendingJob::SaveAiSuggestions { .. }
                        | PendingJob::ReviewNegativeCandidate { .. }
                )
            })
    }

    fn request_open_folder(&mut self, path: Option<String>) {
        if self.has_active_work() {
            self.active_modal = Some(ActiveModal::Open(path));
        } else {
            self.open_folder_or_dialog(path);
        }
    }

    fn open_folder_or_dialog(&mut self, path: Option<String>) {
        let target = path.or_else(|| {
            rfd::FileDialog::new()
                .set_title("Mở thư mục ảnh")
                .pick_folder()
                .map(|p| p.to_string_lossy().into_owned())
        });
        if let Some(target) = target {
            self.begin_open_workspace(target, Vec::new());
        }
    }

    fn begin_open_workspace(&mut self, path: String, then_sources: Vec<String>) {
        self.flush_settings();
        self.restore_checked = true;
        // A stopping extraction must not add its images to the folder being opened.
        self.active_extract_job = None;
        self.opening_project = true;
        self.status_text = format!("Đang mở {}", folder_name(&path));
        let job_id = self
            .backend
            .run_write("open_workspace", json!({ "path": path }));
        self.pending_jobs.insert(
            job_id,
            PendingJob::OpenWorkspace {
                requested: path,
                then_sources,
            },
        );
    }

    fn dispatch_sync(
        &mut self,
        workspace: Workspace,
        labels: bool,
        opening: bool,
        then_sources: Vec<String>,
    ) {
        let job_id = self.backend.run_write(
            "sync_workspace",
            json!({ "path": workspace.project_path, "labels": labels }),
        );
        self.pending_jobs.insert(
            job_id,
            PendingJob::SyncWorkspace {
                workspace,
                opening,
                then_sources,
            },
        );
    }

    fn watch_folder(&mut self, folder: &str) {
        let ctx = self.egui_ctx.clone();
        match FolderWatcher::new(Path::new(folder), move |wait| {
            ctx.request_repaint_after(wait);
        }) {
            Ok(watcher) => self.watcher = Some(watcher),
            Err(err) => {
                self.watcher = None;
                self.error_message = Some(format!("Thư mục sẽ không tự cập nhật: {err}"));
            }
        }
    }

    /// Follows files pasted, moved or deleted in the open folder.
    fn tick_folder_sync(&mut self, ctx: &egui::Context) {
        let Some(workspace) = self.workspace.clone() else {
            return;
        };
        let busy = self.opening_project
            || self.extract.extracting
            || self.label.inference_busy
            || self.label.bulk_reviewing
            || self.label.gesture.is_some()
            || self.dataset.exporting
            || self.pending_jobs.values().any(|j| {
                matches!(
                    j,
                    PendingJob::SyncWorkspace { .. } | PendingJob::LoadProject { .. }
                )
            });
        if busy {
            return;
        }
        let now = Instant::now();
        if let Some(due) = self.sync_retry_due {
            if now < due {
                ctx.request_repaint_after(due - now);
            } else {
                self.sync_retry_due = None;
                self.dispatch_sync(workspace, false, false, Vec::new());
                return;
            }
        }
        match self.watcher.as_ref().map(FolderWatcher::poll) {
            Some(Ok(Some(change @ (FolderChange::Database | FolderChange::Media)))) => {
                self.sync_retries = 0;
                self.database_changed |= change == FolderChange::Database;
                self.dispatch_sync(workspace, true, false, Vec::new());
            }
            Some(Ok(Some(FolderChange::LabelsOnly)))
                if self.last_own_write.elapsed() > OWN_JSON_WRITE && !self.has_pending_saves() =>
            {
                self.dispatch_sync(workspace, true, false, Vec::new());
            }
            Some(Err(wait)) => ctx.request_repaint_after(wait),
            _ => {}
        }
    }

    /// The image leaves the list at once so the next one can be deleted without waiting; it comes
    /// back when the engine could not move it to the Recycle Bin.
    fn delete_image(&mut self, image_path: String, next_path: Option<String>) {
        let Some(project_path) = self.project_path().map(str::to_owned) else {
            return;
        };
        let id = self.backend.run_write(
            "delete_images",
            json!({ "path": project_path, "image_paths": [&image_path] }),
        );
        self.textures.invalidate(&image_path);
        self.project.images.retain(|img| img.path != image_path);
        self.bump_project_revision();
        if self.label.active_path == image_path
            && let Some(next) = next_path
        {
            self.label.active_path = next;
        }
        self.label.selected_annotation_id = None;
        self.label.gesture = None;
        self.pending_jobs.insert(
            id,
            PendingJob::DeleteImages {
                deleted_path: image_path,
            },
        );
    }

    fn reload_workspace(&mut self) {
        if let Some(workspace) = self.workspace.clone() {
            self.dispatch_load(workspace, Vec::new(), true);
        }
    }

    fn dispatch_load(
        &mut self,
        workspace: Workspace,
        then_sources: Vec<String>,
        preserve_active_image: bool,
    ) {
        let job_id = self.backend.load_project(&workspace.project_path);
        self.pending_jobs.insert(
            job_id,
            PendingJob::LoadProject {
                workspace,
                then_sources,
                preserve_active_image,
            },
        );
    }

    /// Media picked before any folder is open turns the folder it lies in into the workspace.
    fn add_media_paths(&mut self, paths: Vec<String>) {
        let Some(first) = paths.first() else {
            return;
        };
        if self.workspace.is_some() {
            self.dispatch_inspect_sources(paths);
            return;
        }
        let first_path = Path::new(first);
        let folder = if first_path.is_dir() {
            first_path
        } else {
            first_path.parent().unwrap_or(first_path)
        };
        self.begin_open_workspace(folder.to_string_lossy().into_owned(), paths);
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
        let Some(project_path) = self.project_path().map(str::to_owned) else {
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
        self.pending_jobs.insert(job_id, PendingJob::AutoLabelBatch);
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
                    if let Some(proj_path) = self.project_path().map(str::to_owned) {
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
                    if let Some(proj_path) = self.project_path().map(str::to_owned) {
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
                            Some("Hãy mở thư mục ảnh trước khi thêm lớp.".to_owned());
                    }
                }
                LabelCommand::DeleteClass {
                    class_id,
                    class_name,
                    box_count,
                } => {
                    self.active_modal = Some(ActiveModal::DeleteClass {
                        class_id,
                        class_name,
                        box_count,
                    });
                }
                LabelCommand::DeleteImage {
                    image_path,
                    box_count,
                    next_path,
                    confirm,
                } => {
                    if confirm {
                        self.active_modal = Some(ActiveModal::DeleteImage {
                            image_path,
                            box_count,
                            next_path,
                        });
                    } else {
                        self.delete_image(image_path, next_path);
                    }
                }
                LabelCommand::BulkReviewImages {
                    image_paths,
                    empty_count,
                } => {
                    self.active_modal = Some(ActiveModal::BulkReview {
                        image_paths,
                        empty_count,
                    });
                }
                LabelCommand::ImportModel => {
                    if let Some(file) = rfd::FileDialog::new()
                        .set_title("Chọn model .onnx")
                        .add_filter("Model .onnx", &["onnx"])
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
                    self.active_modal = Some(ActiveModal::DeleteModel { run_id, label });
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
                        self.active_modal = Some(ActiveModal::ResuggestImage {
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
                        self.active_modal = Some(ActiveModal::ResuggestBatch {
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
                    if let Some(proj_path) = self.project_path().map(str::to_owned) {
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
                LabelCommand::OpenFolder => self.request_open_folder(None),
                LabelCommand::OpenKeymap => self.keymap_modal.toggle(),
                LabelCommand::ActiveImageChanged(path) => {
                    if let Some(folder) = self.folder().map(str::to_owned) {
                        self.prefs.set_last_image(&folder, &path);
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
        self.status_text = "Đang thêm video và ảnh".to_owned();
        let id = self
            .backend
            .run_short("inspect_sources", json!({ "paths": input_paths }));
        self.pending_jobs.insert(id, PendingJob::InspectSources);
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
            self.bump_project_revision();
            self.schedule_settings_save();
            self.status_text = format!("Đã thêm {} video và ảnh", format_vi_count(added_count));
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
        self.status_text = "Đang trích ảnh".to_owned();
        let job_id = self.backend.run_worker(
            "extract_frames",
            json!({
                "paths": source_paths,
                "other_sources": self.project.video_paths(),
                "output_dir": output_dir,
                "options": options.to_json_value(),
            }),
        );
        self.active_extract_job = Some(job_id);
        self.pending_jobs.insert(job_id, PendingJob::ExtractFrames);
    }

    fn allowed_open_roots(&self) -> Vec<PathBuf> {
        let mut roots = Vec::new();
        if let Some(folder) = self.folder() {
            roots.push(PathBuf::from(folder));
        }
        if !self.extract.output_directory.trim().is_empty() {
            roots.push(PathBuf::from(&self.extract.output_directory));
        }
        if let Some(def) = self.extract.default_output_dir(self.folder()) {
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
                        .set_title("Chọn thư mục lưu dataset")
                        .pick_folder()
                    {
                        let s = dir.to_string_lossy().into_owned();
                        self.dataset.output_directory = s.clone();
                        if let Some(folder) = self.workspace.as_ref().map(|w| &w.folder) {
                            self.prefs
                                .export_dir_by_project
                                .insert(folder.to_lowercase(), s);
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
                                .set_title("Chọn thư mục lưu dataset")
                                .pick_folder()
                            else {
                                continue;
                            };
                            let s = dir.to_string_lossy().into_owned();
                            self.dataset.output_directory = s.clone();
                            if let Some(folder) = self.workspace.as_ref().map(|w| &w.folder) {
                                self.prefs
                                    .export_dir_by_project
                                    .insert(folder.to_lowercase(), s.clone());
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
                    self.status_text = "Đang xuất dataset".to_owned();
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
                    self.label.query = ImageQuery::status(filter);
                    self.active_tab = ActiveTab::Label;
                }
                DatasetCommand::OpenFolder => self.request_open_folder(None),
                DatasetCommand::GoExtract => self.active_tab = ActiveTab::Extract,
            }
        }
    }

    fn handle_extract_commands(&mut self, commands: Vec<ExtractCommand>) {
        for cmd in commands {
            match cmd {
                ExtractCommand::ImportModel => {
                    self.handle_label_commands(vec![LabelCommand::ImportModel]);
                }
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
                        self.add_media_paths(paths);
                    }
                }
                ExtractCommand::AddMediaFolder => {
                    if let Some(folders) = rfd::FileDialog::new()
                        .set_title("Chọn thư mục video hoặc ảnh")
                        .pick_folders()
                    {
                        let paths: Vec<String> = folders
                            .into_iter()
                            .map(|p| p.to_string_lossy().into_owned())
                            .collect();
                        self.add_media_paths(paths);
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
                    self.bump_project_revision();
                    self.schedule_settings_save();
                }
                ExtractCommand::ChooseOutputDir => {
                    if let Some(dir) = rfd::FileDialog::new()
                        .set_title("Chọn thư mục lưu ảnh")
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
                                .set_title("Chọn thư mục lưu ảnh")
                                .pick_folder()
                            else {
                                continue;
                            };
                            picked.to_string_lossy().into_owned()
                        }
                    };
                    if options.existing_file_behavior == "overwrite" {
                        self.active_modal = Some(ActiveModal::OverwriteExtract {
                            source_paths,
                            output_dir: destination,
                            options: Box::new(options),
                        });
                    } else {
                        self.dispatch_extract_frames(source_paths, destination, options);
                    }
                }
                ExtractCommand::CancelExtraction => {
                    if let Some(job_id) = self.active_extract_job {
                        let _ = self.backend.cancel_worker(job_id);
                        self.status_text = "Đang dừng...".to_owned();
                    }
                }
                ExtractCommand::OptionsChanged(opts) => {
                    self.project.settings = opts.to_json_value();
                    self.schedule_settings_save();
                }
                ExtractCommand::OpenImageInLabel(path) => {
                    self.label.query = ImageQuery::default();
                    self.label.active_path = path.clone();
                    self.label.selected_annotation_id = None;
                    self.active_tab = ActiveTab::Label;
                    if let Some(folder) = self.folder().map(str::to_owned) {
                        self.prefs.set_last_image(&folder, &path);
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
                        "Thả thư mục ảnh hoặc video vào đây",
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
        // On the extract tab a folder dropped into an open workspace is more media to cut.
        let as_media = self.active_tab == ActiveTab::Extract && self.workspace.is_some();
        let is_project = |p: &PathBuf| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("ffproj"))
        };
        let folder = dropped
            .iter()
            .find(|p| is_project(p) || (!as_media && p.is_dir()));
        if let Some(folder) = folder {
            self.request_open_folder(Some(folder.to_string_lossy().into_owned()));
            return;
        }
        self.add_media_paths(
            dropped
                .into_iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
        );
    }

    fn poll_backend_events(&mut self) {
        for event in self.backend.poll_events() {
            match event {
                BackendEvent::Progress { job_id, payload } => {
                    let count = |key: &str| payload[key].as_u64().unwrap_or(0) as usize;
                    if matches!(
                        self.pending_jobs.get(&job_id),
                        Some(PendingJob::BulkReviewImages | PendingJob::DeleteClass)
                    ) {
                        if let Some(task) = &mut self.label.label_task {
                            task.done = count("completed_images");
                            task.total = count("total_images");
                        }
                    } else if self.active_extract_job == Some(job_id) {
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
                        workspace,
                        then_sources,
                        preserve_active_image,
                    }) = self.pending_jobs.remove(&job_id)
                    {
                        self.apply_loaded_project(
                            workspace,
                            then_sources,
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
                                if !self.opening_project {
                                    self.status_text = "Sẵn sàng".to_owned();
                                }
                                if !self.restore_checked {
                                    self.restore_checked = true;
                                    if let Some(last) = self.prefs.recent_folders.first().cloned()
                                        && Path::new(&last).is_dir()
                                    {
                                        self.begin_open_workspace(last, Vec::new());
                                    }
                                }
                            }
                            Ok(_) => {
                                self.engine_status = EngineStatus::Error(
                                    "Không khởi động được. Hãy mở lại app.".to_owned(),
                                );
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
        workspace: Workspace,
        then_sources: Vec<String>,
        preserve_active_image: bool,
        result: Result<Box<ProjectState>, String>,
    ) {
        if !preserve_active_image {
            self.opening_project = false;
        }
        let mut loaded = match result {
            Ok(loaded) => *loaded,
            Err(err) => {
                self.error_message = Some(err);
                self.status_text = "Không đọc được thư mục".to_owned();
                return;
            }
        };
        let same_project = self
            .folder()
            .is_some_and(|f| f.eq_ignore_ascii_case(&workspace.folder));
        if preserve_active_image && !same_project {
            // Another folder was opened while this reload was queued.
            return;
        }
        let count = loaded.images.len();
        if same_project {
            self.keep_unsaved_labels(&mut loaded);
        }
        loaded.name = folder_name(&workspace.folder);
        if self.settings_save_due.is_some() && same_project {
            loaded.settings = self.project.settings.clone();
        }
        let known_sources: HashSet<String> = if preserve_active_image {
            self.project
                .sources
                .iter()
                .map(|s| s.path.clone())
                .collect()
        } else {
            HashSet::new()
        };
        self.project = loaded;
        self.workspace = Some(workspace.clone());
        self.bump_project_revision();

        if preserve_active_image {
            // The command line may have changed the settings.
            self.extract.options = ExtractionOptions::from_project_settings(&self.project.settings);
            for source in &self.project.sources {
                if source.kind == "video" && !known_sources.contains(&source.path) {
                    self.extract.selected_paths.insert(source.path.clone());
                }
            }
            let current: HashSet<&str> = self
                .project
                .sources
                .iter()
                .map(|s| s.path.as_str())
                .collect();
            self.extract
                .selected_paths
                .retain(|p| current.contains(p.as_str()));
            return;
        }

        self.textures.clear();
        self.preview_loader.clear();
        self.thumbs.clear();
        self.extract
            .sync_from_project(&self.project, &workspace.folder);
        self.extract.output_directory.clear();
        self.extract.progress = None;
        let saved_export = self
            .prefs
            .export_dir_by_project
            .get(&workspace.folder.to_lowercase())
            .map(String::as_str);
        self.dataset.reset_for_project(saved_export);
        let saved_last = self.prefs.last_image(&workspace.folder).map(str::to_owned);
        self.label
            .reset_for_new_project(saved_last.as_deref(), &self.project);
        if self.bench.is_none() {
            self.prefs.remember_folder(&workspace.folder);
            self.save_prefs();
        }
        self.status_text = format!(
            "Đã mở {} · {} ảnh",
            self.project.name,
            format_vi_count(count)
        );
        if !then_sources.is_empty() {
            self.dispatch_inspect_sources(then_sources);
        }
    }

    fn apply_sync(
        &mut self,
        workspace: Workspace,
        opening: bool,
        then_sources: Vec<String>,
        result: Result<Value, String>,
    ) {
        let data = match result {
            Ok(data) => data,
            Err(err) => {
                if opening {
                    self.opening_project = false;
                    if let Some(current) = self.folder().map(str::to_owned) {
                        self.watch_folder(&current);
                    }
                }
                self.error_message = Some(err);
                self.status_text = "Không đọc được thư mục".to_owned();
                return;
            }
        };
        let count = |key: &str| data.get(key).and_then(Value::as_u64).unwrap_or(0) as usize;
        if count("error_count") > 0 && self.sync_retries < MAX_SYNC_RETRIES {
            self.sync_retries += 1;
            self.sync_retry_due = Some(Instant::now() + SYNC_RETRY_DELAY);
        }
        if opening {
            self.dispatch_load(workspace, then_sources, false);
            return;
        }
        let database_changed = std::mem::take(&mut self.database_changed);
        if data.get("changed").and_then(Value::as_bool) != Some(true) && !database_changed {
            return;
        }
        let parts: Vec<String> = [
            ("added_images", "Thêm", "ảnh"),
            ("removed_images", "Bỏ", "ảnh"),
            ("relocated_images", "Chuyển", "ảnh"),
            ("updated_labels", "Đọc lại", "nhãn"),
        ]
        .into_iter()
        .filter(|(key, _, _)| count(key) > 0)
        .map(|(key, verb, unit)| format!("{verb} {} {unit}", format_vi_count(count(key))))
        .collect();
        if !parts.is_empty() {
            self.status_text = parts.join(" · ");
        }
        self.dispatch_load(workspace, then_sources, true);
    }

    /// A reload must not undo label edits whose save is still queued or failed and can be retried,
    /// nor bring back images whose deletion is still queued.
    fn keep_unsaved_labels(&self, loaded: &mut ProjectState) {
        for job in self.pending_jobs.values() {
            if let PendingJob::DeleteImages { deleted_path } = job {
                loaded.images.retain(|img| img.path != *deleted_path);
            }
        }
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
        self.last_own_write = Instant::now();
        match pending {
            PendingJob::OpenWorkspace {
                requested,
                then_sources,
            } => match result {
                Ok(data) => {
                    let text = |key: &str| {
                        data.get(key)
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned()
                    };
                    let workspace = Workspace {
                        folder: text("folder"),
                        project_path: text("project_path"),
                    };
                    self.sync_retries = 0;
                    self.sync_retry_due = None;
                    // Watch before listing, so nothing added in between is missed.
                    self.watch_folder(&workspace.folder);
                    self.dispatch_sync(workspace, true, true, then_sources);
                }
                Err(err) => {
                    self.opening_project = false;
                    if !Path::new(&requested).exists() {
                        self.prefs.forget_folder(&requested);
                        self.save_prefs();
                    }
                    self.error_message = Some(err);
                    self.status_text = "Không mở được thư mục".to_owned();
                }
            },
            PendingJob::SyncWorkspace {
                workspace,
                opening,
                then_sources,
            } => self.apply_sync(workspace, opening, then_sources, result),
            // Delivered as `BackendEvent::ProjectLoaded`.
            PendingJob::LoadProject { .. } => {}
            PendingJob::SaveProject => match result {
                Ok(_) => {
                    if let Some(workspace) = self.workspace.clone() {
                        self.dispatch_sync(workspace, false, false, Vec::new());
                    }
                }
                Err(err) => self.error_message = Some(err),
            },
            PendingJob::SaveSettings => match result {
                Ok(_) => {
                    self.saved_notice_until = Some(Instant::now() + Duration::from_millis(1500));
                }
                Err(err) => self.error_message = Some(err),
            },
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
                                "Đã dùng lớp của model: {}",
                                self.project.class_names.join(", ")
                            ));
                        }
                        if data.get("images").is_some() {
                            self.reload_workspace();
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
            PendingJob::DeleteClass => {
                self.label.applying_classes = false;
                self.label.label_task = None;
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
                        let failed = data
                            .get("json_errors")
                            .and_then(Value::as_array)
                            .map_or(0, Vec::len);
                        if failed > 0 {
                            self.error_message = Some(format!(
                                "Box của lớp {deleted_name} còn trong {} tệp nhãn vì không ghi được. Hãy đóng ứng dụng đang mở các tệp đó rồi xóa box trong tệp.",
                                format_vi_count(failed)
                            ));
                        }
                        self.reload_workspace();
                    }
                    Err(err) => {
                        self.label.class_error = Some(err.clone());
                        self.error_message = Some(err);
                    }
                }
            }
            PendingJob::DeleteImages { deleted_path } => match result {
                Ok(_) => {
                    self.label.history.delete_for_path(&deleted_path);
                    self.label.save_states.remove(&deleted_path);
                    self.status_text = "Đã chuyển ảnh vào Thùng rác".to_owned();
                }
                Err(err) => {
                    self.error_message = Some(err);
                    self.reload_workspace();
                }
            },
            PendingJob::BulkReviewImages => {
                self.label.bulk_reviewing = false;
                self.label.label_task = None;
                match result {
                    Ok(data) => {
                        self.label.bulk_review_message = Some(bulk_review_summary(&data));
                        self.reload_workspace();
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
                                Some(format!("Đã thêm model {model_label}"));
                        } else if !self.project.has_any_labels_or_candidates()
                            && self.workspace.is_some()
                        {
                            self.active_modal = Some(ActiveModal::AdoptModelClasses {
                                run_id,
                                model_label,
                                model_classes: class_names,
                                project_classes: self.project.class_names.clone(),
                            });
                        } else {
                            self.label.inference_message = Some(format!(
                                "Đã thêm model {model_label} · lớp khác với thư mục"
                            ));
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
                                Some("Đã dừng, không có gợi ý nào được lưu.".to_owned());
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
                        if let Some(proj_path) = self.project_path().map(str::to_owned) {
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
                                Some(format!("Đã bỏ {skipped_large} box chạm mép ảnh."));
                        } else {
                            let base = if has_neg {
                                "AI không thấy đối tượng nào.".to_owned()
                            } else {
                                format!("Có {ann_count} gợi ý.")
                            };
                            self.label.inference_message = Some(if skipped_large > 0 {
                                format!("{base} Đã bỏ {skipped_large} box chạm mép ảnh.")
                            } else {
                                base
                            });
                        }
                        self.reload_workspace();
                    }
                    Err(err) => {
                        self.label.inference_error = Some(err);
                    }
                }
            }
            PendingJob::AutoLabelBatch => {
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
                            "{prefix}: {processed} ảnh · {with_det} có box · {neg} ảnh trống"
                        ));
                        self.reload_workspace();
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
                            "Đã duyệt là ảnh trống.".to_owned()
                        } else {
                            "Đã đánh dấu ảnh có đối tượng.".to_owned()
                        });
                        if self.project_path() == Some(project_path.as_str())
                            && !self.apply_candidate_review(&data)
                        {
                            self.reload_workspace();
                        }
                    }
                    Err(err) => {
                        self.label.inference_error = Some(err);
                    }
                }
            }
            PendingJob::InspectSources => match result {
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
                                "Không có video hoặc ảnh nào đọc được.".to_owned()
                            }));
                        self.status_text = "Không thêm được tệp nào".to_owned();
                    } else {
                        self.add_media_sources(sources);
                        if unsupported > 0 || first_err.is_some() {
                            let mut parts = Vec::new();
                            if unsupported > 0 {
                                parts.push(format!("Đã bỏ {unsupported} tệp không đọc được."));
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
                    self.status_text = "Không thêm được tệp".to_owned();
                }
            },
            PendingJob::ExtractFrames => {
                self.extract.extracting = false;
                // Switching folders drops the job; its images belong to the folder that was open.
                if self.active_extract_job != Some(job_id) {
                    return;
                }
                self.active_extract_job = None;
                match result {
                    Ok(data) => {
                        if let Ok(prog) = serde_json::from_value::<ExtractionProgress>(data.clone())
                        {
                            self.extract.progress = Some(prog);
                        }
                        let merged = self.project.merge_extracted(&data);
                        for path in &merged.overwritten {
                            self.textures.invalidate(path);
                            self.thumbs.invalidate(path);
                            self.label.history.delete_for_path(path);
                        }
                        let overwritten_labeled = merged.overwritten_labeled;

                        self.bump_project_revision();
                        if let Some(path) = self.project_path().map(str::to_owned) {
                            let id = self.backend.save_project(&path, self.project.clone());
                            self.pending_jobs.insert(id, PendingJob::SaveProject);
                        }

                        let exported = data
                            .get("exported_images")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as usize;
                        let stopped = data.get("cancelled").and_then(Value::as_bool) == Some(true);
                        self.status_text = if stopped {
                            format!("Đã dừng, giữ {} ảnh", format_vi_count(exported))
                        } else {
                            format!("Đã trích {} ảnh", format_vi_count(exported))
                        };
                        if overwritten_labeled > 0 {
                            self.error_message = Some(format!(
                                "{overwritten_labeled} ảnh bị ghi đè, nhãn cũ của chúng đã xóa."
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
                            self.status_text = "Đã dừng trích ảnh".to_owned();
                        } else {
                            self.error_message = Some(err);
                            self.status_text = "Không trích được ảnh".to_owned();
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
                        self.status_text =
                            format!("Đã xuất dataset · {} ảnh", format_vi_count(exp.image_count));
                        self.dataset.exported = Some(exp);
                        self.dataset.error = None;
                    }
                    Err(err) => {
                        self.dataset.error = Some(err);
                        self.status_text = "Không xuất được dataset".to_owned();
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
            ActiveModal::Open(target) => {
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Mở thư mục khác",
                    "Việc đang chạy sẽ dừng lại.",
                    "Mở thư mục",
                    "Hủy",
                    true,
                ) {
                    Some(true) => {
                        self.backend.cancel_all_workers();
                        self.open_folder_or_dialog(target);
                    }
                    Some(false) => {}
                    None => self.active_modal = Some(ActiveModal::Open(target)),
                }
            }
            ActiveModal::Close => {
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Thoát FrameForge",
                    "Việc đang chạy sẽ dừng lại.",
                    "Thoát",
                    "Ở lại",
                    true,
                ) {
                    Some(true) => {
                        self.backend.cancel_all_workers();
                        self.begin_close();
                    }
                    Some(false) => {}
                    None => self.active_modal = Some(ActiveModal::Close),
                }
            }
            ActiveModal::DeleteImage {
                image_path,
                box_count,
                next_path,
            } => {
                let name = Path::new(&image_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&image_path);
                let body = format!("Chuyển \"{name}\" và {box_count} box của ảnh vào Thùng rác?");
                match confirm_modal(ctx, &mut open, "Xóa ảnh", &body, "Xóa ảnh", "Hủy", true)
                {
                    Some(true) => self.delete_image(image_path, next_path),
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::DeleteImage {
                            image_path,
                            box_count,
                            next_path,
                        });
                    }
                }
            }
            ActiveModal::BulkReview {
                image_paths,
                empty_count,
            } => {
                let mut body = format!(
                    "Duyệt {} ảnh đang hiện trong danh sách? Mọi gợi ý AI của các ảnh này được chấp nhận.",
                    format_vi_count(image_paths.len())
                );
                if empty_count > 0 {
                    body.push_str(&format!(
                        "\n{} ảnh không có box sẽ được tính là ảnh trống.",
                        format_vi_count(empty_count)
                    ));
                }
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Duyệt nhiều ảnh",
                    &body,
                    "Duyệt tất cả",
                    "Hủy",
                    false,
                ) {
                    Some(true) => {
                        if let Some(proj_path) = self.project_path().map(str::to_owned) {
                            self.label.bulk_reviewing = true;
                            self.label.label_task = Some(LabelTask::new("Đang duyệt"));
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
                        self.active_modal = Some(ActiveModal::BulkReview {
                            image_paths,
                            empty_count,
                        });
                    }
                }
            }
            ActiveModal::DeleteModel { run_id, label } => {
                let body = format!(
                    "Xóa model \"{label}\" khỏi FrameForge? Tệp .onnx gốc và các box đã có vẫn còn."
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
                        self.active_modal = Some(ActiveModal::DeleteModel { run_id, label });
                    }
                }
            }
            ActiveModal::AdoptModelClasses {
                run_id,
                model_label,
                model_classes,
                project_classes,
            } => {
                let proj_str = if project_classes.is_empty() {
                    "Chưa có lớp".to_owned()
                } else {
                    project_classes.join(", ")
                };
                let body = format!(
                    "Lớp của model {model_label}: {}.\nLớp của thư mục: {proj_str}.\n\nĐổi lớp của thư mục theo model?",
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
                        if let Some(proj_path) = self.project_path().map(str::to_owned) {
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
                        self.label.inference_message = Some(format!(
                            "Đã thêm model {model_label} · lớp khác với thư mục"
                        ));
                    }
                    None => {
                        self.active_modal = Some(ActiveModal::AdoptModelClasses {
                            run_id,
                            model_label,
                            model_classes,
                            project_classes,
                        });
                    }
                }
            }
            ActiveModal::ResuggestImage {
                checkpoint,
                image_path,
                fingerprint,
                confidence,
                human_boxes,
            } => {
                let body = format!(
                    "Gợi ý AI sẽ thay {human_boxes} box bạn đã vẽ hoặc duyệt trên ảnh này."
                );
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Thay box của ảnh",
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
                        self.active_modal = Some(ActiveModal::ResuggestImage {
                            checkpoint,
                            image_path,
                            fingerprint,
                            confidence,
                            human_boxes,
                        });
                    }
                }
            }
            ActiveModal::ResuggestBatch {
                checkpoint,
                confidence,
                count,
            } => {
                let body = format!(
                    "Mọi box hiện có của {} ảnh sẽ bị xóa và thay bằng gợi ý mới.",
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
                        self.active_modal = Some(ActiveModal::ResuggestBatch {
                            checkpoint,
                            confidence,
                            count,
                        });
                    }
                }
            }
            ActiveModal::DeleteClass {
                class_id,
                class_name,
                box_count,
            } => {
                let body = if box_count > 0 {
                    format!(
                        "Xóa lớp \"{class_name}\" và {} box của lớp này? Số thứ tự các lớp phía sau sẽ giảm đi 1.",
                        format_vi_count(box_count)
                    )
                } else {
                    format!("Xóa lớp \"{class_name}\"?")
                };
                match confirm_modal(ctx, &mut open, "Xóa lớp", &body, "Xóa lớp", "Hủy", true)
                {
                    Some(true) => {
                        if let Some(proj_path) = self.project_path().map(str::to_owned) {
                            self.label.applying_classes = true;
                            self.label.label_task = Some(LabelTask::new("Đang xóa lớp"));
                            let id = self.backend.run_write(
                                "delete_project_class",
                                json!({
                                    "path": proj_path,
                                    "class_id": class_id,
                                }),
                            );
                            self.pending_jobs.insert(id, PendingJob::DeleteClass);
                        }
                    }
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::DeleteClass {
                            class_id,
                            class_name,
                            box_count,
                        });
                    }
                }
            }
            ActiveModal::OverwriteExtract {
                source_paths,
                output_dir,
                options,
            } => {
                let body = format!(
                    "Ảnh trùng tên trong thư mục này sẽ bị thay, nhãn cũ của chúng bị xóa:\n{output_dir}"
                );
                match confirm_modal(
                    ctx,
                    &mut open,
                    "Ghi đè ảnh cũ",
                    &body,
                    "Ghi đè",
                    "Hủy",
                    true,
                ) {
                    Some(true) => {
                        self.dispatch_extract_frames(source_paths, output_dir, *options);
                    }
                    Some(false) => {}
                    None => {
                        self.active_modal = Some(ActiveModal::OverwriteExtract {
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
        if self.allow_close || self.bench.is_some() || self.screenshot_out.is_some() {
            return;
        }
        if self.has_active_work() && !self.closing {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.active_modal = Some(ActiveModal::Close);
        } else if self.has_pending_saves() {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.begin_close();
        } else {
            self.save_prefs();
        }
    }

    fn begin_close(&mut self) {
        self.closing = true;
        self.settings_save_due = self.settings_save_due.map(|_| Instant::now());
        self.save_prefs();
    }

    /// Closes once every queued save has reached the disk.
    fn tick_close(&mut self, ctx: &egui::Context) {
        if self.closing && !self.allow_close && !self.has_pending_saves() {
            self.allow_close = true;
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
    }

    fn handle_screenshot(&mut self, ctx: &egui::Context) {
        if self.screenshot_out.is_none() {
            return;
        }
        if self.opening_project {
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
            && self.workspace.is_some()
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
        if self.active_modal.is_some() || self.keymap_modal.open || ctx.egui_wants_keyboard_input()
        {
            return;
        }
        let mut scale_delta = 0.0_f32;
        let mut reset_scale = false;
        let mut cmd_open = false;

        let keymap = &self.prefs.keymap;
        ctx.input(|i| {
            if keymap.get(KeyAction::UiScaleUp).pressed(i) {
                scale_delta += 0.06;
            }
            if keymap.get(KeyAction::UiScaleDown).pressed(i) {
                scale_delta -= 0.06;
            }
            if keymap.get(KeyAction::UiScaleReset).pressed(i) {
                reset_scale = true;
            }
            if keymap.get(KeyAction::OpenFolder).pressed(i) {
                cmd_open = true;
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

        if cmd_open {
            self.request_open_folder(None);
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
        self.tick_settings_save(&ctx);
        self.tick_folder_sync(&ctx);
        self.tick_close(&ctx);
        self.tick_prefs_save(&ctx);
        self.tick_bench_before_ui(&ctx);
        self.handle_screenshot(&ctx);

        let total_images = self.project.images.len();
        let (todo_images, reviewed_images) = self.todo_and_reviewed_counts();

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
        let _ = (total_images, &self.gpu_label);

        let mut extract_commands = Vec::new();
        let mut label_commands = Vec::new();
        let mut dataset_commands = Vec::new();
        let workspace = self.workspace.clone();
        let engine_ready = matches!(self.engine_status, EngineStatus::Ready { .. });
        let modal_open = self.active_modal.is_some() || self.keymap_modal.open;
        let mut sidebar_action = None;
        egui::CentralPanel::default()
            .frame(Frame::new().fill(APP_BG).inner_margin(Margin::same(8)))
            .show(ui, |ui| {
                let full = ui.available_rect_before_wrap();
                let side =
                    egui::Rect::from_min_size(full.min, egui::vec2(SIDEBAR_WIDTH, full.height()));
                let mut side_ui = ui.new_child(egui::UiBuilder::new().max_rect(side));
                let info = SidebarInfo {
                    folder: workspace.as_ref().map(|w| w.folder.as_str()),
                    recent_folders: &self.prefs.recent_folders,
                    engine_status: &self.engine_status,
                    status_text: &self.status_text,
                    status_ok: show_saved_badge,
                    project_revision: self.project_revision,
                    image_set_revision: self.image_set_revision,
                    todo: todo_images,
                    reviewed: reviewed_images,
                };
                sidebar_action = show_sidebar(
                    &mut side_ui,
                    &info,
                    &mut self.active_tab,
                    &self.project,
                    &mut self.label,
                    &mut self.extract,
                    &mut extract_commands,
                );
                let mut main_rect = full;
                main_rect.min.x = side.right() + 8.0;
                let mut main_ui = ui.new_child(egui::UiBuilder::new().max_rect(main_rect));
                let ui = &mut main_ui;
                if let Some(err) = self.error_message.clone()
                    && error_banner(ui, &err)
                {
                    self.error_message = None;
                }
                match self.active_tab {
                    ActiveTab::Extract => {
                        extract_commands = show_extract_tab(
                            ui,
                            &mut self.extract,
                            &self.project,
                            workspace.as_ref().map(|w| w.folder.as_str()),
                            engine_ready,
                            &FilterModels {
                                models: &self.label.models,
                                importing: self.label.model_import_busy,
                                error: self.label.model_error.as_deref(),
                            },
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
                            workspace.is_some(),
                            &mut self.textures,
                            &mut self.thumbs,
                            &self.prefs.keymap,
                            modal_open,
                        );
                    }
                    ActiveTab::Dataset => {
                        dataset_commands = show_dataset_tab(
                            ui,
                            &mut self.dataset,
                            &self.project,
                            workspace.as_ref().map(|w| w.project_path.as_str()),
                            self.project_revision,
                            engine_ready,
                        );
                    }
                }
            });
        if let Some(action) = sidebar_action {
            match action {
                SidebarAction::Folder => self.request_open_folder(None),
                SidebarAction::Recent(p) => self.request_open_folder(Some(p)),
                SidebarAction::Keymap => self.keymap_modal.toggle(),
            }
        }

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
        if show_keymap_modal(&ctx, &mut self.keymap_modal, &mut self.prefs.keymap) {
            self.save_prefs();
        }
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
        (
            "skipped_not_empty_count",
            "ảnh chưa duyệt vì có thể còn đối tượng",
        ),
        (
            "skipped_changed_count",
            "ảnh chưa duyệt vì tệp đã đổi hoặc mất",
        ),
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
            chosen.cloned().ok_or_else(|| {
                "Không tìm thấy card đồ họa hỗ trợ DirectX 12 hoặc Vulkan.".to_owned()
            })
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
    if env::args().nth(1).as_deref() == Some(cli::CLI_FLAG) {
        std::process::exit(cli::run(env::args().skip(2).collect()));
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
            .set_title("FrameForge không mở được")
            .set_description(format!(
                "Card đồ họa không chạy được DirectX 12 hoặc Vulkan. Hãy cập nhật driver rồi mở lại.\n\nChi tiết: {err}"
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
