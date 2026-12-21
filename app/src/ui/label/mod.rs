pub mod canvas;
pub mod filters;
pub mod geometry;
pub mod history;
pub mod image_list;
pub mod model_panel;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use egui::{
    Align, Color32, CornerRadius, Frame, Key, Layout, Margin, Rect, ScrollArea, Sense, Stroke,
    StrokeKind, TextEdit, Ui, Vec2, vec2,
};

use frameforge_engine::box_rules::{ObjectBox, redundant_boxes};

use crate::icons;
use crate::state::keymap::{KeyAction, KeyBinding, Keymap};
use crate::state::project::{Annotation, ProjectImage, ProjectState};
use crate::textures::ImageTextureCache;
use crate::textures::ThumbnailTextureCache;
use crate::theme::{self, BLUE_BORDER, BLUE_SOFT, DANGER_TEXT, LINE_SOFT, TEXT, TEXT_MUTED, WARN};
use crate::ui::label::canvas::{
    CanvasAction, Gesture, MAX_ZOOM, MIN_ZOOM, SaveStatus, Tool, ZOOM_STEP, show_canvas_panel,
};
use crate::ui::label::filters::{
    ImageQuery, class_shortcuts, filter_image_indices, shortcut_badge_for_class,
};
use crate::ui::label::geometry::{
    Point, ResizeHandle, class_color, class_name_for, move_box, resize_box,
};
use crate::ui::label::history::AnnotationHistoryStore;
use crate::ui::label::image_list::{
    ImageListAction, build_position_map, list_header_height, show_list_header, show_strip,
};
use crate::ui::label::model_panel::{
    DEFAULT_CONFIDENCE_PERCENT, InferenceProgressState, ModelPanelAction, RegisteredModel,
    show_model_panel,
};
use crate::ui::widgets::{ButtonTone, apply_cursor, icon_button, panel_frame, styled_button};

pub enum LabelCommand {
    SaveAnnotations {
        image_path: String,
        annotations: Vec<Annotation>,
        status: String,
        fingerprint: String,
    },
    SetProjectClasses {
        class_names: Vec<String>,
        select_model_id: Option<String>,
    },
    DeleteClass {
        class_id: usize,
        class_name: String,
        box_count: usize,
    },
    DeleteImage {
        image_path: String,
        box_count: usize,
        next_path: Option<String>,
        confirm: bool,
    },
    BulkReviewImages {
        image_paths: Vec<String>,
        empty_count: usize,
    },
    ImportModel,
    DeleteModel(String),
    RefreshModels,
    PredictCurrent {
        checkpoint: String,
        image_path: String,
        fingerprint: String,
        confidence: f64,
        human_boxes: usize,
    },
    StartBatchInference {
        checkpoint: String,
        confidence: f64,
        replace: bool,
        count: usize,
    },
    CancelInference,
    ReviewNegativeCandidate {
        candidate_id: String,
        action: String,
        fingerprint: Option<String>,
    },
    OpenFolder,
    OpenKeymap,
    ActiveImageChanged(String),
}

#[derive(Clone, Default)]
pub struct ViewCounts {
    pub views: [usize; 6],
    pub classes: Vec<usize>,
}

pub struct LabelWorkspaceState {
    pub list_width: f32,
    pub active_path: String,
    pub query: ImageQuery,
    pub scroll_to_row: Option<usize>,
    scroll_to_active: bool,

    pub tool: Tool,
    pub last_draw_class_id: usize,
    pub selected_annotation_id: Option<String>,
    last_box_delete: Option<Instant>,
    pub gesture: Option<Gesture>,

    pub zoom: f32,
    pub pan: Vec2,
    pub zoom_locked: bool,
    pub show_box_labels: bool,
    pub show_crosshair: bool,
    pub space_held: bool,

    pub history: AnnotationHistoryStore,
    pub save_states: HashMap<String, SaveStatus>,

    pub class_draft: Option<String>,
    pub class_error: Option<String>,
    pub applying_classes: bool,

    pub ai_panel_open: bool,
    pub models: Vec<RegisteredModel>,
    pub selected_model_id: String,
    pub confidence_percent: u32,
    pub resuggest_labeled: bool,
    pub models_loading: bool,
    pub model_import_busy: bool,
    pub model_error: Option<String>,
    pub inference_busy: bool,
    pub inference_cancelling: bool,
    pub inference_progress: Option<InferenceProgressState>,
    pub inference_message: Option<String>,
    pub inference_error: Option<String>,
    pub reviewing_candidate_id: Option<String>,

    pub bulk_reviewing: bool,
    pub bulk_review_message: Option<String>,

    // O(1) derived caches rebuilt only on revision / filter / search change
    cached_revision: u64,
    cached_image_set: u64,
    /// Videos the images were cut from, with the number of images of each.
    cached_sources: Vec<(String, usize)>,
    view_counts: (Option<(u64, u64, usize)>, ViewCounts),
    cached_query: ImageQuery,
    cached_visible_indices: Vec<usize>,
    cached_image_pos: HashMap<String, usize>,
    /// Visible row of each project image, `HIDDEN_ROW` when filtered out.
    cached_visible_rows: Vec<u32>,
    cached_reviewed_count: usize,
    cached_batch: Option<(u64, Option<String>, usize)>,
}

const HIDDEN_ROW: u32 = u32::MAX;

/// Pressing Delete once too often after removing a box must not remove the image.
const BOX_DELETE_GUARD: Duration = Duration::from_millis(600);

impl Default for LabelWorkspaceState {
    fn default() -> Self {
        Self {
            list_width: 240.0,
            active_path: String::new(),
            query: ImageQuery::default(),
            scroll_to_row: None,
            scroll_to_active: false,
            tool: Tool::Select,
            last_draw_class_id: 0,
            selected_annotation_id: None,
            last_box_delete: None,
            gesture: None,
            zoom: 1.0,
            pan: Vec2::ZERO,
            zoom_locked: false,
            show_box_labels: true,
            show_crosshair: true,
            space_held: false,
            history: AnnotationHistoryStore::default(),
            save_states: HashMap::new(),
            class_draft: None,
            class_error: None,
            applying_classes: false,
            ai_panel_open: true,
            models: Vec::new(),
            selected_model_id: String::new(),
            confidence_percent: DEFAULT_CONFIDENCE_PERCENT,
            resuggest_labeled: false,
            models_loading: false,
            model_import_busy: false,
            model_error: None,
            inference_busy: false,
            inference_cancelling: false,
            inference_progress: None,
            inference_message: None,
            inference_error: None,
            reviewing_candidate_id: None,
            bulk_reviewing: false,
            bulk_review_message: None,
            cached_revision: u64::MAX,
            cached_image_set: u64::MAX,
            cached_sources: Vec::new(),
            view_counts: (None, ViewCounts::default()),
            cached_query: ImageQuery::default(),
            cached_visible_indices: Vec::new(),
            cached_image_pos: HashMap::new(),
            cached_visible_rows: Vec::new(),
            cached_reviewed_count: 0,
            cached_batch: None,
        }
    }
}

impl LabelWorkspaceState {
    pub fn reset_for_new_project(
        &mut self,
        saved_last_image: Option<&str>,
        project: &ProjectState,
    ) {
        self.history.clear_all();
        self.save_states.clear();
        self.gesture = None;
        self.selected_annotation_id = None;
        self.query = ImageQuery::default();
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
        self.class_draft = None;
        self.class_error = None;
        self.inference_message = None;
        self.inference_error = None;
        self.bulk_review_message = None;
        self.cached_revision = u64::MAX;
        self.cached_image_set = u64::MAX;
        self.cached_batch = None;
        self.scroll_to_active = true;

        if let Some(last) = saved_last_image
            && project.images.iter().any(|img| img.path == last)
        {
            self.active_path = last.to_owned();
        } else {
            self.active_path = project
                .images
                .first()
                .map(|img| img.path.clone())
                .unwrap_or_default();
        }
    }

    /// Videos the images were cut from, with how many images each.
    pub fn cached_sources(&self) -> &[(String, usize)] {
        &self.cached_sources
    }

    /// Counts for the sidebar views and classes, worked out again only after labels change.
    pub fn view_counts(
        &mut self,
        project: &ProjectState,
        project_revision: u64,
        image_set_revision: u64,
    ) -> &ViewCounts {
        let key = (
            project_revision,
            image_set_revision,
            project.class_names.len(),
        );
        if self.view_counts.0 != Some(key) {
            let mut counts = ViewCounts {
                views: [0; 6],
                classes: vec![0; project.class_names.len()],
            };
            for image in &project.images {
                let todo = image.status != "reviewed";
                let boxes = image.active_box_count();
                let unsure = image.annotations.iter().any(|a| {
                    a.review_status != "rejected"
                        && a.source == "ai"
                        && a.confidence.is_some_and(|c| c < 0.6)
                });
                counts.views[0] += usize::from(todo);
                counts.views[1] += usize::from(todo && unsure);
                counts.views[2] += usize::from(todo && boxes > 1);
                counts.views[3] += usize::from(image.has_pending_negative());
                counts.views[4] += usize::from(!todo);
                counts.views[5] += 1;
                let mut seen = vec![false; counts.classes.len()];
                for a in image
                    .annotations
                    .iter()
                    .filter(|a| a.review_status != "rejected")
                {
                    if let Some(s) = seen.get_mut(a.class_id) {
                        *s = true;
                    }
                }
                for (count, s) in counts.classes.iter_mut().zip(seen) {
                    *count += usize::from(s);
                }
            }
            self.view_counts = (Some(key), counts);
        }
        &self.view_counts.1
    }

    pub fn image_index(&self, path: &str) -> Option<usize> {
        self.cached_image_pos.get(path).copied()
    }

    fn visible_row(&self, path: &str) -> Option<usize> {
        let row = *self.cached_visible_rows.get(self.image_index(path)?)?;
        (row != HIDDEN_ROW).then_some(row as usize)
    }

    /// Label edits bump only `project_revision`: the path index survives, and the visible list is
    /// rebuilt only when the active filter depends on labels. Returns whether the filter changed.
    pub fn ensure_caches(
        &mut self,
        project: &ProjectState,
        project_revision: u64,
        image_set_revision: u64,
    ) -> bool {
        let query_changed = self.cached_query != self.query;
        let images_changed = self.cached_image_set != image_set_revision;
        let labels_changed = self.cached_revision != project_revision;
        if images_changed {
            self.cached_image_pos = build_position_map(&project.images);
            let mut sources: BTreeMap<&str, usize> = BTreeMap::new();
            for source in project.images.iter().filter_map(|i| i.video_source()) {
                *sources.entry(source).or_default() += 1;
            }
            self.cached_sources = sources
                .into_iter()
                .map(|(path, count)| (path.to_owned(), count))
                .collect();
            if self
                .query
                .source
                .as_ref()
                .is_some_and(|wanted| !self.cached_sources.iter().any(|(path, _)| path == wanted))
            {
                self.query.source = None;
            }
        }
        if images_changed || labels_changed {
            self.cached_reviewed_count = project
                .images
                .iter()
                .filter(|img| img.status == "reviewed")
                .count();
        }
        if self
            .query
            .class_id
            .is_some_and(|id| id >= project.class_names.len())
        {
            self.query.class_id = None;
        }
        if images_changed || (labels_changed && self.query.depends_on_labels()) || query_changed {
            self.cached_visible_indices = filter_image_indices(&project.images, &self.query);
            self.cached_visible_rows.clear();
            self.cached_visible_rows
                .resize(project.images.len(), HIDDEN_ROW);
            for (row, &img_i) in self.cached_visible_indices.iter().enumerate() {
                self.cached_visible_rows[img_i] = row as u32;
            }
            self.cached_query = self.query.clone();
        }
        self.cached_revision = project_revision;
        self.cached_image_set = image_set_revision;

        if !self.active_path.is_empty() && !self.cached_image_pos.contains_key(&self.active_path) {
            self.active_path = project
                .images
                .first()
                .map(|img| img.path.clone())
                .unwrap_or_default();
            self.selected_annotation_id = None;
            self.gesture = None;
        } else if self.active_path.is_empty()
            && let Some(first) = project.images.first()
        {
            self.active_path = first.path.clone();
        }
        // The list otherwise keeps the scroll position remembered from another project.
        if std::mem::take(&mut self.scroll_to_active) {
            self.scroll_to_row = self.visible_row(&self.active_path);
        }
        query_changed
    }

    pub fn sync_selected_model(&mut self, project_classes: &[String]) {
        let usable: Vec<&RegisteredModel> = self.models.iter().filter(|m| m.is_usable()).collect();
        if usable.iter().any(|m| m.run_id == self.selected_model_id) {
            return;
        }
        let matching = usable
            .iter()
            .find(|m| m.matches_classes(project_classes))
            .or_else(|| usable.first());
        self.selected_model_id = matching.map(|m| m.run_id.clone()).unwrap_or_default();
    }

    pub fn select_image(&mut self, path: String, commands: &mut Vec<LabelCommand>) {
        if self.inference_busy || path == self.active_path {
            return;
        }
        self.active_path = path.clone();
        self.selected_annotation_id = None;
        self.gesture = None;
        if !self.zoom_locked {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }
        if let Some(vis_row) = self.visible_row(&self.active_path) {
            self.scroll_to_row = Some(vis_row);
        }
        commands.push(LabelCommand::ActiveImageChanged(path));
    }

    pub fn step_image(
        &mut self,
        project: &ProjectState,
        direction: isize,
        only_todo: bool,
        commands: &mut Vec<LabelCommand>,
    ) {
        let len = self.cached_visible_indices.len();
        if len == 0 || self.inference_busy {
            return;
        }
        let start = self.visible_row(&self.active_path);
        for offset in 1..=len {
            let vis_idx = match start {
                None => {
                    if direction > 0 {
                        offset - 1
                    } else {
                        len - offset
                    }
                }
                Some(s) => {
                    let s_i = s as isize;
                    let len_i = len as isize;
                    ((s_i + direction * (offset as isize)).rem_euclid(len_i)) as usize
                }
            };
            let img_idx = self.cached_visible_indices[vis_idx];
            let cand = &project.images[img_idx];
            if !only_todo || cand.status != "reviewed" {
                if cand.path != self.active_path {
                    self.select_image(cand.path.clone(), commands);
                }
                return;
            }
        }
    }

    /// Commits annotations following FrameForge business rules:
    /// manual boxes are always saved as `reviewed`; edited AI boxes become `reviewed` while preserving
    /// AI provenance; image becomes `reviewed` automatically if it has active boxes and zero pending AI/negatives.
    pub fn commit_annotations(
        &mut self,
        image: &ProjectImage,
        class_names: &[String],
        next_raw: Vec<Annotation>,
        requested_status: Option<&str>,
        fingerprint: &str,
        commands: &mut Vec<LabelCommand>,
    ) {
        self.history
            .push(&image.path, &image.annotations, &image.status);
        let prev_by_id: HashMap<&str, &Annotation> = image
            .annotations
            .iter()
            .map(|a| (a.id.as_str(), a))
            .collect();

        let mut next: Vec<Annotation> = next_raw
            .into_iter()
            .map(|ann| match prev_by_id.get(ann.id.as_str()) {
                None => Annotation {
                    id: ann.id,
                    class_id: ann.class_id,
                    x_min: ann.x_min,
                    y_min: ann.y_min,
                    x_max: ann.x_max,
                    y_max: ann.y_max,
                    confidence: None,
                    source: "manual".to_owned(),
                    review_status: "reviewed".to_owned(),
                    source_model_id: None,
                    checkpoint_sha256: None,
                },
                Some(prev) => {
                    let changed = prev.class_id != ann.class_id
                        || (prev.x_min - ann.x_min).abs() > 1e-6
                        || (prev.y_min - ann.y_min).abs() > 1e-6
                        || (prev.x_max - ann.x_max).abs() > 1e-6
                        || (prev.y_max - ann.y_max).abs() > 1e-6;
                    let review_status = if prev.source == "manual"
                        || (changed && prev.review_status == "needs_review")
                    {
                        "reviewed".to_owned()
                    } else {
                        ann.review_status
                    };
                    Annotation {
                        id: ann.id,
                        class_id: ann.class_id,
                        x_min: ann.x_min,
                        y_min: ann.y_min,
                        x_max: ann.x_max,
                        y_max: ann.y_max,
                        confidence: prev.confidence,
                        source: prev.source.clone(),
                        review_status,
                        source_model_id: prev.source_model_id.clone(),
                        checkpoint_sha256: prev.checkpoint_sha256.clone(),
                    }
                }
            })
            .collect();

        keep_one_box_per_object(&mut next, &image.annotations, class_names);
        if let Some(selected) = &self.selected_annotation_id
            && !next
                .iter()
                .any(|a| a.id == *selected && a.review_status != "rejected")
        {
            self.selected_annotation_id = None;
        }

        let pending_ai = next
            .iter()
            .any(|a| a.source == "ai" && a.review_status == "needs_review")
            || image.has_pending_negative();
        let has_boxes = next.iter().any(|a| a.review_status != "rejected");
        let status = if pending_ai {
            "ready".to_owned()
        } else if let Some(req) = requested_status {
            req.to_owned()
        } else if has_boxes {
            "reviewed".to_owned()
        } else {
            "ready".to_owned()
        };

        self.save_states
            .insert(image.path.clone(), SaveStatus::Saving);
        commands.push(LabelCommand::SaveAnnotations {
            image_path: image.path.clone(),
            annotations: next,
            status,
            fingerprint: fingerprint.to_owned(),
        });
    }

    /// Images the batch would process, recounted only when labels or the selected model change.
    fn batch_count(
        &mut self,
        project: &ProjectState,
        checkpoint_sha256: Option<String>,
        eligible: impl Fn(&ProjectImage, Option<&str>) -> bool,
    ) -> usize {
        if let Some((revision, sha, count)) = &self.cached_batch
            && *revision == self.cached_revision
            && *sha == checkpoint_sha256
        {
            return *count;
        }
        let sha = checkpoint_sha256.as_deref();
        let count = project.images.iter().filter(|i| eligible(i, sha)).count();
        self.cached_batch = Some((self.cached_revision, checkpoint_sha256, count));
        count
    }

    pub fn visible_count(&self) -> usize {
        self.cached_visible_indices.len()
    }
}

/// One object keeps one box per class: the most confident AI box, or the box the user drew or edited
/// last. Mirrors the engine so the canvas shows at once what will be stored.
fn keep_one_box_per_object(
    next: &mut Vec<Annotation>,
    previous: &[Annotation],
    class_names: &[String],
) {
    let changed = |a: &Annotation| {
        !previous.iter().any(|p| {
            p.id == a.id
                && p.class_id == a.class_id
                && (p.x_min, p.y_min, p.x_max, p.y_max) == (a.x_min, a.y_min, a.x_max, a.y_max)
        })
    };
    let mut active: Vec<usize> = (0..next.len())
        .filter(|&i| next[i].review_status != "rejected")
        .collect();
    active.sort_by_key(|&i| changed(&next[i]));
    let boxes: Vec<ObjectBox> = active
        .iter()
        .map(|&i| ObjectBox {
            class_id: next[i].class_id as i64,
            bbox: [next[i].x_min, next[i].y_min, next[i].x_max, next[i].y_max],
            confidence: (next[i].source == "ai").then(|| next[i].confidence.unwrap_or(0.0)),
        })
        .collect();
    let mut removed = vec![false; next.len()];
    for (&i, redundant) in active.iter().zip(redundant_boxes(&boxes, class_names)) {
        if redundant && next[i].source == "ai" {
            next[i].review_status = "rejected".to_owned();
        } else {
            removed[i] = redundant;
        }
    }
    let mut removed = removed.into_iter();
    next.retain(|_| !removed.next().unwrap_or(false));
}

#[allow(clippy::too_many_arguments)]
pub fn show_label_tab(
    ui: &mut Ui,
    state: &mut LabelWorkspaceState,
    project: &ProjectState,
    project_revision: u64,
    image_set_revision: u64,
    has_saved_project: bool,
    textures: &mut ImageTextureCache,
    thumbs: &mut ThumbnailTextureCache,
    keymap: &Keymap,
    modal_open: bool,
) -> Vec<LabelCommand> {
    let mut commands = Vec::new();
    // A new filter that hides the open image opens the first image it lists.
    if state.ensure_caches(project, project_revision, image_set_revision)
        && state.visible_row(&state.active_path).is_none()
        && let Some(&first) = state.cached_visible_indices.first()
    {
        state.select_image(project.images[first].path.clone(), &mut commands);
    }
    state.sync_selected_model(&project.class_names);

    let active_img = state
        .cached_image_pos
        .get(&state.active_path)
        .and_then(|&idx| project.images.get(idx));
    let visible_idx = state.visible_row(&state.active_path);

    // Determine prev & next neighbors in filtered list for background GPU prefetch
    let mut neighbor_paths: Vec<&str> = Vec::with_capacity(2);
    if let Some(vi) = visible_idx {
        if vi + 1 < state.cached_visible_indices.len() {
            neighbor_paths.push(
                project.images[state.cached_visible_indices[vi + 1]]
                    .path
                    .as_str(),
            );
        }
        if vi > 0 {
            neighbor_paths.push(
                project.images[state.cached_visible_indices[vi - 1]]
                    .path
                    .as_str(),
            );
        }
    }

    let cached_fp = active_img
        .and_then(|img| textures.cached_fingerprint(&img.path))
        .map(str::to_owned);
    let can_edit = active_img.is_some()
        && has_saved_project
        && cached_fp.is_some()
        && !state.inference_busy
        && !state.applying_classes;

    // Handle keyboard shortcuts when tab is active and no modal or text input owns keyboard
    if !modal_open {
        handle_label_shortcuts(
            ui.ctx(),
            state,
            project,
            active_img,
            cached_fp.as_deref(),
            can_edit,
            keymap,
            &mut commands,
        );
    }

    let outer = ui.available_rect_before_wrap();
    if outer.width() < 280.0 || outer.height() < 160.0 {
        return commands;
    }
    let tools_w = 300.0;
    let card = Rect::from_min_max(
        outer.min,
        egui::pos2(outer.right() - tools_w - 8.0, outer.bottom()),
    );
    let tools_rect = Rect::from_min_max(egui::pos2(card.right() + 8.0, outer.top()), outer.max);

    // The middle card: filters on top, the image, then the listed images in a row.
    let mut list_action = None;
    let mut card_ui = ui.new_child(egui::UiBuilder::new().max_rect(card));
    let (header_rect, strip_rect, canvas_rect) = {
        let header = Rect::from_min_size(
            card.min,
            vec2(card.width(), list_header_height(card.width())),
        );
        let strip = Rect::from_min_max(egui::pos2(card.left(), card.bottom() - 88.0), card.max);
        let canvas = Rect::from_min_max(
            egui::pos2(card.left(), header.bottom()),
            egui::pos2(card.right(), strip.top()),
        );
        (header, strip, canvas)
    };
    panel_frame().show(&mut card_ui, |ui| {
        ui.set_min_size(card.size() - vec2(2.0, 2.0));
    });
    {
        let mut head = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(header_rect.shrink2(vec2(14.0, 10.0)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        if let Some(action) = show_list_header(
            &mut head,
            &project.images,
            &state.cached_visible_indices,
            &mut state.query,
            state.inference_busy,
            state.bulk_reviewing,
            state.bulk_review_message.as_deref(),
            has_saved_project && !project.images.is_empty(),
        ) {
            list_action = Some(action);
        }
        let painter = ui.painter();
        for y in [header_rect.bottom(), strip_rect.top()] {
            painter.line_segment(
                [
                    egui::pos2(card.left() + 1.0, y),
                    egui::pos2(card.right() - 1.0, y),
                ],
                Stroke::new(1.0, theme::LINE),
            );
        }
        let mut strip =
            ui.new_child(egui::UiBuilder::new().max_rect(strip_rect.shrink2(vec2(12.0, 8.0))));
        if let Some(action) = show_strip(
            &mut strip,
            &project.images,
            &state.cached_visible_indices,
            &state.active_path,
            state.inference_busy,
            thumbs,
            &mut state.scroll_to_row,
        ) {
            list_action = Some(action);
        }
    }
    if let Some(list_action) = list_action {
        match list_action {
            ImageListAction::SelectImage(path) => state.select_image(path, &mut commands),
            ImageListAction::BulkReviewVisible => {
                let visible = || {
                    state
                        .cached_visible_indices
                        .iter()
                        .map(|&i| &project.images[i])
                };
                let image_paths: Vec<String> = visible().map(|i| i.path.clone()).collect();
                let empty_count = visible()
                    .filter(|i| i.active_box_count() == 0 && i.is_todo())
                    .count();
                if !image_paths.is_empty() {
                    commands.push(LabelCommand::BulkReviewImages {
                        image_paths,
                        empty_count,
                    });
                }
            }
        }
    }

    // 3. GPU Canvas Panel
    let tex_lookup = active_img.map(|img| textures.get_or_request(&img.path, &neighbor_paths));
    let can_step = !state.inference_busy
        && !state.cached_visible_indices.is_empty()
        && !(state.cached_visible_indices.len() == 1 && visible_idx == Some(0));
    let save_status = active_img
        .and_then(|img| state.save_states.get(&img.path))
        .cloned()
        .unwrap_or(SaveStatus::Saved);

    if let Some(canvas_action) = show_canvas_panel(
        ui,
        canvas_rect,
        active_img,
        tex_lookup,
        visible_idx,
        state.cached_visible_indices.len(),
        can_step,
        can_edit,
        state.inference_busy,
        &project.class_names,
        &mut state.selected_annotation_id,
        &mut state.tool,
        &mut state.gesture,
        &mut state.zoom,
        &mut state.pan,
        &mut state.zoom_locked,
        &mut state.show_box_labels,
        &mut state.show_crosshair,
        keymap,
        state.space_held,
        &save_status,
        (
            active_img.is_some_and(|img| can_edit && state.history.can_undo(&img.path)),
            active_img.is_some_and(|img| can_edit && state.history.can_redo(&img.path)),
        ),
        state.last_draw_class_id,
    ) {
        match canvas_action {
            CanvasAction::StepImage(dir) => {
                state.step_image(project, dir, false, &mut commands);
            }
            CanvasAction::MarkReviewed => {
                if let (Some(img), Some(fp)) = (active_img, cached_fp.as_deref()) {
                    if img.status == "reviewed" {
                        toggle_reviewed(state, img, &project.class_names, fp, &mut commands);
                    } else {
                        review_and_next(state, project, img, fp, &mut commands);
                    }
                }
            }
            CanvasAction::ReviewAllSuggestions(approve) => {
                if let (Some(img), Some(fp)) = (active_img, cached_fp.as_deref()) {
                    review_all_ai_suggestions(
                        state,
                        img,
                        &project.class_names,
                        approve,
                        fp,
                        &mut commands,
                    );
                }
            }
            CanvasAction::DeleteCurrentImage => {
                if let Some(img) = active_img {
                    commands.push(delete_image_command(state, project, img, true));
                }
            }
            CanvasAction::RefreshPreview => {
                if let Some(img) = active_img {
                    textures.invalidate(&img.path);
                }
            }
            CanvasAction::RetrySave => {
                if let (Some(img), Some(fp)) = (active_img, cached_fp.as_deref()) {
                    state
                        .save_states
                        .insert(img.path.clone(), SaveStatus::Saving);
                    commands.push(LabelCommand::SaveAnnotations {
                        image_path: img.path.clone(),
                        annotations: img.annotations.clone(),
                        status: img.status.clone(),
                        fingerprint: fp.to_owned(),
                    });
                }
            }
            CanvasAction::OpenFolder => {
                commands.push(LabelCommand::OpenFolder);
            }
            CanvasAction::OpenKeymap => {
                commands.push(LabelCommand::OpenKeymap);
            }
            CanvasAction::Undo | CanvasAction::Redo => {
                let redo = matches!(canvas_action, CanvasAction::Redo);
                if let (Some(img), Some(fp)) = (active_img, cached_fp.as_deref()) {
                    step_history(state, img, fp, redo, &mut commands);
                }
            }
            CanvasAction::CommitAnnotations(next, req_status) => {
                if let (Some(img), Some(fp)) = (active_img, cached_fp.as_deref()) {
                    state.commit_annotations(
                        img,
                        &project.class_names,
                        next,
                        req_status.as_deref(),
                        fp,
                        &mut commands,
                    );
                }
            }
        }
    }

    // 4. Right Tools & AI Panel
    show_tools_panel(
        ui,
        tools_rect,
        state,
        project,
        active_img,
        cached_fp.as_deref(),
        can_edit,
        has_saved_project,
        keymap,
        &mut commands,
    );

    commands
}

#[allow(clippy::too_many_arguments)]
fn show_tools_panel(
    ui: &mut Ui,
    rect: Rect,
    state: &mut LabelWorkspaceState,
    project: &ProjectState,
    active_img: Option<&ProjectImage>,
    cached_fp: Option<&str>,
    can_edit: bool,
    has_saved_project: bool,
    keymap: &Keymap,
    commands: &mut Vec<LabelCommand>,
) {
    let mut tools_ui = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    panel_frame().show(&mut tools_ui, |ui| {
        ui.set_min_size(rect.size() - vec2(2.0, 2.0));

        ScrollArea::vertical()
            .id_salt("label_tools_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let inner_w = (ui.available_width() - 28.0).max(180.0);
                Frame::new()
                    .inner_margin(Margin::symmetric(14, 14))
                    .show(ui, |ui| {
                        ui.set_width(inner_w);
                        ui.set_max_width(inner_w);
                        ui.spacing_mut().item_spacing.y = 8.0;

                        if let Some(img) = active_img {
                            image_status_chip(ui, img);
                        }

                        // Pending negative candidate review
                        if let Some(img) = active_img {
                            let pending_negs: Vec<_> = img
                                .negative_candidates
                                .iter()
                                .filter(|c| c.review_status == "needs_review")
                                .collect();
                            if !pending_negs.is_empty() {
                                ui.separator();
                                ui.label(theme::semibold_text(
                                    "AI không thấy đối tượng nào",
                                    11.5,
                                    WARN,
                                ));
                                let confirmable =
                                    cached_fp.and_then(|fp| confirmable_empty_candidate(img, fp));
                                for cand in pending_negs {
                                    let can_confirm = can_edit
                                        && confirmable.as_ref() == Some(&cand.id)
                                        && state.reviewing_candidate_id.is_none();
                                    ui.horizontal(|ui| {
                                        if styled_button(
                                            ui,
                                            Some(icons::CHECK),
                                            "Ảnh trống",
                                            ButtonTone::Primary,
                                            can_confirm,
                                            false,
                                        )
                                        .on_hover_text(
                                            keymap.tooltip(
                                                KeyAction::MarkReviewed,
                                                "Duyệt ảnh trống",
                                            ),
                                        )
                                        .clicked()
                                        {
                                            state.reviewing_candidate_id = Some(cand.id.clone());
                                            commands.push(LabelCommand::ReviewNegativeCandidate {
                                                candidate_id: cand.id.clone(),
                                                action: "confirmed_negative".to_owned(),
                                                fingerprint: cached_fp.map(str::to_owned),
                                            });
                                        }
                                        if styled_button(
                                            ui,
                                            Some(icons::BAN),
                                            "Có đối tượng",
                                            ButtonTone::Danger,
                                            can_edit && state.reviewing_candidate_id.is_none(),
                                            false,
                                        )
                                        .clicked()
                                        {
                                            state.reviewing_candidate_id = Some(cand.id.clone());
                                            commands.push(LabelCommand::ReviewNegativeCandidate {
                                                candidate_id: cand.id.clone(),
                                                action: "rejected".to_owned(),
                                                fingerprint: None,
                                            });
                                        }
                                    });
                                }
                            }
                        }

                        // Active Boxes list
                        if let Some(img) = active_img {
                            let active_boxes: Vec<&Annotation> = img
                                .annotations
                                .iter()
                                .filter(|a| a.review_status != "rejected")
                                .collect();
                            ui.separator();
                            ui.label(theme::semibold_text(
                                format!("Box trên ảnh ({})", active_boxes.len()),
                                12.0,
                                TEXT,
                            ));
                            if active_boxes.is_empty() {
                                ui.label(
                                    egui::RichText::new("Chưa có box")
                                        .size(11.5)
                                        .color(TEXT_MUTED),
                                );
                            } else {
                                ui.spacing_mut().item_spacing.y = 3.0;
                                for ann in active_boxes {
                                    let selected = state.selected_annotation_id.as_deref()
                                        == Some(ann.id.as_str());
                                    let is_pending_ai =
                                        ann.source == "ai" && ann.review_status == "needs_review";
                                    let col = class_color(ann.class_id);
                                    let bg = if selected {
                                        BLUE_SOFT
                                    } else {
                                        Color32::from_rgb(0x20, 0x20, 0x2c)
                                    };
                                    let row_builder = egui::UiBuilder::new()
                                        .id_salt(&ann.id)
                                        .sense(Sense::click());
                                    let row = ui.scope_builder(row_builder, |ui| {
                                        Frame::new()
                                            .fill(bg)
                                            .stroke(Stroke::new(
                                                1.0,
                                                if selected { BLUE_BORDER } else { LINE_SOFT },
                                            ))
                                            .corner_radius(CornerRadius::same(5))
                                            .inner_margin(Margin::symmetric(7, 4))
                                            .show(ui, |ui| {
                                                ui.horizontal(|ui| {
                                                    ui.spacing_mut().item_spacing.x = 5.0;
                                                    let (dot_r, _) = ui.allocate_exact_size(
                                                        vec2(8.0, 8.0),
                                                        Sense::hover(),
                                                    );
                                                    ui.painter().circle_filled(
                                                        dot_r.center(),
                                                        3.8,
                                                        col,
                                                    );
                                                    let lbl_text = match ann.confidence {
                                                        Some(c) if ann.source == "ai" => format!(
                                                            "{} · {}%",
                                                            class_name_for(
                                                                &project.class_names,
                                                                ann.class_id
                                                            ),
                                                            (c * 100.0).round() as u32
                                                        ),
                                                        _ => class_name_for(
                                                            &project.class_names,
                                                            ann.class_id,
                                                        ),
                                                    };
                                                    let lbl_resp = ui.add(
                                                        egui::Label::new(theme::medium_text(
                                                            lbl_text,
                                                            11.5,
                                                            if is_pending_ai { WARN } else { TEXT },
                                                        ))
                                                        .truncate()
                                                        .sense(Sense::click()),
                                                    );
                                                    if lbl_resp.clicked() {
                                                        state.selected_annotation_id =
                                                            Some(ann.id.clone());
                                                    }
                                                    ui.with_layout(
                                                        Layout::right_to_left(Align::Center),
                                                        |ui| {
                                                            if icon_button(
                                                                ui,
                                                                icons::TRASH_2,
                                                                "Xóa box",
                                                                can_edit,
                                                            )
                                                            .clicked()
                                                                && let Some(fp) = cached_fp
                                                            {
                                                                delete_annotation(
                                                                    state,
                                                                    img,
                                                                    &project.class_names,
                                                                    &ann.id,
                                                                    fp,
                                                                    commands,
                                                                );
                                                            }
                                                            if is_pending_ai
                                                                && icon_button(
                                                                    ui,
                                                                    icons::CHECK,
                                                                    "Duyệt box này",
                                                                    can_edit,
                                                                )
                                                                .clicked()
                                                                && let Some(fp) = cached_fp
                                                            {
                                                                let next: Vec<Annotation> = img
                                                                    .annotations
                                                                    .iter()
                                                                    .map(|a| {
                                                                        if a.id == ann.id {
                                                                            let mut c = a.clone();
                                                                            c.review_status =
                                                                                "reviewed"
                                                                                    .to_owned();
                                                                            c
                                                                        } else {
                                                                            a.clone()
                                                                        }
                                                                    })
                                                                    .collect();
                                                                state.commit_annotations(
                                                                    img,
                                                                    &project.class_names,
                                                                    next,
                                                                    None,
                                                                    fp,
                                                                    commands,
                                                                );
                                                            }
                                                        },
                                                    );
                                                });
                                            });
                                    });
                                    if row.response.clicked() {
                                        state.selected_annotation_id = Some(ann.id.clone());
                                    }
                                }
                                ui.spacing_mut().item_spacing.y = 8.0;
                            }
                        }

                        ui.separator();
                        // Classes Section
                        let project_has_labels = project.has_any_labels_or_candidates();
                        let shortcuts = class_shortcuts(&project.class_names, keymap);

                        ui.horizontal(|ui| {
                            ui.label(theme::semibold_text("Lớp", 12.0, TEXT));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let btn_lbl =
                                    if project.class_names.is_empty() || project_has_labels {
                                        "Thêm lớp"
                                    } else {
                                        "Sửa lớp"
                                    };
                                if styled_button(
                                    ui,
                                    Some(icons::PLUS),
                                    btn_lbl,
                                    ButtonTone::Secondary,
                                    has_saved_project
                                        && !state.applying_classes
                                        && !state.inference_busy,
                                    false,
                                )
                                .clicked()
                                {
                                    state.class_error = None;
                                    state.class_draft = Some(if project_has_labels {
                                        String::new()
                                    } else {
                                        project.class_names.join("\n")
                                    });
                                }
                            });
                        });

                        if let Some(mut draft) = state.class_draft.take() {
                            let hint = if project_has_labels {
                                "Mỗi dòng một lớp mới"
                            } else {
                                "Mỗi dòng một lớp"
                            };
                            ui.add(
                                TextEdit::multiline(&mut draft)
                                    .desired_rows(4)
                                    .desired_width(ui.available_width())
                                    .hint_text(hint),
                            );
                            if let Some(err) = &state.class_error {
                                ui.label(egui::RichText::new(err).size(11.0).color(DANGER_TEXT));
                            }
                            let mut keep_open = true;
                            ui.horizontal(|ui| {
                                if styled_button(
                                    ui,
                                    None,
                                    "Lưu lớp",
                                    ButtonTone::Primary,
                                    !state.applying_classes,
                                    false,
                                )
                                .clicked()
                                {
                                    let raw_lines: Vec<String> = draft
                                        .lines()
                                        .map(|l| l.trim().to_owned())
                                        .filter(|l| !l.is_empty())
                                        .collect();
                                    if raw_lines.is_empty() {
                                        state.class_error =
                                            Some("Hãy nhập ít nhất một lớp.".to_owned());
                                    } else {
                                        let next = if project_has_labels {
                                            let mut v = project.class_names.clone();
                                            v.extend(raw_lines);
                                            v
                                        } else {
                                            raw_lines
                                        };
                                        let unique: HashSet<String> =
                                            next.iter().map(|s| s.to_lowercase()).collect();
                                        if next.len() > 1000
                                            || next.iter().any(|s| s.chars().count() > 200)
                                        {
                                            state.class_error = Some(
                                                "Tối đa 1000 lớp, mỗi tên không quá 200 ký tự."
                                                    .to_owned(),
                                            );
                                        } else if unique.len() != next.len() {
                                            state.class_error =
                                                Some("Có hai lớp trùng tên.".to_owned());
                                        } else {
                                            state.class_error = None;
                                            state.applying_classes = true;
                                            state.tool = Tool::Select;
                                            commands.push(LabelCommand::SetProjectClasses {
                                                class_names: next,
                                                select_model_id: None,
                                            });
                                        }
                                    }
                                }
                                if styled_button(
                                    ui,
                                    None,
                                    "Hủy",
                                    ButtonTone::Secondary,
                                    true,
                                    false,
                                )
                                .clicked()
                                {
                                    keep_open = false;
                                    state.class_error = None;
                                }
                            });
                            if keep_open {
                                state.class_draft = Some(draft);
                            }
                        } else if project.class_names.is_empty() {
                            ui.label(
                                egui::RichText::new("Chưa có lớp")
                                    .size(11.5)
                                    .color(TEXT_MUTED),
                            );
                        } else {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            for (class_id, raw_name) in project.class_names.iter().enumerate() {
                                let active_draw =
                                    matches!(state.tool, Tool::Draw(id) if id == class_id);
                                let col = class_color(class_id);
                                let badge = shortcut_badge_for_class(&shortcuts, class_id);
                                let row_w = ui.available_width();
                                let btn_w = (row_w - 30.0).max(100.0);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    let (row_rect, resp) =
                                        ui.allocate_exact_size(vec2(btn_w, 28.0), Sense::click());
                                    apply_cursor(&resp, true);
                                    let bg = if active_draw {
                                        BLUE_SOFT
                                    } else if resp.hovered() {
                                        Color32::from_rgb(0x24, 0x24, 0x30)
                                    } else {
                                        Color32::TRANSPARENT
                                    };
                                    let border = if active_draw {
                                        BLUE_BORDER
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
                                    ui.painter().circle_filled(
                                        egui::pos2(row_rect.left() + 12.0, row_rect.center().y),
                                        4.5,
                                        col,
                                    );
                                    let display = class_name_for(&project.class_names, class_id);
                                    let name_g = ui.painter().layout_no_wrap(
                                        display,
                                        egui::FontId::new(12.0, theme::font_medium()),
                                        TEXT,
                                    );
                                    ui.painter().galley(
                                        egui::pos2(
                                            row_rect.left() + 24.0,
                                            row_rect.center().y - name_g.size().y * 0.5,
                                        ),
                                        name_g,
                                        TEXT,
                                    );
                                    if !badge.is_empty() {
                                        let bg_g = ui.painter().layout_no_wrap(
                                            badge,
                                            egui::FontId::new(10.5, theme::font_medium()),
                                            TEXT_MUTED,
                                        );
                                        ui.painter().galley(
                                            egui::pos2(
                                                row_rect.right() - bg_g.size().x - 8.0,
                                                row_rect.center().y - bg_g.size().y * 0.5,
                                            ),
                                            bg_g,
                                            TEXT_MUTED,
                                        );
                                    }
                                    if resp.clicked() {
                                        state.gesture = None;
                                        state.last_draw_class_id = class_id;
                                        if matches!(state.tool, Tool::Select)
                                            && let (Some(sel_id), Some(img), Some(fp)) = (
                                                state.selected_annotation_id.clone(),
                                                active_img,
                                                cached_fp,
                                            )
                                            && can_edit
                                        {
                                            let next: Vec<Annotation> = img
                                                .annotations
                                                .iter()
                                                .map(|a| {
                                                    if a.id == sel_id {
                                                        let mut c = a.clone();
                                                        c.class_id = class_id;
                                                        c
                                                    } else {
                                                        a.clone()
                                                    }
                                                })
                                                .collect();
                                            state.commit_annotations(
                                                img,
                                                &project.class_names,
                                                next,
                                                None,
                                                fp,
                                                commands,
                                            );
                                        } else {
                                            state.selected_annotation_id = None;
                                            state.tool = Tool::Draw(class_id);
                                        }
                                    }
                                    if icon_button(
                                        ui,
                                        icons::TRASH_2,
                                        "Xóa lớp",
                                        has_saved_project
                                            && !state.applying_classes
                                            && !state.inference_busy,
                                    )
                                    .clicked()
                                    {
                                        let box_count = project
                                            .images
                                            .iter()
                                            .flat_map(|img| img.annotations.iter())
                                            .filter(|a| {
                                                a.review_status != "rejected"
                                                    && a.class_id == class_id
                                            })
                                            .count();
                                        commands.push(LabelCommand::DeleteClass {
                                            class_id,
                                            class_name: raw_name.clone(),
                                            box_count,
                                        });
                                    }
                                });
                            }
                            ui.spacing_mut().item_spacing.y = 8.0;
                        }

                        ui.separator();

                        // ModelPanel (Gợi ý AI)
                        let available_models: Vec<RegisteredModel> = state
                            .models
                            .iter()
                            .filter(|m| m.is_usable())
                            .cloned()
                            .collect();
                        let selected_usable = available_models
                            .iter()
                            .find(|m| {
                                m.run_id == state.selected_model_id
                                    && m.matches_classes(&project.class_names)
                            })
                            .cloned();

                        let batch_count = if state.resuggest_labeled {
                            project.images.len()
                        } else {
                            let sel_sha = selected_usable
                                .as_ref()
                                .and_then(|m| m.checkpoint_sha256.clone());
                            state.batch_count(project, sel_sha, |item, sel_sha| {
                                item.status != "reviewed"
                                    && !item.annotations.iter().any(|a| {
                                        a.source == "manual" || a.review_status != "rejected"
                                    })
                                    && !item
                                        .negative_candidates
                                        .iter()
                                        .any(|c| c.review_status != "rejected")
                                    && !sel_sha.is_some_and(|sha| {
                                        item.inference_attempts
                                            .iter()
                                            .any(|att| att.checkpoint_sha256 == sha)
                                    })
                            })
                        };

                        if let Some(mp_action) = show_model_panel(
                            ui,
                            &mut state.ai_panel_open,
                            &available_models,
                            &mut state.selected_model_id,
                            &project.class_names,
                            project_has_labels,
                            &mut state.confidence_percent,
                            &mut state.resuggest_labeled,
                            batch_count,
                            active_img.is_some(),
                            can_edit,
                            state.models_loading,
                            state.model_import_busy,
                            state.applying_classes,
                            state.inference_busy,
                            state.inference_cancelling,
                            state.inference_progress.as_ref(),
                            state.model_error.as_deref(),
                            state.inference_message.as_deref(),
                            state.inference_error.as_deref(),
                        ) {
                            match mp_action {
                                ModelPanelAction::ImportModel => {
                                    commands.push(LabelCommand::ImportModel);
                                }
                                ModelPanelAction::DeleteSelectedModel(run_id) => {
                                    commands.push(LabelCommand::DeleteModel(run_id));
                                }
                                ModelPanelAction::RefreshModels => {
                                    commands.push(LabelCommand::RefreshModels);
                                }
                                ModelPanelAction::AdoptModelClasses(names, run_id) => {
                                    state.applying_classes = true;
                                    commands.push(LabelCommand::SetProjectClasses {
                                        class_names: names,
                                        select_model_id: Some(run_id),
                                    });
                                }
                                ModelPanelAction::PredictCurrent => {
                                    if let (Some(img), Some(fp), Some(model)) =
                                        (active_img, cached_fp, selected_usable.as_ref())
                                        && let Some(ckpt) = model.checkpoint_path.clone()
                                    {
                                        commands.push(LabelCommand::PredictCurrent {
                                            checkpoint: ckpt,
                                            image_path: img.path.clone(),
                                            fingerprint: fp.to_owned(),
                                            confidence: (state.confidence_percent as f64) / 100.0,
                                            human_boxes: img.human_box_count(),
                                        });
                                    }
                                }
                                ModelPanelAction::StartBatch => {
                                    if let Some(model) = selected_usable.as_ref()
                                        && let Some(ckpt) = model.checkpoint_path.clone()
                                    {
                                        commands.push(LabelCommand::StartBatchInference {
                                            checkpoint: ckpt,
                                            confidence: (state.confidence_percent as f64) / 100.0,
                                            replace: state.resuggest_labeled,
                                            count: batch_count,
                                        });
                                    }
                                }
                                ModelPanelAction::CancelInference => {
                                    commands.push(LabelCommand::CancelInference);
                                }
                            }
                        }
                    });
            });
    });
}

/// One line on top of the inspector saying what is left to do on this image.
fn image_status_chip(ui: &mut Ui, img: &ProjectImage) {
    let pending = img
        .annotations
        .iter()
        .filter(|a| a.source == "ai" && a.review_status == "needs_review")
        .count();
    let (icon, text, color) = if img.has_pending_negative() {
        (
            icons::SPARKLES,
            "AI không thấy đối tượng".to_owned(),
            theme::WARN,
        )
    } else if pending > 0 {
        (
            icons::SPARKLES,
            format!("{pending} gợi ý AI chờ duyệt"),
            theme::WARN,
        )
    } else if img.status == "reviewed" {
        (icons::CIRCLE_CHECK, "Ảnh đã duyệt".to_owned(), theme::OK)
    } else if img.active_box_count() == 0 {
        (
            icons::SQUARE,
            "Chưa có box".to_owned(),
            theme::TEXT_SECONDARY,
        )
    } else {
        (icons::CHECK, "Chưa duyệt".to_owned(), theme::TEXT_SECONDARY)
    };
    Frame::new()
        .fill(Color32::from_rgba_unmultiplied(
            color.r(),
            color.g(),
            color.b(),
            20,
        ))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 70),
        ))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(theme::icon_text(icon, 15.0, color));
                ui.label(theme::medium_text(text, 13.0, color));
            });
        });
}

/// Undo or redo the last label change of the image.
fn step_history(
    state: &mut LabelWorkspaceState,
    img: &ProjectImage,
    fp: &str,
    redo: bool,
    commands: &mut Vec<LabelCommand>,
) {
    let snap = if redo {
        state
            .history
            .pop_redo(&img.path, &img.annotations, &img.status)
    } else {
        state
            .history
            .pop_undo(&img.path, &img.annotations, &img.status)
    };
    if let Some(snap) = snap {
        state
            .save_states
            .insert(img.path.clone(), SaveStatus::Saving);
        commands.push(LabelCommand::SaveAnnotations {
            image_path: img.path.clone(),
            annotations: snap.annotations,
            status: snap.status,
            fingerprint: fp.to_owned(),
        });
    }
}

fn delete_annotation(
    state: &mut LabelWorkspaceState,
    img: &ProjectImage,
    class_names: &[String],
    ann_id: &str,
    fp: &str,
    commands: &mut Vec<LabelCommand>,
) {
    let Some(target) = img.annotations.iter().find(|a| a.id == ann_id) else {
        return;
    };
    let next: Vec<Annotation> = if target.source == "ai" {
        img.annotations
            .iter()
            .map(|a| {
                if a.id == ann_id {
                    let mut c = a.clone();
                    c.review_status = "rejected".to_owned();
                    c
                } else {
                    a.clone()
                }
            })
            .collect()
    } else {
        img.annotations
            .iter()
            .filter(|a| a.id != ann_id)
            .cloned()
            .collect()
    };
    if state.selected_annotation_id.as_deref() == Some(ann_id) {
        state.selected_annotation_id = None;
    }
    state.commit_annotations(img, class_names, next, None, fp, commands);
}

fn toggle_reviewed(
    state: &mut LabelWorkspaceState,
    img: &ProjectImage,
    class_names: &[String],
    fp: &str,
    commands: &mut Vec<LabelCommand>,
) {
    if img.status == "reviewed" {
        // Unmarking reviewed puts manual boxes back to unreviewed (AGENTS.md rule).
        let next: Vec<Annotation> = img
            .annotations
            .iter()
            .map(|a| {
                if a.source == "manual" {
                    let mut c = a.clone();
                    c.review_status = "unreviewed".to_owned();
                    c
                } else {
                    a.clone()
                }
            })
            .collect();
        state.history.push(&img.path, &img.annotations, &img.status);
        state
            .save_states
            .insert(img.path.clone(), SaveStatus::Saving);
        commands.push(LabelCommand::SaveAnnotations {
            image_path: img.path.clone(),
            annotations: next,
            status: "ready".to_owned(),
            fingerprint: fp.to_owned(),
        });
    } else if !img.has_pending_ai() && !img.has_pending_negative() {
        state.commit_annotations(
            img,
            class_names,
            img.annotations.clone(),
            Some("reviewed"),
            fp,
            commands,
        );
    }
}

/// Enter and the "Duyệt ảnh" button: approve every pending AI suggestion, or confirm the pending
/// empty image, mark the image reviewed and move on to the next unfinished one.
fn review_and_next(
    state: &mut LabelWorkspaceState,
    project: &ProjectState,
    img: &ProjectImage,
    fp: &str,
    commands: &mut Vec<LabelCommand>,
) {
    if img.has_pending_negative() {
        if state.reviewing_candidate_id.is_none()
            && let Some(cid) = confirmable_empty_candidate(img, fp)
        {
            state.reviewing_candidate_id = Some(cid.clone());
            commands.push(LabelCommand::ReviewNegativeCandidate {
                candidate_id: cid,
                action: "confirmed_negative".to_owned(),
                fingerprint: Some(fp.to_owned()),
            });
            state.step_image(project, 1, true, commands);
        }
        return;
    }
    let next: Vec<Annotation> = img
        .annotations
        .iter()
        .map(|a| {
            if a.source == "ai" && a.review_status == "needs_review" {
                let mut c = a.clone();
                c.review_status = "reviewed".to_owned();
                c
            } else {
                a.clone()
            }
        })
        .collect();
    state.commit_annotations(
        img,
        &project.class_names,
        next,
        Some("reviewed"),
        fp,
        commands,
    );
    state.step_image(project, 1, true, commands);
}

fn review_all_ai_suggestions(
    state: &mut LabelWorkspaceState,
    img: &ProjectImage,
    class_names: &[String],
    approve: bool,
    fp: &str,
    commands: &mut Vec<LabelCommand>,
) {
    let target_status = if approve { "reviewed" } else { "rejected" };
    let next: Vec<Annotation> = img
        .annotations
        .iter()
        .map(|a| {
            if a.source == "ai" && a.review_status == "needs_review" {
                let mut c = a.clone();
                c.review_status = target_status.to_owned();
                c
            } else {
                a.clone()
            }
        })
        .collect();
    state.commit_annotations(img, class_names, next, None, fp, commands);
}

/// The only pending empty-image candidate, when the loaded preview is still the image it was made from.
fn confirmable_empty_candidate(img: &ProjectImage, fp: &str) -> Option<String> {
    let mut pending = img
        .negative_candidates
        .iter()
        .filter(|c| c.review_status == "needs_review");
    let candidate = pending.next()?;
    (pending.next().is_none() && candidate.image_fingerprint == fp && img.active_box_count() == 0)
        .then(|| candidate.id.clone())
}

fn find_next_after_delete(
    state: &LabelWorkspaceState,
    project: &ProjectState,
    deleting_path: &str,
) -> Option<String> {
    if !state.cached_visible_indices.is_empty()
        && let Some(vi) = state.visible_row(deleting_path)
    {
        if vi + 1 < state.cached_visible_indices.len() {
            return Some(
                project.images[state.cached_visible_indices[vi + 1]]
                    .path
                    .clone(),
            );
        }
        if vi > 0 {
            return Some(
                project.images[state.cached_visible_indices[vi - 1]]
                    .path
                    .clone(),
            );
        }
    }
    if let Some(&idx) = state.cached_image_pos.get(deleting_path) {
        if idx + 1 < project.images.len() {
            return Some(project.images[idx + 1].path.clone());
        }
        if idx > 0 {
            return Some(project.images[idx - 1].path.clone());
        }
    }
    None
}

fn delete_image_command(
    state: &LabelWorkspaceState,
    project: &ProjectState,
    img: &ProjectImage,
    confirm: bool,
) -> LabelCommand {
    LabelCommand::DeleteImage {
        image_path: img.path.clone(),
        box_count: img.active_box_count(),
        next_path: find_next_after_delete(state, project, &img.path),
        confirm,
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_label_shortcuts(
    ctx: &egui::Context,
    state: &mut LabelWorkspaceState,
    project: &ProjectState,
    active_img: Option<&ProjectImage>,
    cached_fp: Option<&str>,
    can_edit: bool,
    keymap: &Keymap,
    commands: &mut Vec<LabelCommand>,
) {
    let typing = ctx.egui_wants_keyboard_input();
    state.space_held = !typing && ctx.input(|i| keymap.get(KeyAction::PanHold).is_down(i));
    if typing {
        return;
    }

    let (
        cmd_ctrl,
        shift,
        alt,
        pressed_esc,
        pressed_review,
        pressed_del,
        fresh_del,
        pressed_backspace,
        pressed_prev,
        pressed_next,
        pressed_todo,
        pressed_select,
        pressed_draw,
        pressed_labels,
        pressed_undo,
        pressed_redo,
        pressed_zoom_in,
        pressed_zoom_out,
        pressed_zoom_reset,
        pressed_question,
        arrow_dir,
        typed_chars,
    ) = ctx.input(|i| {
        let mut chars = Vec::new();
        let mut q = false;
        for ev in &i.events {
            if let egui::Event::Text(t) = ev {
                if t.contains('?') {
                    q = true;
                }
                for ch in t.chars() {
                    if let Some(lo) = ch.to_lowercase().next() {
                        chars.push(lo);
                    }
                }
            }
        }
        let dir = if !i.modifiers.command {
            if i.key_pressed(Key::ArrowLeft) {
                Some((-1.0, 0.0))
            } else if i.key_pressed(Key::ArrowRight) {
                Some((1.0, 0.0))
            } else if i.key_pressed(Key::ArrowUp) {
                Some((0.0, -1.0))
            } else if i.key_pressed(Key::ArrowDown) {
                Some((0.0, 1.0))
            } else {
                None
            }
        } else {
            None
        };
        let fallback_pgup = i.modifiers.is_none()
            && i.key_pressed(Key::PageUp)
            && !keymap.is_bound(KeyBinding::key(Key::PageUp));
        let fallback_pgdn = i.modifiers.is_none()
            && i.key_pressed(Key::PageDown)
            && !keymap.is_bound(KeyBinding::key(Key::PageDown));
        let fallback_backspace = i.modifiers.is_none()
            && i.key_pressed(Key::Backspace)
            && !keymap.is_bound(KeyBinding::key(Key::Backspace));
        let fallback_redo = i.modifiers.command
            && i.modifiers.shift
            && !i.modifiers.alt
            && i.key_pressed(Key::Z)
            && !keymap.is_bound(KeyBinding::new(Key::Z, true, true, false));
        (
            i.modifiers.command,
            i.modifiers.shift,
            i.modifiers.alt,
            i.key_pressed(Key::Escape),
            keymap.get(KeyAction::MarkReviewed).pressed(i),
            keymap.get(KeyAction::DeleteSelected).pressed(i),
            keymap.get(KeyAction::DeleteSelected).pressed_no_repeat(i),
            fallback_backspace,
            keymap.get(KeyAction::PrevImage).pressed(i) || fallback_pgup,
            keymap.get(KeyAction::NextImage).pressed(i) || fallback_pgdn,
            keymap.get(KeyAction::NextTodo).pressed(i),
            keymap.get(KeyAction::ToolSelect).pressed(i),
            keymap.get(KeyAction::ToolDraw).pressed(i),
            keymap.get(KeyAction::ToggleBoxLabels).pressed(i),
            keymap.get(KeyAction::Undo).pressed(i),
            keymap.get(KeyAction::Redo).pressed(i) || fallback_redo,
            keymap.get(KeyAction::ZoomIn).pressed(i),
            keymap.get(KeyAction::ZoomOut).pressed(i),
            keymap.get(KeyAction::ZoomReset).pressed(i),
            q,
            dir,
            chars,
        )
    });

    // A key that leaves the box being dragged saves it first; only Escape gives it up.
    let class_key = !cmd_ctrl
        && !alt
        && typed_chars
            .iter()
            .any(|ch| class_shortcuts(&project.class_names, keymap).contains_key(ch));
    let mut edited = None;
    if (pressed_review
        || pressed_prev
        || pressed_next
        || pressed_todo
        || pressed_select
        || pressed_draw
        || pressed_undo
        || pressed_redo
        || arrow_dir.is_some()
        || class_key)
        && can_edit
        && let (Some(img), Some(fp)) = (active_img, cached_fp)
        && let Some(done) = state
            .gesture
            .take_if(|g| !matches!(g, canvas::Gesture::Pan { .. }))
    {
        let result = canvas::finish_gesture(done, img);
        if let Some(select) = result.select {
            state.selected_annotation_id = select;
        }
        if let Some(next) = result.annotations {
            state.commit_annotations(img, &project.class_names, next, None, fp, commands);
            if let Some(LabelCommand::SaveAnnotations {
                annotations,
                status,
                ..
            }) = commands.last()
            {
                edited = Some(ProjectImage {
                    annotations: annotations.clone(),
                    status: status.clone(),
                    ..img.clone()
                });
            }
        }
    }
    let active_img = edited.as_ref().or(active_img);

    // Undo / Redo
    if pressed_undo {
        if let (Some(img), Some(fp)) = (active_img, cached_fp)
            && can_edit
            && let Some(snap) = state
                .history
                .pop_undo(&img.path, &img.annotations, &img.status)
        {
            state.gesture = None;
            state
                .save_states
                .insert(img.path.clone(), SaveStatus::Saving);
            commands.push(LabelCommand::SaveAnnotations {
                image_path: img.path.clone(),
                annotations: snap.annotations,
                status: snap.status,
                fingerprint: fp.to_owned(),
            });
        }
        return;
    }
    if pressed_redo {
        if let (Some(img), Some(fp)) = (active_img, cached_fp)
            && can_edit
            && let Some(snap) = state
                .history
                .pop_redo(&img.path, &img.annotations, &img.status)
        {
            state.gesture = None;
            state
                .save_states
                .insert(img.path.clone(), SaveStatus::Saving);
            commands.push(LabelCommand::SaveAnnotations {
                image_path: img.path.clone(),
                annotations: snap.annotations,
                status: snap.status,
                fingerprint: fp.to_owned(),
            });
        }
        return;
    }

    if (pressed_del || pressed_backspace) && state.gesture.is_some() {
        return;
    }

    if pressed_esc {
        if state.gesture.is_some() {
            state.gesture = None;
        } else {
            state.selected_annotation_id = None;
            state.tool = Tool::Select;
        }
        return;
    }

    if pressed_question && !cmd_ctrl && !alt {
        commands.push(LabelCommand::OpenKeymap);
        return;
    }

    if pressed_del || pressed_backspace {
        let Some(img) = active_img else {
            return;
        };
        let selected = state.selected_annotation_id.clone().filter(|id| {
            img.annotations
                .iter()
                .any(|a| a.id == *id && a.review_status != "rejected")
        });
        if let Some(sel_id) = selected {
            if let Some(fp) = cached_fp
                && can_edit
            {
                delete_annotation(state, img, &project.class_names, &sel_id, fp, commands);
                state.last_box_delete = Some(Instant::now());
            }
        } else if fresh_del
            && !state.inference_busy
            && !state.applying_classes
            && !state.bulk_reviewing
            && state.gesture.is_none()
            && state
                .last_box_delete
                .is_none_or(|t| t.elapsed() > BOX_DELETE_GUARD)
        {
            commands.push(delete_image_command(state, project, img, false));
        }
        return;
    }

    // Arrow nudge / resize on selected box
    if let Some((dx, dy)) = arrow_dir
        && can_edit
        && let (Some(sel_id), Some(img), Some(fp)) = (
            state.selected_annotation_id.as_deref(),
            active_img,
            cached_fp,
        )
        && let Some(target) = img
            .annotations
            .iter()
            .find(|a| a.id == sel_id && a.review_status != "rejected")
    {
        let step = if shift { 10.0 } else { 1.0 };
        let updated = if alt {
            if dx != 0.0 {
                resize_box(
                    target,
                    ResizeHandle::E,
                    Point {
                        x: target.x_max + dx * step,
                        y: target.y_max,
                    },
                    img.width as f64,
                    img.height as f64,
                )
            } else {
                resize_box(
                    target,
                    ResizeHandle::S,
                    Point {
                        x: target.x_max,
                        y: target.y_max + dy * step,
                    },
                    img.width as f64,
                    img.height as f64,
                )
            }
        } else {
            move_box(
                target,
                Point { x: 0.0, y: 0.0 },
                Point {
                    x: dx * step,
                    y: dy * step,
                },
                img.width as f64,
                img.height as f64,
            )
        };
        if updated != *target {
            let next: Vec<Annotation> = img
                .annotations
                .iter()
                .map(|a| {
                    if a.id == updated.id {
                        updated.clone()
                    } else {
                        a.clone()
                    }
                })
                .collect();
            state.commit_annotations(img, &project.class_names, next, None, fp, commands);
        }
        return;
    }

    if pressed_review {
        if let (Some(img), Some(fp)) = (active_img, cached_fp)
            && can_edit
        {
            review_and_next(state, project, img, fp, commands);
        }
        return;
    }

    if pressed_prev {
        state.step_image(project, -1, false, commands);
        return;
    }
    if pressed_next {
        state.step_image(project, 1, false, commands);
        return;
    }
    if pressed_todo {
        state.step_image(project, 1, true, commands);
        return;
    }
    if pressed_select {
        state.gesture = None;
        state.tool = Tool::Select;
        return;
    }
    if pressed_draw {
        if !project.class_names.is_empty() {
            state.gesture = None;
            state.selected_annotation_id = None;
            let cid = state.last_draw_class_id.min(project.class_names.len() - 1);
            state.tool = Tool::Draw(cid);
        }
        return;
    }
    if pressed_labels {
        state.show_box_labels = !state.show_box_labels;
        return;
    }
    if pressed_zoom_in {
        state.zoom = (state.zoom * ZOOM_STEP).clamp(MIN_ZOOM, MAX_ZOOM);
        return;
    }
    if pressed_zoom_out {
        state.zoom = (state.zoom / ZOOM_STEP).clamp(MIN_ZOOM, MAX_ZOOM);
        return;
    }
    if pressed_zoom_reset {
        state.zoom = 1.0;
        state.pan = Vec2::ZERO;
        return;
    }

    // Class shortcuts (1-9 & unique first letter):
    // In Select mode with a box selected, reassign its class; otherwise switch drawing class cleanly.
    if !cmd_ctrl && !alt && !typed_chars.is_empty() && !project.class_names.is_empty() {
        let map = class_shortcuts(&project.class_names, keymap);
        for ch in typed_chars {
            if let Some(&class_id) = map.get(&ch) {
                state.gesture = None;
                state.last_draw_class_id = class_id;
                if matches!(state.tool, Tool::Select)
                    && let (Some(sel_id), Some(img), Some(fp)) =
                        (state.selected_annotation_id.clone(), active_img, cached_fp)
                    && can_edit
                {
                    let next: Vec<Annotation> = img
                        .annotations
                        .iter()
                        .map(|a| {
                            if a.id == sel_id {
                                let mut c = a.clone();
                                c.class_id = class_id;
                                c
                            } else {
                                a.clone()
                            }
                        })
                        .collect();
                    state.commit_annotations(img, &project.class_names, next, None, fp, commands);
                } else {
                    state.selected_annotation_id = None;
                    state.tool = Tool::Draw(class_id);
                }
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxed(id: &str, class_id: usize, b: [f64; 4], confidence: Option<f64>) -> Annotation {
        Annotation {
            id: id.to_owned(),
            class_id,
            x_min: b[0],
            y_min: b[1],
            x_max: b[2],
            y_max: b[3],
            confidence,
            source: if confidence.is_some() { "ai" } else { "manual" }.to_owned(),
            review_status: if confidence.is_some() {
                "needs_review"
            } else {
                "reviewed"
            }
            .to_owned(),
            source_model_id: None,
            checkpoint_sha256: None,
        }
    }

    fn ids(list: &[Annotation]) -> Vec<&str> {
        list.iter()
            .filter(|a| a.review_status != "rejected")
            .map(|a| a.id.as_str())
            .collect()
    }

    #[test]
    fn the_box_edited_last_replaces_the_one_under_it() {
        let classes = ["head".to_owned(), "body".to_owned()];
        let previous = vec![
            boxed("a", 0, [10.0, 10.0, 30.0, 30.0], None),
            boxed("b", 0, [100.0, 10.0, 120.0, 30.0], None),
        ];
        // "a" is dragged onto "b": the user means this position, although "b" is later in the list.
        let mut next = previous.clone();
        next[0] = boxed("a", 0, [101.0, 11.0, 121.0, 31.0], None);
        keep_one_box_per_object(&mut next, &previous, &classes);
        assert_eq!(ids(&next), ["a"]);

        let mut next = previous.clone();
        next.push(boxed("ai", 0, [11.0, 10.0, 31.0, 30.0], Some(0.9)));
        keep_one_box_per_object(&mut next, &previous, &classes);
        assert_eq!(ids(&next), ["a", "b"]);
        assert_eq!(next[2].review_status, "rejected");
    }

    fn press_delete(
        ctx: &egui::Context,
        state: &mut LabelWorkspaceState,
        project: &ProjectState,
        pressed: bool,
    ) -> Vec<LabelCommand> {
        let mut commands = Vec::new();
        let img = project.images.iter().find(|i| i.path == state.active_path);
        let input = egui::RawInput {
            events: vec![egui::Event::Key {
                key: Key::Delete,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        let mut ran = false;
        let mut output = ctx.run_ui(input, |ui| {
            if !std::mem::replace(&mut ran, true) {
                handle_label_shortcuts(
                    ui.ctx(),
                    state,
                    project,
                    img,
                    Some("fp"),
                    true,
                    &Keymap::default(),
                    &mut commands,
                );
            }
        });
        output.textures_delta.clear();
        commands
    }

    #[test]
    fn delete_removes_the_selected_box_and_otherwise_the_image() {
        let mut project = ProjectState {
            class_names: vec!["head".to_owned()],
            ..Default::default()
        };
        project.images = ["a.png", "b.png"]
            .iter()
            .map(|path| {
                serde_json::from_value(
                    serde_json::json!({ "path": path, "width": 100, "height": 100 }),
                )
                .unwrap()
            })
            .collect();
        project.images[0].annotations = vec![boxed("x", 0, [10.0, 10.0, 30.0, 30.0], None)];
        let ctx = egui::Context::default();
        let mut state = LabelWorkspaceState {
            active_path: "a.png".to_owned(),
            selected_annotation_id: Some("x".to_owned()),
            ..Default::default()
        };
        state.ensure_caches(&project, 1, 1);

        let commands = press_delete(&ctx, &mut state, &project, true);
        assert!(matches!(
            &commands[..],
            [LabelCommand::SaveAnnotations { .. }]
        ));
        press_delete(&ctx, &mut state, &project, false);

        // Pressed again right after the box went away.
        assert!(press_delete(&ctx, &mut state, &project, true).is_empty());
        press_delete(&ctx, &mut state, &project, false);

        state.last_box_delete = None;
        let commands = press_delete(&ctx, &mut state, &project, true);
        assert!(matches!(
            &commands[..],
            [LabelCommand::DeleteImage { image_path, next_path: Some(next), confirm: false, .. }]
                if image_path == "a.png" && next == "b.png"
        ));

        // Holding the key down must not delete one image after another.
        assert!(press_delete(&ctx, &mut state, &project, true).is_empty());
    }

    /// The label tab driven by real pointer and key events, without a window.
    struct Bench {
        ctx: egui::Context,
        state: LabelWorkspaceState,
        project: ProjectState,
        textures: ImageTextureCache,
        thumbs: ThumbnailTextureCache,
        keymap: Keymap,
        revision: u64,
        saves: usize,
        deleted_images: usize,
        texts: Vec<(String, egui::Pos2)>,
        _dir: tempfile::TempDir,
    }

    impl Bench {
        fn new() -> Self {
            let dir = tempfile::TempDir::new().unwrap();
            let file = dir.path().join("a.png");
            image::RgbImage::new(200, 200).save(&file).unwrap();
            let path = file.to_string_lossy().into_owned();
            let mut project = ProjectState {
                class_names: vec!["body".to_owned(), "head".to_owned()],
                ..Default::default()
            };
            for p in [path.clone(), "other.png".to_owned()] {
                project.images.push(
                    serde_json::from_value(
                        serde_json::json!({ "path": p, "width": 200, "height": 200 }),
                    )
                    .unwrap(),
                );
            }
            let ctx = egui::Context::default();
            theme::install_fonts_and_theme(&ctx);
            let mut bench = Self {
                ctx,
                state: LabelWorkspaceState {
                    active_path: path.clone(),
                    ..Default::default()
                },
                project,
                textures: ImageTextureCache::new(std::sync::Arc::new(|| {})),
                thumbs: ThumbnailTextureCache::new(std::sync::Arc::new(|| {})),
                keymap: Keymap::default(),
                revision: 1,
                saves: 0,
                deleted_images: 0,
                texts: Vec::new(),
                _dir: dir,
            };
            let started = Instant::now();
            while bench.textures.cached_fingerprint(&path).is_none() {
                assert!(started.elapsed() < Duration::from_secs(10));
                std::thread::sleep(Duration::from_millis(2));
                bench.frame(Vec::new());
            }
            bench.frame(Vec::new());
            bench
        }

        fn frame(&mut self, events: Vec<egui::Event>) {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(1400.0, 900.0))),
                events,
                ..Default::default()
            };
            let mut commands = Vec::new();
            let mut ran = false;
            let Self {
                ctx,
                state,
                project,
                textures,
                thumbs,
                keymap,
                revision,
                ..
            } = self;
            let mut output = ctx.run_ui(input, |ui| {
                textures.poll(ui.ctx(), Some(&state.active_path));
                if !std::mem::replace(&mut ran, true) {
                    commands = show_label_tab(
                        ui, state, project, *revision, 1, true, textures, thumbs, keymap, false,
                    );
                }
            });
            output.textures_delta.clear();
            self.texts.clear();
            for clipped in &output.shapes {
                if let egui::Shape::Text(t) = &clipped.shape {
                    self.texts.push((t.galley.text().to_owned(), t.pos));
                }
            }
            for command in commands {
                match command {
                    LabelCommand::SaveAnnotations {
                        image_path,
                        annotations,
                        status,
                        ..
                    } => {
                        let image = self
                            .project
                            .images
                            .iter_mut()
                            .find(|i| i.path == image_path)
                            .unwrap();
                        image.annotations = annotations;
                        image.status = status;
                        self.saves += 1;
                        self.revision += 1;
                    }
                    LabelCommand::DeleteImage { .. } => self.deleted_images += 1,
                    _ => {}
                }
            }
        }

        fn button(&mut self, button: egui::PointerButton, at: (f32, f32), pressed: bool) {
            self.frame(vec![egui::Event::PointerButton {
                pos: egui::pos2(at.0, at.1),
                button,
                pressed,
                modifiers: egui::Modifiers::NONE,
            }]);
        }

        fn move_to(&mut self, at: (f32, f32)) {
            self.frame(vec![egui::Event::PointerMoved(egui::pos2(at.0, at.1))]);
        }

        fn start_drag(&mut self, from: (f32, f32), to: (f32, f32)) {
            self.move_to(from);
            self.button(egui::PointerButton::Primary, from, true);
            self.move_to(to);
        }

        fn drag(&mut self, from: (f32, f32), to: (f32, f32)) {
            self.start_drag(from, to);
            self.button(egui::PointerButton::Primary, to, false);
        }

        fn key(&mut self, key: Key, text: Option<&str>) {
            for pressed in [true, false] {
                let mut events = vec![egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }];
                if pressed {
                    events.extend(text.map(|t| egui::Event::Text(t.to_owned())));
                }
                self.frame(events);
            }
        }

        fn boxes(&self) -> &[Annotation] {
            &self.project.images[0].annotations
        }
    }

    #[test]
    fn a_drawn_box_can_be_moved_and_deleted_without_leaving_the_draw_tool() {
        let mut b = Bench::new();
        b.key(Key::Num1, Some("1"));
        assert_eq!(b.state.tool, Tool::Draw(0));

        b.drag((500.0, 350.0), (620.0, 500.0));
        assert_eq!((b.boxes().len(), b.saves), (1, 1));
        let drawn = b.boxes()[0].clone();
        assert_eq!(b.state.selected_annotation_id.as_ref(), Some(&drawn.id));

        b.drag((560.0, 420.0), (600.0, 420.0));
        assert_eq!((b.boxes().len(), b.saves), (1, 2));
        let moved = b.boxes()[0].clone();
        assert_eq!(moved.id, drawn.id);
        assert!(moved.x_min > drawn.x_min);
        assert!((moved.x_max - moved.x_min - drawn.x_max + drawn.x_min).abs() < 1e-6);
        assert_eq!((moved.y_min, moved.y_max), (drawn.y_min, drawn.y_max));

        // Outside the selected box a new one is drawn.
        b.drag((700.0, 350.0), (760.0, 450.0));
        assert_eq!(b.boxes().len(), 2);

        // Another class starts inside the first box instead of moving it.
        b.key(Key::Num2, Some("2"));
        assert_eq!(b.state.selected_annotation_id, None);
        b.drag((590.0, 360.0), (620.0, 390.0));
        assert_eq!(b.boxes().len(), 3);
        assert_eq!(b.boxes()[2].class_id, 1);
        assert_eq!(b.boxes()[0], moved);

        // The small box still moves when grabbed in its middle.
        let small = b.boxes()[2].clone();
        b.drag((605.0, 375.0), (625.0, 385.0));
        assert_eq!(b.boxes().len(), 3);
        assert!(b.boxes()[2].x_min > small.x_min && b.boxes()[2].y_max > small.y_max);

        b.key(Key::Delete, None);
        assert_eq!((b.boxes().len(), b.deleted_images), (2, 0));

        // A click selects a box again, and Delete then removes that box.
        b.drag((660.0, 480.0), (660.0, 480.0));
        assert_eq!(b.state.selected_annotation_id.as_ref(), Some(&moved.id));
        b.key(Key::Delete, None);
        assert_eq!((b.boxes().len(), b.deleted_images), (1, 0));

        // The whole row in the box list selects, not only its text.
        b.state.last_box_delete = None;
        let (_, row) = b
            .texts
            .iter()
            // The box list comes before the class list in the inspector.
            .filter(|(text, at)| text == "Body" && at.x > 1080.0)
            .min_by(|x, y| x.1.y.total_cmp(&y.1.y))
            .cloned()
            .unwrap();
        b.drag((row.x + 90.0, row.y + 6.0), (row.x + 90.0, row.y + 6.0));
        assert!(b.state.selected_annotation_id.is_some());
        b.key(Key::Delete, None);
        assert_eq!((b.boxes().len(), b.deleted_images), (0, 0));

        b.state.last_box_delete = None;
        b.key(Key::Delete, None);
        assert_eq!((b.boxes().len(), b.deleted_images), (0, 1));
    }

    #[test]
    fn a_box_being_drawn_survives_keys_and_other_mouse_buttons() {
        let mut b = Bench::new();
        b.key(Key::Num1, Some("1"));

        // The class key for the next box is pressed before the mouse button is released.
        b.start_drag((500.0, 350.0), (560.0, 450.0));
        b.key(Key::Num2, Some("2"));
        assert_eq!((b.boxes().len(), b.saves), (1, 1));
        assert_eq!(b.state.tool, Tool::Draw(1));
        b.button(egui::PointerButton::Primary, (560.0, 450.0), false);
        assert_eq!((b.boxes().len(), b.saves), (1, 1));

        // A right click halfway neither drops nor ends the box.
        b.start_drag((650.0, 350.0), (680.0, 400.0));
        b.button(egui::PointerButton::Secondary, (680.0, 400.0), true);
        b.button(egui::PointerButton::Secondary, (680.0, 400.0), false);
        assert_eq!(b.boxes().len(), 1);
        b.move_to((720.0, 450.0));
        b.button(egui::PointerButton::Primary, (720.0, 450.0), false);
        assert_eq!((b.boxes().len(), b.saves), (2, 2));

        // Escape is the only key that gives the box up.
        b.start_drag((500.0, 600.0), (560.0, 650.0));
        b.key(Key::Escape, None);
        b.button(egui::PointerButton::Primary, (560.0, 650.0), false);
        assert_eq!((b.boxes().len(), b.saves), (2, 2));

        // Moving to the next image saves the box first.
        b.start_drag((500.0, 600.0), (560.0, 650.0));
        b.key(Key::D, Some("d"));
        assert_eq!((b.boxes().len(), b.saves), (3, 3));
        assert_eq!(b.state.active_path, "other.png");
    }

    #[test]
    fn approving_suggestions_keeps_the_most_confident_one() {
        let classes = ["head".to_owned(), "body".to_owned()];
        let previous = vec![
            boxed("low", 0, [10.0, 10.0, 30.0, 30.0], Some(0.4)),
            boxed("high", 0, [12.0, 10.0, 32.0, 30.0], Some(0.8)),
        ];
        let mut next = previous.clone();
        keep_one_box_per_object(&mut next, &previous, &classes);
        assert_eq!(ids(&next), ["high"]);
    }

    #[test]
    fn a_filter_that_hides_the_open_image_opens_the_first_one_it_lists() {
        let mut b = Bench::new();
        b.project.images[1].status = "reviewed".to_owned();
        b.state.query = ImageQuery::status(crate::ui::label::filters::ImageFilter::Reviewed);
        b.frame(Vec::new());
        assert_eq!(b.state.active_path, "other.png");

        // Reviewing does not move the open image just because it left the list.
        b.project.images[1].status = "ready".to_owned();
        b.revision += 1;
        b.frame(Vec::new());
        assert_eq!(b.state.active_path, "other.png");
    }

    #[test]
    fn remapped_next_image_key_steps_image_and_frees_old_key() {
        let mut b = Bench::new();
        let first = b.state.active_path.clone();
        b.keymap.set(KeyAction::NextImage, KeyBinding::key(Key::E));

        // Old key D no longer steps to the next image.
        b.key(Key::D, Some("d"));
        assert_eq!(b.state.active_path, first);

        // New key E steps to the next image.
        b.key(Key::E, Some("e"));
        assert_eq!(b.state.active_path, "other.png");
    }
}
