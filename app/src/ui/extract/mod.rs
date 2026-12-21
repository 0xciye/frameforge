pub mod grid;
pub mod options;

use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, Instant};

use egui::{
    Align, Align2, Color32, ComboBox, CornerRadius, DragValue, Frame, Id, Key, Layout, Margin,
    Rect, ScrollArea, Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};

use crate::icons;
use crate::state::project::{
    MediaSource, ProjectImage, ProjectState, default_frames_dir, format_vi_count, is_inside,
    telling_name,
};
use crate::textures::{PreviewTextureLoader, ThumbnailTextureCache};
use crate::theme::{
    self, BLUE_BORDER, BLUE_ICON, BLUE_SOFT, CROP_ORANGE, DANGER_TEXT, LINE_SOFT, OK, PANEL_INSET,
    SPLITTER_SIZE, TEXT, TEXT_MUTED, TEXT_SECONDARY, WARN,
};
use crate::ui::extract::grid::{
    format_bytes, format_time, grid_crop_rects, shorten_middle_path, shorten_middle_text,
};
use crate::ui::extract::options::{ExtractionOptions, ExtractionProgress, UHD_HEIGHT, UHD_WIDTH};
use crate::ui::label::model_panel::RegisteredModel;
use crate::ui::widgets::{
    ButtonTone, apply_cursor, chip, crop_preview_box, empty_state, horizontal_splitter,
    icon_button, panel_frame, panel_heading, progress_bar, styled_button, styled_slider,
    toggle_switch, vertical_splitter,
};

/// Imported models the object filter can use.
pub struct FilterModels<'a> {
    pub models: &'a [RegisteredModel],
    pub importing: bool,
    pub error: Option<&'a str>,
}

pub enum ExtractCommand {
    ImportModel,
    AddMediaFiles,
    AddMediaFolder,
    RemoveSource(String),
    ChooseOutputDir,
    OpenOutputDir(String),
    StartExtraction {
        source_paths: Vec<String>,
        output_dir: Option<String>,
        options: ExtractionOptions,
    },
    CancelExtraction,
    OptionsChanged(ExtractionOptions),
    OpenImageInLabel(String),
}

pub struct ExtractWorkspaceState {
    /// Video whose cut images the bottom strip shows; `None` shows pictures added by hand.
    pub gallery_video: Option<String>,
    pub media_search: String,
    pub source_width: f32,
    pub settings_width: f32,
    pub gallery_height: f32,

    pub options: ExtractionOptions,
    pub selected_paths: HashSet<String>,
    pub active_source_path: Option<String>,
    pub frame_index: u64,
    pub playing: bool,
    pub last_play_tick: Instant,

    pub output_directory: String,
    pub extracting: bool,
    pub progress: Option<ExtractionProgress>,
    pub last_requested_preview: Option<(String, u64)>,
    pub preview_debounce_due: Option<Instant>,
}

impl Default for ExtractWorkspaceState {
    fn default() -> Self {
        Self {
            gallery_video: None,
            media_search: String::new(),
            source_width: 236.0,
            settings_width: 316.0,
            gallery_height: 174.0,
            options: ExtractionOptions::default(),
            selected_paths: HashSet::new(),
            active_source_path: None,
            frame_index: 0,
            playing: false,
            last_play_tick: Instant::now(),
            output_directory: String::new(),
            extracting: false,
            progress: None,
            last_requested_preview: None,
            preview_debounce_due: None,
        }
    }
}

impl ExtractWorkspaceState {
    /// Images of the folder are already the dataset: only videos and media from elsewhere start selected.
    pub fn sync_from_project(&mut self, project: &ProjectState, folder: &str) {
        self.options = ExtractionOptions::from_project_settings(&project.settings);
        self.selected_paths = project
            .sources
            .iter()
            .filter(|s| s.kind == "video" || !is_inside(folder, &s.path))
            .map(|s| s.path.clone())
            .collect();
        let video = project.sources.iter().find(|s| s.kind == "video");
        self.active_source_path = video.or(project.sources.first()).map(|s| s.path.clone());
        self.gallery_video = video.map(|v| v.path.clone());
        self.media_search.clear();
        self.frame_index = 0;
        self.playing = false;
        self.last_requested_preview = None;
        self.preview_debounce_due = None;
    }

    pub fn default_output_dir(&self, folder: Option<&str>) -> Option<String> {
        if !self.output_directory.trim().is_empty() {
            return Some(self.output_directory.clone());
        }
        folder.map(default_frames_dir)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn show_extract_tab(
    ui: &mut Ui,
    state: &mut ExtractWorkspaceState,
    project: &ProjectState,
    folder: Option<&str>,
    engine_ready: bool,
    filter_models: &FilterModels<'_>,
    preview_loader: &mut PreviewTextureLoader,
    thumbs: &mut ThumbnailTextureCache,
    modal_open: bool,
) -> Vec<ExtractCommand> {
    let mut commands = Vec::new();

    // Ensure active_source_path stays valid
    if let Some(ref cur) = state.active_source_path {
        if !project.sources.iter().any(|s| &s.path == cur) {
            state.active_source_path = project.sources.first().map(|s| s.path.clone());
            state.frame_index = 0;
            state.playing = false;
        }
    } else if let Some(first) = project.sources.first() {
        state.active_source_path = Some(first.path.clone());
        state.frame_index = 0;
    }

    let active_source: Option<&MediaSource> = state
        .active_source_path
        .as_deref()
        .and_then(|p| project.sources.iter().find(|s| s.path == p));

    // Playback timer for video preview
    if state.playing
        && let Some(src) = active_source
        && src.kind == "video"
    {
        let total = src.frame_count.unwrap_or(1);
        if state.frame_index + 1 >= total {
            state.playing = false;
        } else {
            let fps = src.fps.unwrap_or(24.0).max(1.0);
            let step_ms = (1000.0 / fps).max(120.0) as u64;
            let elapsed = state.last_play_tick.elapsed();
            if elapsed >= Duration::from_millis(step_ms) {
                state.frame_index = (state.frame_index + 1).min(total.saturating_sub(1));
                state.last_play_tick = Instant::now();
            } else {
                ui.ctx()
                    .request_repaint_after(Duration::from_millis(step_ms) - elapsed);
            }
        }
    } else {
        state.playing = false;
    }

    // Keyboard shortcuts (Space, Left/Right, Shift+Left/Right) when previewing a video
    if !modal_open
        && !ui.ctx().egui_wants_keyboard_input()
        && let Some(src) = active_source
        && src.kind == "video"
    {
        let max_frame = src.frame_count.unwrap_or(1).saturating_sub(1);
        ui.ctx().input(|i| {
            if i.modifiers.command || i.modifiers.alt {
                return;
            }
            if i.key_pressed(Key::Space) {
                state.playing = !state.playing;
                state.last_play_tick = Instant::now();
            } else if i.key_pressed(Key::ArrowLeft) {
                let delta = if i.modifiers.shift { 10 } else { 1 };
                state.frame_index = state.frame_index.saturating_sub(delta);
                state.playing = false;
            } else if i.key_pressed(Key::ArrowRight) {
                let delta = if i.modifiers.shift { 10 } else { 1 };
                state.frame_index = (state.frame_index + delta).min(max_frame);
                state.playing = false;
            }
        });
    }

    // Trigger debounced preview frame decode when (path, frame_index) changes
    if let Some(src) = active_source {
        let req_frame = if src.kind == "image" {
            0
        } else {
            state.frame_index
        };
        let key = (src.path.clone(), req_frame);
        if state.last_requested_preview.as_ref() != Some(&key) {
            let now = Instant::now();
            match state.preview_debounce_due {
                None => {
                    let immediate = state
                        .last_requested_preview
                        .as_ref()
                        .is_none_or(|(p, _)| p != &src.path);
                    if immediate {
                        preview_loader.request(&src.path, req_frame);
                        state.last_requested_preview = Some(key);
                    } else {
                        state.preview_debounce_due = Some(now + Duration::from_millis(70));
                        ui.ctx().request_repaint_after(Duration::from_millis(70));
                    }
                }
                Some(due) if now >= due => {
                    preview_loader.request(&src.path, req_frame);
                    state.last_requested_preview = Some(key);
                    state.preview_debounce_due = None;
                }
                Some(due) => {
                    ui.ctx().request_repaint_after(due - now);
                }
            }
        }
    } else if preview_loader.current.is_some() || preview_loader.error.is_some() {
        preview_loader.clear();
        state.last_requested_preview = None;
    }

    let outer = ui.available_rect_before_wrap();
    if outer.width() < 260.0 || outer.height() < 200.0 {
        return commands;
    }

    let max_gallery = (outer.height() - 230.0).max(110.0);
    state.gallery_height = state.gallery_height.clamp(110.0, max_gallery);
    let top_h = (outer.height() - state.gallery_height - SPLITTER_SIZE).max(190.0);

    let max_right = (outer.width() * 0.4).max(290.0);
    state.settings_width = state.settings_width.clamp(290.0, max_right);
    let center_w = (outer.width() - state.settings_width - SPLITTER_SIZE).max(240.0);
    let center_rect = Rect::from_min_size(outer.min, vec2(center_w, top_h));
    let split_r = Rect::from_min_size(
        pos2(center_rect.right(), outer.top()),
        vec2(SPLITTER_SIZE, top_h),
    );
    let right_rect = Rect::from_min_size(
        pos2(split_r.right(), outer.top()),
        vec2((outer.right() - split_r.right()).max(210.0), top_h),
    );
    let split_h = Rect::from_min_size(
        pos2(outer.left(), outer.top() + top_h),
        vec2(outer.width(), SPLITTER_SIZE),
    );
    let gallery_rect = Rect::from_min_size(
        pos2(outer.left(), split_h.bottom()),
        vec2(outer.width(), (outer.bottom() - split_h.bottom()).max(90.0)),
    );

    // 2. Center: Video/Image Preview + Exact Crop/Grid Overlay + Timeline
    show_preview_panel(
        ui,
        center_rect,
        state,
        active_source,
        preview_loader,
        &mut commands,
    );

    vertical_splitter(
        ui,
        Id::unique("extract_right_splitter"),
        split_r,
        &mut state.settings_width,
        290.0..=max_right,
        true,
    );

    // 3. Right: Extraction Settings Panel
    show_settings_panel(
        ui,
        right_rect,
        state,
        project,
        folder,
        engine_ready,
        filter_models,
        preview_loader,
        &mut commands,
    );

    horizontal_splitter(
        ui,
        Id::unique("extract_gallery_splitter"),
        split_h,
        &mut state.gallery_height,
        110.0..=max_gallery,
        true,
    );

    // 4. Bottom: Virtualized GPU Thumbnail Gallery
    show_gallery_panel(
        ui,
        gallery_rect,
        state,
        project,
        folder,
        thumbs,
        &mut commands,
    );

    commands
}

const SOURCE_ROW_HEIGHT: f32 = 46.0;

/// Media of the folder with filters and selection, drawn into the sidebar.
pub fn show_media_list(
    ui: &mut Ui,
    state: &mut ExtractWorkspaceState,
    project: &ProjectState,
    folder: Option<&str>,
    commands: &mut Vec<ExtractCommand>,
) {
    {
        let selected_count = project
            .sources
            .iter()
            .filter(|s| state.selected_paths.contains(&s.path))
            .count();
        // Cut images are listed under their video in the strip below, not here.
        let cut: HashSet<&str> = project
            .images
            .iter()
            .filter(|img| img.video_source().is_some())
            .map(|img| img.path.as_str())
            .collect();
        let needle = state.media_search.trim().to_lowercase();
        let wanted = |i: &usize| {
            let source = &project.sources[*i];
            !cut.contains(source.path.as_str())
                && (needle.is_empty() || source.name.to_lowercase().contains(&needle))
        };
        let videos: Vec<usize> = (0..project.sources.len())
            .filter(|&i| project.sources[i].kind == "video")
            .filter(wanted)
            .collect();
        let pictures: Vec<usize> = (0..project.sources.len())
            .filter(|&i| project.sources[i].kind != "video")
            .filter(wanted)
            .collect();
        let listed: Vec<usize> = videos.iter().chain(&pictures).copied().collect();
        let all_selected = !listed.is_empty()
            && listed
                .iter()
                .all(|&i| state.selected_paths.contains(&project.sources[i].path));
        let _ = selected_count;
        Frame::new()
            .inner_margin(Margin::symmetric(2, 2))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if icon_button(
                        ui,
                        icons::FILE_VIDEO_2,
                        "Thêm video hoặc ảnh",
                        !state.extracting,
                    )
                    .clicked()
                    {
                        commands.push(ExtractCommand::AddMediaFiles);
                    }
                    if icon_button(ui, icons::FOLDER_PLUS, "Thêm cả thư mục", !state.extracting)
                        .clicked()
                    {
                        commands.push(ExtractCommand::AddMediaFolder);
                    }
                    if !listed.is_empty() {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if styled_button(
                                ui,
                                None,
                                if all_selected {
                                    "Bỏ chọn"
                                } else {
                                    "Chọn hết"
                                },
                                ButtonTone::Secondary,
                                !state.extracting,
                                false,
                            )
                            .clicked()
                            {
                                for &i in &listed {
                                    let path = &project.sources[i].path;
                                    if all_selected {
                                        state.selected_paths.remove(path);
                                    } else {
                                        state.selected_paths.insert(path.clone());
                                    }
                                }
                            }
                        });
                    }
                });
                if project.sources.len() > 1 {
                    ui.add(
                        egui::TextEdit::singleline(&mut state.media_search)
                            .id(Id::unique("extract_media_search"))
                            .desired_width(f32::INFINITY)
                            .hint_text("Tìm tên tệp"),
                    );
                }
            });

        let sep = ui.available_rect_before_wrap();
        ui.painter().line_segment(
            [sep.left_top(), sep.right_top()],
            Stroke::new(1.0, LINE_SOFT),
        );

        if project.sources.is_empty() {
            if empty_state(
                ui,
                icons::FILE_VIDEO,
                "Thêm video để trích ảnh",
                Some("Thêm tệp"),
            ) {
                commands.push(ExtractCommand::AddMediaFiles);
            }
            return;
        }

        // One list, virtualised: a caption row before the videos and before the pictures.
        enum Row {
            Caption(&'static str, usize),
            Source(usize),
        }
        let mut rows = Vec::with_capacity(listed.len() + 2);
        if !videos.is_empty() {
            rows.push(Row::Caption("Video nguồn", videos.len()));
            rows.extend(videos.iter().map(|&i| Row::Source(i)));
        }
        if !pictures.is_empty() {
            rows.push(Row::Caption("Ảnh tự thêm", pictures.len()));
            rows.extend(pictures.iter().map(|&i| Row::Source(i)));
        }
        if rows.is_empty() {
            ui.label(
                egui::RichText::new("Không có tệp nào phù hợp")
                    .size(12.0)
                    .color(TEXT_MUTED),
            );
            return;
        }
        ui.spacing_mut().item_spacing.y = 0.0;
        ScrollArea::vertical()
            .id_salt("extract_sources_scroll")
            .auto_shrink([false, false])
            .show_rows(ui, SOURCE_ROW_HEIGHT, rows.len(), |ui, range| {
                for row in &rows[range] {
                    match *row {
                        Row::Caption(text, count) => {
                            let (rect, _) = ui.allocate_exact_size(
                                vec2(ui.available_width(), SOURCE_ROW_HEIGHT),
                                Sense::hover(),
                            );
                            ui.painter().text(
                                pos2(rect.left() + 8.0, rect.bottom() - 10.0),
                                Align2::LEFT_BOTTOM,
                                format!("{text} · {}", format_vi_count(count)),
                                egui::FontId::new(11.5, theme::font_semibold()),
                                TEXT_MUTED,
                            );
                        }
                        Row::Source(i) => {
                            let src = &project.sources[i];
                            let removable = !folder.is_some_and(|f| is_inside(f, &src.path));
                            let name = if src.kind == "video" {
                                telling_name(&src.path, project.video_paths().into_iter())
                            } else {
                                &src.name
                            };
                            show_source_row(ui, src, name, removable, state, commands);
                        }
                    }
                }
            });
    }
}

fn show_source_row(
    ui: &mut Ui,
    src: &MediaSource,
    name: &str,
    removable: bool,
    state: &mut ExtractWorkspaceState,
    commands: &mut Vec<ExtractCommand>,
) {
    let is_active = state.active_source_path.as_deref() == Some(src.path.as_str());
    let (bg, border) = if is_active {
        (BLUE_SOFT, BLUE_BORDER)
    } else {
        (Color32::from_rgb(0x1e, 0x1e, 0x2a), LINE_SOFT)
    };
    let (row_rect, _) = ui.allocate_exact_size(
        vec2(ui.available_width(), SOURCE_ROW_HEIGHT),
        Sense::hover(),
    );
    let card = row_rect.shrink2(vec2(6.0, 2.0));
    ui.painter().rect(
        card,
        CornerRadius::same(5),
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    let mut row = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(&src.path)
            .max_rect(card.shrink2(vec2(6.0, 3.0)))
            .layout(Layout::left_to_right(Align::Center)),
    );
    row.spacing_mut().item_spacing.x = 5.0;
    row.visuals_mut().widgets.inactive.bg_fill = theme::INPUT_BG;

    let mut checked = state.selected_paths.contains(&src.path);
    if row
        .add_enabled(
            !state.extracting,
            egui::Checkbox::without_text(&mut checked),
        )
        .changed()
    {
        if checked {
            state.selected_paths.insert(src.path.clone());
        } else {
            state.selected_paths.remove(&src.path);
        }
    }

    let icon_glyph = if src.kind == "video" {
        icons::FILE_VIDEO
    } else {
        icons::FILE_IMAGE
    };
    row.label(theme::icon_text(icon_glyph, 13.5, BLUE_ICON));

    row.with_layout(Layout::right_to_left(Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        // Media inside the folder is listed for as long as the file is there.
        if removable && icon_button(ui, icons::X, "Bỏ khỏi danh sách", !state.extracting).clicked()
        {
            commands.push(ExtractCommand::RemoveSource(src.path.clone()));
        }
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            ui.add_space(2.0);
            let max_chars = ((ui.available_width() / 6.6) as usize).max(12);
            let title = ui.add(
                egui::Label::new(theme::medium_text(
                    shorten_middle_text(name, max_chars),
                    11.5,
                    TEXT,
                ))
                .truncate()
                .sense(Sense::click()),
            );
            let meta = if src.kind == "video" {
                format!(
                    "{}×{} · {} · {}",
                    src.width,
                    src.height,
                    format_time(src.duration_seconds),
                    format_bytes(src.size_bytes)
                )
            } else {
                format!(
                    "{}×{} · {}",
                    src.width,
                    src.height,
                    format_bytes(src.size_bytes)
                )
            };
            let detail = ui.add(
                egui::Label::new(egui::RichText::new(meta).size(10.5).color(TEXT_MUTED))
                    .truncate()
                    .sense(Sense::click()),
            );
            let resp = title.union(detail);
            apply_cursor(&resp, true);
            if resp.clicked() {
                state.active_source_path = Some(src.path.clone());
                state.frame_index = 0;
                state.playing = false;
            }
        });
    });
}

fn show_preview_panel(
    ui: &mut Ui,
    rect: Rect,
    state: &mut ExtractWorkspaceState,
    active_source: Option<&MediaSource>,
    preview_loader: &PreviewTextureLoader,
    commands: &mut Vec<ExtractCommand>,
) {
    let mut center_ui = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    panel_frame().show(&mut center_ui, |ui| {
        ui.set_min_size(rect.size() - vec2(2.0, 2.0));
        let heading_sub = active_source.map(|s| {
            if s.kind == "video" {
                let fps_txt = s
                    .fps
                    .map(|f| format!("{f:.1} fps"))
                    .unwrap_or_else(|| "?".to_owned());
                format!(
                    "{} · {}×{} · {fps_txt}",
                    shorten_middle_text(&s.name, 28),
                    s.width,
                    s.height
                )
            } else {
                format!(
                    "{} · {}×{}",
                    shorten_middle_text(&s.name, 28),
                    s.width,
                    s.height
                )
            }
        });
        panel_heading(ui, "Xem trước", heading_sub.as_deref(), |_| {});

        let timeline_h = if active_source.is_some_and(|s| s.kind == "video") {
            72.0
        } else {
            0.0
        };
        let stage_h = (ui.available_height() - timeline_h).max(100.0);
        let (stage_rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), stage_h), Sense::hover());
        ui.painter()
            .rect_filled(stage_rect, CornerRadius::ZERO, PANEL_INSET);

        if active_source.is_none() {
            let mut empty_ui = ui.new_child(egui::UiBuilder::new().max_rect(stage_rect));
            empty_state(
                &mut empty_ui,
                icons::SCISSORS,
                "Chọn một video hoặc ảnh ở bên trái",
                None,
            );
            return;
        }

        if let Some(err) = preview_loader.error.as_deref() {
            ui.painter().text(
                stage_rect.center(),
                Align2::CENTER_CENTER,
                err,
                egui::FontId::new(12.5, theme::font_medium()),
                DANGER_TEXT,
            );
        } else if let Some(frame) = preview_loader.current.as_ref() {
            let src_w = frame.source_width as f32;
            let src_h = frame.source_height as f32;
            let pad_stage = stage_rect.shrink(10.0);
            let scale = (pad_stage.width() / src_w).min(pad_stage.height() / src_h);
            let disp = vec2(src_w * scale, src_h * scale);
            let img_rect = Rect::from_center_size(pad_stage.center(), disp);

            let painter = ui.painter().with_clip_rect(stage_rect);
            painter.image(
                frame.texture.id(),
                img_rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );

            // Overlay exact pixel crop geometry
            if state.options.is_crop_size_valid() {
                if state.options.crop_mode == "center" {
                    let cw = state.options.output_width;
                    let ch = state.options.output_height;
                    if cw <= frame.source_width && ch <= frame.source_height {
                        let x = ((frame.source_width - cw) / 2) as f32;
                        let y = ((frame.source_height - ch) / 2) as f32;
                        let crop_rect = Rect::from_min_size(
                            pos2(img_rect.left() + x * scale, img_rect.top() + y * scale),
                            vec2(cw as f32 * scale, ch as f32 * scale),
                        );
                        let label = format!("Ảnh cắt {cw}×{ch}");
                        crop_preview_box(ui, crop_rect, &label);
                    }
                } else if state.options.crop_mode == "grid" {
                    let tiles = grid_crop_rects(
                        frame.source_width,
                        frame.source_height,
                        state.options.output_width,
                        state.options.output_height,
                        state.options.overlap_x,
                        state.options.overlap_y,
                    );
                    let stroke = Stroke::new(1.25, CROP_ORANGE);
                    for tile in &tiles {
                        let tr = Rect::from_min_size(
                            pos2(
                                img_rect.left() + tile.x as f32 * scale,
                                img_rect.top() + tile.y as f32 * scale,
                            ),
                            vec2(tile.width as f32 * scale, tile.height as f32 * scale),
                        );
                        painter.rect(
                            tr,
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(0xf1, 0xa3, 0x42, 12),
                            stroke,
                            StrokeKind::Inside,
                        );
                    }
                }
            }
        } else {
            ui.painter().text(
                stage_rect.center(),
                Align2::CENTER_CENTER,
                "Đang tải hình...",
                egui::FontId::new(12.5, theme::font_medium()),
                TEXT_MUTED,
            );
        }

        // Video timeline controls
        if let Some(src) = active_source
            && src.kind == "video"
        {
            let total_frames = src.frame_count.unwrap_or(1).max(1);
            let last_frame = total_frames.saturating_sub(1);
            let cur_time = src.fps.map(|fps| state.frame_index as f64 / fps.max(1e-6));

            let (tl_rect, _) =
                ui.allocate_exact_size(vec2(ui.available_width(), timeline_h), Sense::hover());
            ui.painter().line_segment(
                [tl_rect.left_top(), tl_rect.right_top()],
                Stroke::new(1.0, LINE_SOFT),
            );
            let mut tl_ui =
                ui.new_child(egui::UiBuilder::new().max_rect(tl_rect.shrink2(vec2(10.0, 5.0))));
            tl_ui.spacing_mut().item_spacing.y = 4.0;

            let mut frame_f = state.frame_index as u32;
            let slider = egui::Slider::new(&mut frame_f, 0..=(last_frame as u32))
                .show_value(false)
                .trailing_fill(true);
            tl_ui.spacing_mut().slider_width = (tl_rect.width() - 24.0).max(100.0);
            if tl_ui.add(slider).changed() {
                state.frame_index = frame_f as u64;
                state.playing = false;
            }

            tl_ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if icon_button(
                    ui,
                    if state.playing {
                        icons::PAUSE
                    } else {
                        icons::PLAY
                    },
                    "Phát / Tạm dừng (Space)",
                    true,
                )
                .clicked()
                {
                    state.playing = !state.playing;
                    state.last_play_tick = Instant::now();
                }
                if icon_button(ui, icons::CHEVRONS_LEFT, "Lùi 10 frame (Shift+←)", true).clicked()
                {
                    state.frame_index = state.frame_index.saturating_sub(10);
                    state.playing = false;
                }
                if icon_button(ui, icons::CHEVRON_LEFT, "Lùi 1 frame (←)", true).clicked() {
                    state.frame_index = state.frame_index.saturating_sub(1);
                    state.playing = false;
                }
                if icon_button(ui, icons::CHEVRON_RIGHT, "Tiến 1 frame (→)", true).clicked() {
                    state.frame_index = (state.frame_index + 1).min(last_frame);
                    state.playing = false;
                }
                if icon_button(ui, icons::CHEVRONS_RIGHT, "Tiến 10 frame (Shift+→)", true).clicked()
                {
                    state.frame_index = (state.frame_index + 10).min(last_frame);
                    state.playing = false;
                }

                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(format!(
                        "{} / {} · #{}/{}",
                        format_time(cur_time),
                        format_time(src.duration_seconds),
                        format_vi_count(state.frame_index as usize + 1),
                        format_vi_count(total_frames as usize),
                    ))
                    .size(11.0)
                    .color(TEXT_SECONDARY),
                );

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if styled_button(
                        ui,
                        None,
                        "Đến đây",
                        ButtonTone::Secondary,
                        cur_time.is_some() && !state.extracting,
                        false,
                    )
                    .clicked()
                        && let Some(t) = cur_time
                    {
                        let rounded = (t * 10.0).round() / 10.0;
                        state.options.end_seconds = Some(rounded);
                        if rounded < state.options.start_seconds {
                            state.options.start_seconds = rounded;
                        }
                        commands.push(ExtractCommand::OptionsChanged(state.options.clone()));
                    }
                    if styled_button(
                        ui,
                        None,
                        "Từ đây",
                        ButtonTone::Secondary,
                        cur_time.is_some() && !state.extracting,
                        false,
                    )
                    .clicked()
                        && let Some(t) = cur_time
                    {
                        let rounded = (t * 10.0).round() / 10.0;
                        state.options.start_seconds = rounded;
                        if state.options.end_seconds.is_some_and(|end| end < rounded) {
                            state.options.end_seconds = Some(rounded);
                        }
                        commands.push(ExtractCommand::OptionsChanged(state.options.clone()));
                    }
                });
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn show_settings_panel(
    ui: &mut Ui,
    rect: Rect,
    state: &mut ExtractWorkspaceState,
    project: &ProjectState,
    folder: Option<&str>,
    engine_ready: bool,
    filter_models: &FilterModels<'_>,
    preview_loader: &PreviewTextureLoader,
    commands: &mut Vec<ExtractCommand>,
) {
    let mut right_ui = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    panel_frame().show(&mut right_ui, |ui| {
        ui.set_min_size(rect.size() - vec2(2.0, 2.0));
        panel_heading(ui, "Cài đặt trích ảnh", None, |_| {});

        let mut changed = false;

        ScrollArea::vertical()
            .id_salt("extract_settings_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let inner_w = (ui.available_width() - 22.0).max(200.0);
                Frame::new()
                    .inner_margin(Margin::symmetric(11, 9))
                    .show(ui, |ui| {
                        ui.set_width(inner_w);
                        ui.set_max_width(inner_w);
                        ui.spacing_mut().item_spacing.y = 8.0;

                        // Sampling
                        ui.label(theme::semibold_text("Lấy một ảnh", 12.0, TEXT));
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Mỗi").size(11.5).color(TEXT_SECONDARY));
                            let mut iv = state.options.interval.max(0.1);
                            if ui
                                .add_enabled(
                                    !state.extracting,
                                    DragValue::new(&mut iv).range(0.1..=10_000.0).speed(0.5),
                                )
                                .changed()
                            {
                                state.options.interval = if state.options.interval_unit == "frames"
                                {
                                    iv.round().max(1.0)
                                } else {
                                    (iv * 10.0).round() / 10.0
                                };
                                changed = true;
                            }
                            if chip(ui, "Frame", state.options.interval_unit == "frames").clicked()
                                && !state.extracting
                            {
                                state.options.interval_unit = "frames".to_owned();
                                state.options.interval = state.options.interval.round().max(1.0);
                                changed = true;
                            }
                            if chip(ui, "Giây", state.options.interval_unit == "seconds").clicked()
                                && !state.extracting
                            {
                                state.options.interval_unit = "seconds".to_owned();
                                changed = true;
                            }
                        });

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Từ").size(11.5).color(TEXT_SECONDARY));
                            if ui
                                .add_enabled(
                                    !state.extracting,
                                    DragValue::new(&mut state.options.start_seconds)
                                        .range(0.0..=86_400.0)
                                        .speed(0.5)
                                        .suffix(" s"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            ui.label(egui::RichText::new("Đến").size(11.5).color(TEXT_SECONDARY));
                            let mut end_val = state.options.end_seconds.unwrap_or(0.0);
                            if ui
                                .add_enabled(
                                    !state.extracting,
                                    DragValue::new(&mut end_val)
                                        .range(0.0..=86_400.0)
                                        .speed(0.5)
                                        .custom_formatter(|n, _| {
                                            zero_as(n, "Hết video", || format!("{n:.1} s"))
                                        })
                                        .custom_parser(leading_number),
                                )
                                .changed()
                            {
                                state.options.end_seconds =
                                    if end_val <= 0.0 { None } else { Some(end_val) };
                                changed = true;
                            }
                        });

                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Tối đa")
                                    .size(11.5)
                                    .color(TEXT_SECONDARY),
                            );
                            if ui
                                .add_enabled(
                                    !state.extracting,
                                    DragValue::new(&mut state.options.max_frames)
                                        .range(0..=1_000_000)
                                        .custom_formatter(|n, _| {
                                            zero_as(n, "Không giới hạn", || {
                                                format!("{n:.0} ảnh")
                                            })
                                        })
                                        .custom_parser(leading_number),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        });

                        ui.separator();

                        // Crop mode & size
                        ui.label(theme::semibold_text("Cắt ảnh", 12.0, TEXT));
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            for (mode, label) in [
                                ("center", "Giữa hình"),
                                ("letterbox", "Cả hình"),
                                ("grid", "Chia ô"),
                            ] {
                                if chip(ui, label, state.options.crop_mode == mode).clicked()
                                    && !state.extracting
                                {
                                    state.options.crop_mode = mode.to_owned();
                                    changed = true;
                                }
                            }
                        });

                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            for preset in [320_u32, 512, 640] {
                                let active = state.options.output_width == preset
                                    && state.options.output_height == preset;
                                if chip(ui, &format!("{preset}×{preset}"), active).clicked()
                                    && !state.extracting
                                {
                                    state.options.output_width = preset;
                                    state.options.output_height = preset;
                                    changed = true;
                                }
                            }
                        });

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Rộng").size(11.5).color(TEXT_SECONDARY));
                            if ui
                                .add_enabled(
                                    !state.extracting,
                                    DragValue::new(&mut state.options.output_width)
                                        .range(1..=UHD_WIDTH)
                                        .suffix(" px"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            ui.label(egui::RichText::new("Cao").size(11.5).color(TEXT_SECONDARY));
                            if ui
                                .add_enabled(
                                    !state.extracting,
                                    DragValue::new(&mut state.options.output_height)
                                        .range(1..=UHD_HEIGHT)
                                        .suffix(" px"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        });

                        if state.options.crop_mode == "grid" {
                            let mut ox = (state.options.overlap_x * 100.0).round() as u32;
                            let mut oy = (state.options.overlap_y * 100.0).round() as u32;
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Chồng ngang")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                if styled_slider(ui, &mut ox, 0..=90, "%").changed() {
                                    state.options.overlap_x = (ox as f64) / 100.0;
                                    changed = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Chồng dọc")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                if styled_slider(ui, &mut oy, 0..=90, "%").changed() {
                                    state.options.overlap_y = (oy as f64) / 100.0;
                                    changed = true;
                                }
                            });
                        }

                        let crop_valid = state.options.is_crop_size_valid();
                        let crop_fits = preview_loader.current.as_ref().is_none_or(|f| {
                            state.options.crop_mode != "center"
                                || (state.options.output_width <= f.source_width
                                    && state.options.output_height <= f.source_height)
                        });
                        if !crop_valid {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(format!(
                                        "Kích thước phải từ {} đến {UHD_WIDTH} × {UHD_HEIGHT} px",
                                        state.options.min_output_size()
                                    ))
                                    .size(11.0)
                                    .color(DANGER_TEXT),
                                )
                                .wrap(),
                            );
                        } else if !crop_fits {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new("Kích thước cắt lớn hơn video")
                                        .size(11.0)
                                        .color(WARN),
                                )
                                .wrap(),
                            );
                        }

                        ui.separator();

                        // Duplicate & blur filtering
                        ui.label(theme::semibold_text("Bỏ ảnh trùng và mờ", 12.0, TEXT));
                        if toggle_switch(
                            ui,
                            &mut state.options.filter_duplicates,
                            "Bỏ ảnh gần giống nhau",
                        )
                        .changed()
                        {
                            changed = true;
                        }
                        if state.options.filter_duplicates {
                            let mut sim = state.options.similarity_threshold.round() as u32;
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Khác ít nhất")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                if styled_slider(ui, &mut sim, 1..=30, "%").changed() {
                                    state.options.similarity_threshold = sim as f64;
                                    changed = true;
                                }
                            });
                        }

                        if toggle_switch(
                            ui,
                            &mut state.options.pick_sharpest_in_window,
                            "Lấy hình nét nhất",
                        )
                        .changed()
                        {
                            changed = true;
                        }

                        if toggle_switch(ui, &mut state.options.filter_blurry, "Bỏ ảnh mờ")
                            .changed()
                        {
                            changed = true;
                        }
                        if state.options.filter_blurry {
                            let mut blur = state.options.blur_threshold.round() as u32;
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Độ nét tối thiểu")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                if styled_slider(ui, &mut blur, 0..=1000, "").changed() {
                                    state.options.blur_threshold = blur as f64;
                                    changed = true;
                                }
                            });
                        }

                        ui.separator();

                        let ai_ready =
                            show_ai_filter(ui, state, filter_models, &mut changed, commands);

                        ui.separator();

                        // Output format & directory
                        ui.label(theme::semibold_text("Lưu ảnh", 12.0, TEXT));
                        ui.horizontal(|ui| {
                            if chip(ui, "PNG", state.options.image_format == "png").clicked()
                                && !state.extracting
                            {
                                state.options.image_format = "png".to_owned();
                                changed = true;
                            }
                            if chip(ui, "JPG", state.options.image_format == "jpg").clicked()
                                && !state.extracting
                            {
                                state.options.image_format = "jpg".to_owned();
                                changed = true;
                            }
                        });
                        if state.options.image_format == "jpg" {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Chất lượng")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                if styled_slider(ui, &mut state.options.jpeg_quality, 50..=100, "%")
                                    .changed()
                                {
                                    changed = true;
                                }
                            });
                        }

                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Nếu trùng tên")
                                    .size(11.5)
                                    .color(TEXT_SECONDARY),
                            );
                            let beh_lbl = match state.options.existing_file_behavior.as_str() {
                                "overwrite" => "Ghi đè",
                                "rename" => "Đổi tên",
                                _ => "Bỏ qua",
                            };
                            ComboBox::from_id_salt("extract_existing_behavior")
                                .width(130.0)
                                .selected_text(beh_lbl)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_value(
                                            &mut state.options.existing_file_behavior,
                                            "skip".to_owned(),
                                            "Bỏ qua",
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                    if ui
                                        .selectable_value(
                                            &mut state.options.existing_file_behavior,
                                            "overwrite".to_owned(),
                                            "Ghi đè",
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                    if ui
                                        .selectable_value(
                                            &mut state.options.existing_file_behavior,
                                            "rename".to_owned(),
                                            "Đổi tên",
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });
                        });

                        let dest = state.default_output_dir(folder);
                        let dest_display = dest
                            .as_deref()
                            .map(|d| shorten_middle_path(d, 30))
                            .unwrap_or_else(|| "Chưa có thư mục lưu".to_owned());
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(&dest_display)
                                        .size(11.0)
                                        .color(TEXT_MUTED),
                                )
                                .truncate(),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if let Some(ref d) = dest
                                    && Path::new(d).is_dir()
                                    && icon_button(
                                        ui,
                                        icons::ARROW_UP_RIGHT,
                                        "Mở thư mục lưu ảnh",
                                        true,
                                    )
                                    .clicked()
                                {
                                    commands.push(ExtractCommand::OpenOutputDir(d.clone()));
                                }
                                if icon_button(
                                    ui,
                                    icons::FOLDER_OPEN,
                                    "Chọn thư mục lưu ảnh",
                                    !state.extracting,
                                )
                                .clicked()
                                {
                                    commands.push(ExtractCommand::ChooseOutputDir);
                                }
                            });
                        });

                        ui.add_space(4.0);
                        let selected_sources: Vec<String> = project
                            .sources
                            .iter()
                            .filter(|s| state.selected_paths.contains(&s.path))
                            .map(|s| s.path.clone())
                            .collect();
                        let can_start = engine_ready
                            && !state.extracting
                            && !selected_sources.is_empty()
                            && crop_valid
                            && crop_fits
                            && ai_ready;

                        if state.extracting {
                            if styled_button(
                                ui,
                                Some(icons::X),
                                "Dừng trích ảnh",
                                ButtonTone::Danger,
                                true,
                                true,
                            )
                            .clicked()
                            {
                                commands.push(ExtractCommand::CancelExtraction);
                            }
                            if let Some(ref prog) = state.progress {
                                progress_bar(ui, prog.fraction());
                                let name_part = if prog.source_name.is_empty() {
                                    String::new()
                                } else {
                                    format!(" ({})", shorten_middle_text(&prog.source_name, 20))
                                };
                                let txt = format!(
                                    "Tệp {}/{}{name_part} · được {} ảnh · bỏ {} trùng · {} mờ{}",
                                    prog.source_index,
                                    prog.source_total,
                                    format_vi_count(prog.exported_images),
                                    format_vi_count(prog.duplicate_crops),
                                    format_vi_count(prog.blurry_crops),
                                    empty_part(prog),
                                );
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(txt).size(11.0).color(TEXT_SECONDARY),
                                    )
                                    .wrap(),
                                );
                            }
                        } else {
                            let label = if selected_sources.is_empty() {
                                "Trích ảnh".to_owned()
                            } else {
                                format!("Trích ảnh từ {} tệp", selected_sources.len())
                            };
                            if styled_button(
                                ui,
                                Some(icons::SCISSORS),
                                &label,
                                ButtonTone::Primary,
                                can_start,
                                true,
                            )
                            .clicked()
                            {
                                commands.push(ExtractCommand::StartExtraction {
                                    source_paths: selected_sources,
                                    output_dir: dest,
                                    options: state.options.clone(),
                                });
                            }
                            if let Some(ref prog) = state.progress {
                                let summary = format!(
                                    "Được {} ảnh · bỏ {} trùng · {} mờ{} · {} đã có sẵn",
                                    format_vi_count(prog.exported_images),
                                    format_vi_count(prog.duplicate_crops),
                                    format_vi_count(prog.blurry_crops),
                                    empty_part(prog),
                                    format_vi_count(prog.skipped_files),
                                );
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(summary).size(11.0).color(OK),
                                    )
                                    .wrap(),
                                );
                            }
                        }
                    });
            });

        if changed {
            commands.push(ExtractCommand::OptionsChanged(state.options.clone()));
        }
    });
}

/// Zero in a limit field means there is no limit; say so instead of showing 0.
fn zero_as(value: f64, zero: &str, text: impl FnOnce() -> String) -> String {
    if value <= 0.0 {
        zero.to_owned()
    } else {
        text()
    }
}

/// Reads what is typed in a limit field: the number before any unit, or nothing for no limit.
fn leading_number(text: &str) -> Option<f64> {
    let text = text.trim();
    if text.is_empty() {
        return Some(0.0);
    }
    let digits: String = text
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | ','))
        .collect();
    digits.replace(',', ".").parse().ok()
}

fn empty_part(progress: &ExtractionProgress) -> String {
    match progress.empty_crops {
        0 => String::new(),
        count => format!(" · {} không có đối tượng", format_vi_count(count)),
    }
}

/// Settings of the object filter. Returns whether extraction may start with them.
fn show_ai_filter(
    ui: &mut Ui,
    state: &mut ExtractWorkspaceState,
    filter: &FilterModels<'_>,
    changed: &mut bool,
    commands: &mut Vec<ExtractCommand>,
) -> bool {
    let options = &mut state.options;
    let enabled = !state.extracting;
    ui.label(theme::semibold_text("Lọc bằng AI", 12.0, TEXT));
    *changed |= toggle_switch(ui, &mut options.ai_filter, "Chỉ giữ ảnh có đối tượng").changed();
    if !options.ai_filter {
        return true;
    }
    let Some(model) = options.ai_model(filter.models) else {
        let label = if filter.importing {
            "Đang thêm model..."
        } else {
            "Thêm model .onnx"
        };
        if styled_button(
            ui,
            Some(icons::UPLOAD),
            label,
            ButtonTone::Secondary,
            enabled && !filter.importing,
            true,
        )
        .clicked()
        {
            commands.push(ExtractCommand::ImportModel);
        }
        if let Some(error) = filter.error {
            ui.add(
                egui::Label::new(egui::RichText::new(error).size(11.0).color(DANGER_TEXT)).wrap(),
            );
        }
        return false;
    };

    let mut chosen = model;
    ui.add_enabled_ui(enabled, |ui| {
        ComboBox::from_id_salt("extract_ai_model")
            .width(ui.available_width())
            .truncate()
            .selected_text(model.dropdown_label(true))
            .show_ui(ui, |ui| {
                for item in filter.models.iter().filter(|m| m.is_usable()) {
                    let selected = item.run_id == model.run_id;
                    if ui
                        .selectable_label(selected, item.dropdown_label(true))
                        .clicked()
                    {
                        chosen = item;
                    }
                }
            });
    });
    if chosen.checkpoint_path.as_deref() != Some(options.ai_checkpoint.as_str()) {
        options.use_ai_model(chosen);
        *changed = true;
    }

    let mut confidence = (options.ai_confidence * 100.0).round() as u32;
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("Tin cậy từ")
                .size(11.5)
                .color(TEXT_SECONDARY),
        );
        ui.add_enabled_ui(enabled, |ui| {
            if styled_slider(ui, &mut confidence, 1..=99, "%").changed() {
                options.ai_confidence = confidence as f64 / 100.0;
                *changed = true;
            }
        });
    });

    let mut min_size = options.ai_min_size.min(100);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("Lớn hơn")
                .size(11.5)
                .color(TEXT_SECONDARY),
        );
        ui.add_enabled_ui(enabled, |ui| {
            if styled_slider(ui, &mut min_size, 0..=100, " px").changed() {
                options.ai_min_size = min_size;
                *changed = true;
            }
        });
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
        if chip(ui, "Mọi lớp", options.ai_class_names.is_empty()).clicked() && enabled {
            options.ai_class_names.clear();
            *changed = true;
        }
        for name in &chosen.class_names {
            let selected = options.ai_class_names.contains(name);
            if chip(ui, name, selected).clicked() && enabled {
                if selected {
                    options.ai_class_names.retain(|other| other != name);
                } else {
                    options.ai_class_names.push(name.clone());
                }
                *changed = true;
            }
        }
    });
    true
}

fn show_gallery_panel(
    ui: &mut Ui,
    rect: Rect,
    state: &mut ExtractWorkspaceState,
    project: &ProjectState,
    folder: Option<&str>,
    thumbs: &mut ThumbnailTextureCache,
    commands: &mut Vec<ExtractCommand>,
) {
    let mut gal_ui = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    panel_frame().show(&mut gal_ui, |ui| {
        ui.set_min_size(rect.size() - vec2(2.0, 2.0));
        // Pick the group: images cut from one video, or pictures added by hand.
        let videos: Vec<(&str, usize)> = {
            let mut counts: Vec<(&str, usize)> = Vec::new();
            for img in &project.images {
                if let Some(video) = img.video_source() {
                    match counts.iter_mut().find(|(v, _)| *v == video) {
                        Some(entry) => entry.1 += 1,
                        None => counts.push((video, 1)),
                    }
                }
            }
            counts
        };
        let by_hand = project.images.len() - videos.iter().map(|(_, n)| n).sum::<usize>();
        if state
            .gallery_video
            .as_deref()
            .is_some_and(|v| !videos.iter().any(|(p, _)| *p == v))
            || (state.gallery_video.is_none() && by_hand == 0)
        {
            state.gallery_video = videos.first().map(|(v, _)| (*v).to_owned());
        }
        let shown: Vec<&ProjectImage> = project
            .images
            .iter()
            .filter(|img| img.video_source() == state.gallery_video.as_deref())
            .collect();
        let heading = match state.gallery_video.as_deref() {
            Some(_) => "Ảnh trích từ video",
            None => "Ảnh tự thêm",
        };
        let open_dir = state.default_output_dir(folder);
        panel_heading(ui, heading, None, |ui| {
            if let Some(ref d) = open_dir
                && Path::new(d).is_dir()
                && styled_button(
                    ui,
                    Some(icons::ARROW_UP_RIGHT),
                    "Mở thư mục",
                    ButtonTone::Secondary,
                    true,
                    false,
                )
                .clicked()
            {
                commands.push(ExtractCommand::OpenOutputDir(d.clone()));
            }
        });

        let paths = || videos.iter().map(|(p, _)| *p);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_space(10.0);
            for (video, count) in &videos {
                let label = format!(
                    "{} · {}",
                    telling_name(video, paths()),
                    format_vi_count(*count)
                );
                if chip(ui, &label, state.gallery_video.as_deref() == Some(*video)).clicked() {
                    state.gallery_video = Some((*video).to_owned());
                }
            }
            if by_hand > 0 {
                let label = format!("Ảnh tự thêm · {}", format_vi_count(by_hand));
                if chip(ui, &label, state.gallery_video.is_none()).clicked() {
                    state.gallery_video = None;
                }
            }
        });
        ui.add_space(6.0);
        if shown.is_empty() {
            empty_state(ui, icons::FILE_IMAGE, "Chưa có ảnh", None);
            return;
        }

        let card_w = 112.0_f32;
        let card_h = 116.0_f32;
        let gap = 8.0_f32;
        let avail_w = (rect.width() - 24.0).max(card_w);
        let cols = (((avail_w + gap) / (card_w + gap)).floor() as usize).max(1);
        let total_rows = shown.len().div_ceil(cols);

        ui.spacing_mut().item_spacing.y = gap;
        ScrollArea::vertical()
            .id_salt("extract_virtual_gallery")
            .auto_shrink([false, false])
            .show_rows(ui, card_h, total_rows, |ui, row_range| {
                for row in row_range {
                    let start_idx = row * cols;
                    let end_idx = (start_idx + cols).min(shown.len());
                    ui.horizontal(|ui| {
                        ui.add_space(8.0);
                        ui.spacing_mut().item_spacing.x = gap;
                        for img in &shown[start_idx..end_idx] {
                            let (card_rect, resp) =
                                ui.allocate_exact_size(vec2(card_w, card_h), Sense::click());
                            apply_cursor(&resp, true);
                            let border = if resp.hovered() {
                                BLUE_BORDER
                            } else {
                                LINE_SOFT
                            };
                            ui.painter().rect(
                                card_rect,
                                CornerRadius::same(6),
                                Color32::from_rgb(0x1b, 0x1b, 0x26),
                                Stroke::new(1.0, border),
                                StrokeKind::Inside,
                            );

                            let thumb_rect = Rect::from_min_size(
                                card_rect.min + vec2(4.0, 4.0),
                                vec2(card_w - 8.0, 82.0),
                            );
                            ui.painter().rect_filled(
                                thumb_rect,
                                CornerRadius::same(4),
                                PANEL_INSET,
                            );
                            if let Some(tex) = thumbs.get_or_request(&img.path) {
                                let ts = tex.size_vec2();
                                let sc = (thumb_rect.width() / ts.x.max(1.0))
                                    .min(thumb_rect.height() / ts.y.max(1.0));
                                let draw_r = Rect::from_center_size(thumb_rect.center(), ts * sc);
                                ui.painter().image(
                                    tex.id(),
                                    draw_r,
                                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                                    Color32::WHITE,
                                );
                            }

                            let label = shorten_middle_text(img.file_name(), 15);
                            let galley = ui.painter().layout_no_wrap(
                                label,
                                egui::FontId::new(10.5, theme::font_medium()),
                                TEXT_SECONDARY,
                            );
                            let text_clip = Rect::from_min_max(
                                pos2(card_rect.left() + 5.0, thumb_rect.bottom() + 2.0),
                                pos2(card_rect.right() - 5.0, card_rect.bottom() - 2.0),
                            );
                            ui.painter().with_clip_rect(text_clip).galley(
                                pos2(card_rect.left() + 6.0, thumb_rect.bottom() + 6.0),
                                galley,
                                TEXT_SECONDARY,
                            );

                            if resp.double_clicked() {
                                commands.push(ExtractCommand::OpenImageInLabel(img.path.clone()));
                            } else if resp.clicked() {
                                let linked_video = img.source_path.as_deref().and_then(|sp| {
                                    project
                                        .sources
                                        .iter()
                                        .find(|s| s.path == sp && s.kind == "video")
                                });
                                if let Some(vsrc) = linked_video {
                                    state.active_source_path = Some(vsrc.path.clone());
                                    state.frame_index = img.frame_index.unwrap_or(0).max(0) as u64;
                                    state.playing = false;
                                } else {
                                    commands
                                        .push(ExtractCommand::OpenImageInLabel(img.path.clone()));
                                }
                            }
                        }
                    });
                }
            });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_fields_say_when_there_is_no_limit() {
        let shown = |n: f64| zero_as(n, "Không giới hạn", || format!("{n:.0} ảnh"));
        assert_eq!(shown(0.0), "Không giới hạn");
        assert_eq!(leading_number(&shown(250.0)), Some(250.0));
        assert_eq!(leading_number("12,5 s"), Some(12.5));
        assert_eq!(leading_number(" "), Some(0.0));
        assert_eq!(
            leading_number(&shown(0.0)),
            None,
            "typing nothing new keeps it"
        );
    }
}
