#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
#[path = "../assets/icons/lucide.rs"]
mod icons;
mod theme;
mod ui;

use std::env;
use std::path::PathBuf;
use std::sync::Arc;

use egui::{Align, Frame, Key, Layout, Margin, Stroke, ViewportBuilder, ViewportCommand};
use egui_wgpu::{WgpuConfiguration, WgpuSetup, wgpu};
use serde_json::json;

use crate::backend::Backend;
use crate::backend::types::{BackendEvent, EngineStatus, HealthResponse, InferenceCapabilities};

use crate::theme::{
    APP_BG, DEFAULT_UI_SCALE, LINE_SOFT, MAX_UI_SCALE, MIN_UI_SCALE, STATUSBAR_HEIGHT, TEXT_MUTED,
    TOPBAR_BG,
};
use crate::ui::dataset::{DatasetShellState, show_dataset_tab};
use crate::ui::extract::{ExtractShellState, show_extract_tab};
use crate::ui::label::{LabelShellState, show_label_tab};
use crate::ui::steps::show_step_bar;
use crate::ui::toolbar::{ActiveTab, ToolbarAction, show_toolbar};
#[cfg(debug_assertions)]
use crate::ui::widget_gallery::{WidgetGalleryState, show_widget_gallery};
use crate::ui::widgets::error_banner;

const APP_ICON_PNG: &[u8] = include_bytes!("../../src-tauri/icons/128x128.png");

struct LaunchArgs {
    initial_tab: ActiveTab,
    screenshot_out: Option<PathBuf>,
}

fn parse_launch_args() -> LaunchArgs {
    let mut initial_tab = ActiveTab::Extract;
    let mut screenshot_out = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--tab" => {
                if let Some(val) = args.next() {
                    initial_tab = match val.as_str() {
                        "label" => ActiveTab::Label,
                        "dataset" => ActiveTab::Dataset,
                        #[cfg(debug_assertions)]
                        "gallery" => ActiveTab::WidgetGallery,
                        _ => ActiveTab::Extract,
                    };
                }
            }
            "--screenshot" => {
                if let Some(val) = args.next() {
                    screenshot_out = Some(PathBuf::from(val));
                }
            }
            _ => {}
        }
    }
    LaunchArgs {
        initial_tab,
        screenshot_out,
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

struct FrameForgeApp {
    backend: Backend,
    engine_status: EngineStatus,
    engine_version: Option<String>,
    gpu_ready: bool,
    gpu_error: Option<String>,
    active_tab: ActiveTab,
    ui_scale: f32,
    gpu_label: String,
    status_text: String,
    error_message: Option<String>,
    extract: ExtractShellState,
    label: LabelShellState,
    dataset: DatasetShellState,
    #[cfg(debug_assertions)]
    gallery: WidgetGalleryState,
    screenshot_out: Option<PathBuf>,
    frame_counter: u32,
}

impl FrameForgeApp {
    fn new(cc: &eframe::CreationContext<'_>, launch: LaunchArgs) -> Self {
        theme::install_fonts_and_theme(&cc.egui_ctx);
        cc.egui_ctx.set_zoom_factor(DEFAULT_UI_SCALE);

        let repaint_ctx = cc.egui_ctx.clone();
        let backend = Backend::new(Arc::new(move || repaint_ctx.request_repaint()));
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

        Self {
            backend,
            engine_status: EngineStatus::Checking,
            engine_version: None,
            gpu_ready: false,
            gpu_error: None,
            active_tab: launch.initial_tab,
            ui_scale: DEFAULT_UI_SCALE,
            gpu_label,
            status_text: "Đang kiểm tra engine".to_owned(),
            error_message: None,
            extract: ExtractShellState::default(),
            label: LabelShellState::default(),
            dataset: DatasetShellState::default(),
            #[cfg(debug_assertions)]
            gallery: WidgetGalleryState::default(),
            screenshot_out: launch.screenshot_out,
            frame_counter: 0,
        }
    }

    fn poll_backend_events(&mut self) {
        for event in self.backend.poll_events() {
            if let BackendEvent::Finished {
                command, result, ..
            } = event
            {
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
                            self.status_text = "Sẵn sàng".to_owned();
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
                            && let Ok(caps) = serde_json::from_value::<InferenceCapabilities>(val)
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

    fn handle_screenshot(&mut self, ctx: &egui::Context) {
        if self.screenshot_out.is_none() {
            return;
        }
        self.frame_counter = self.frame_counter.saturating_add(1);
        if self.frame_counter < 4 {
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

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context) {
        let mut scale_delta = 0.0_f32;
        let mut reset_scale = false;
        #[cfg(debug_assertions)]
        let mut toggle_gallery = false;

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
            }
            #[cfg(debug_assertions)]
            if i.key_pressed(Key::F12) {
                toggle_gallery = true;
            }
        });

        if reset_scale {
            self.ui_scale = DEFAULT_UI_SCALE;
            ctx.set_zoom_factor(self.ui_scale);
        } else if scale_delta.abs() > f32::EPSILON {
            self.ui_scale = (self.ui_scale + scale_delta).clamp(MIN_UI_SCALE, MAX_UI_SCALE);
            ctx.set_zoom_factor(self.ui_scale);
        }

        #[cfg(debug_assertions)]
        if toggle_gallery {
            self.active_tab = if self.active_tab == ActiveTab::WidgetGallery {
                ActiveTab::Extract
            } else {
                ActiveTab::WidgetGallery
            };
        }
    }
}

impl eframe::App for FrameForgeApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_backend_events();
        self.handle_global_shortcuts(&ctx);
        self.handle_screenshot(&ctx);

        egui::Panel::top("topbar_and_steps")
            .frame(Frame::new().fill(TOPBAR_BG))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                if let Some(action) = show_toolbar(
                    ui,
                    "Chưa lưu dự án",
                    "Chưa mở tệp dự án",
                    &self.engine_status,
                ) {
                    match action {
                        ToolbarAction::NewProject => {
                            self.status_text = "Tạo dự án mới sẽ nối ở giai đoạn N3.".to_owned();
                        }
                        ToolbarAction::OpenProject => {
                            self.status_text = "Mở tệp .ffproj sẽ nối ở giai đoạn N3.".to_owned();
                        }
                        ToolbarAction::SaveProject => {
                            self.status_text = "Lưu dự án sẽ nối ở giai đoạn N3.".to_owned();
                        }
                        ToolbarAction::ImportImages => {
                            self.status_text = "Nhập thư mục ảnh sẽ nối ở giai đoạn N3.".to_owned();
                        }
                        ToolbarAction::OpenAutoLabel => {
                            self.active_tab = ActiveTab::Label;
                            self.status_text = "Đã chuyển sang tab Gán nhãn".to_owned();
                        }
                        ToolbarAction::OpenDataset => {
                            self.active_tab = ActiveTab::Dataset;
                            self.status_text = "Đã chuyển sang tab Dataset".to_owned();
                        }
                    }
                }
                show_step_bar(ui, &mut self.active_tab);
                if let Some(err) = self.error_message.clone()
                    && error_banner(ui, &err)
                {
                    self.error_message = None;
                }
            });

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
                    ui.label(
                        egui::RichText::new(&self.status_text)
                            .size(11.0)
                            .color(TEXT_MUTED),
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

        egui::CentralPanel::default()
            .frame(Frame::new().fill(APP_BG))
            .show(ui, |ui| match self.active_tab {
                ActiveTab::Extract => {
                    show_extract_tab(ui, &mut self.extract, &mut self.status_text)
                }
                ActiveTab::Label => show_label_tab(ui, &mut self.label, &mut self.status_text),
                ActiveTab::Dataset => show_dataset_tab(ui, &mut self.dataset),
                #[cfg(debug_assertions)]
                ActiveTab::WidgetGallery => show_widget_gallery(ui, &mut self.gallery),
            });
    }
}

fn build_wgpu_config() -> WgpuConfiguration {
    let mut cfg = WgpuConfiguration::default();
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

fn main() {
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
