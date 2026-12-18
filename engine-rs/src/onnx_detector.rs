use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

use half::f16;
use image::{Rgb, RgbImage, imageops};
use ndarray::Array4;
use ort::ep::{DirectML, ExecutionProvider};
use ort::session::Session;
use ort::value::{Tensor, TensorElementType, ValueType};
use rayon::prelude::*;
use regex::Regex;
use serde_json::Value;

use crate::error::{EngineError, EngineResult};
use crate::media::read_rgb_image;

pub const MAX_INPUT_SIDE: usize = 2048;
pub const GPU_PROVIDER: &str = "DmlExecutionProvider";
pub const GPU_DEVICE: &str = "directml";
pub const NO_GPU_MESSAGE: &str = "Auto label chỉ chạy trên GPU qua DirectML (DirectX 12) nhưng không tìm thấy GPU này. Kiểm tra driver card đồ họa rồi mở lại FrameForge.";

fn desc_model_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^Ultralytics\s+(\S+)\s+model").unwrap())
}

pub const MISSING_DIRECTML_MESSAGE: &str = "Không nạp được DirectML.dll nên không chạy được auto label trên GPU. Hãy giải nén lại đủ thư mục FrameForge (DirectML.dll nằm cạnh frameforge-engine.exe).";

/// DirectML.dll is delay-loaded (build.rs): a missing DLL would otherwise crash the engine on the
/// first DirectML call instead of returning an error, so probe it once with LoadLibrary.
fn directml_dll_loadable() -> bool {
    static LOADABLE: OnceLock<bool> = OnceLock::new();
    *LOADABLE.get_or_init(|| {
        // SAFETY: loading a system/app DLL by name; the handle is kept for the process lifetime.
        unsafe {
            windows::Win32::System::LibraryLoader::LoadLibraryW(windows::core::w!("DirectML.dll"))
        }
        .is_ok()
    })
}

pub fn gpu_available() -> bool {
    gpu_error().is_none()
}

pub fn gpu_error() -> Option<&'static str> {
    if !directml_dll_loadable() {
        Some(MISSING_DIRECTML_MESSAGE)
    } else if !DirectML::is_available().unwrap_or(false) {
        Some(NO_GPU_MESSAGE)
    } else {
        None
    }
}

pub fn available_providers() -> Vec<String> {
    let mut out = Vec::new();
    if gpu_available() {
        out.push(GPU_PROVIDER.to_string());
    }
    out.push("CPUExecutionProvider".to_string());
    out
}

pub fn onnxruntime_version() -> String {
    // ort 2.0.0-rc.15 targets ONNX Runtime 1.31
    "ort-2.0-directml".to_string()
}

/// Parse simple Python literals stored by Ultralytics in ONNX custom metadata:
/// strings, True/False/None, ints, lists/tuples of strings, dicts {int: str}.
fn parse_py_names(raw: &str) -> EngineResult<Vec<String>> {
    let trimmed = raw.trim();
    // Try JSON first
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return names_from_json(&v);
    }
    // Convert Python single-quoted dict/list to JSON-like structure carefully
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut map: BTreeMap<i64, String> = BTreeMap::new();
        let mut chars = inner.chars().peekable();
        while let Some(&c) = chars.peek() {
            if c.is_whitespace() || c == ',' {
                chars.next();
                continue;
            }
            // Parse key (int or quoted int)
            let key_str = parse_py_token(&mut chars)?;
            let key: i64 = key_str.parse().map_err(|_| {
                EngineError::msg("Tên class trong model phải dùng ID số nguyên liên tục từ 0.")
            })?;
            skip_ws(&mut chars);
            if chars.next() != Some(':') {
                return Err(EngineError::msg(
                    "Model ONNX thiếu metadata names (hãy xuất model bằng Ultralytics).",
                ));
            }
            skip_ws(&mut chars);
            let val_str = parse_py_string(&mut chars)?;
            map.insert(key, val_str);
            skip_ws(&mut chars);
            if chars.peek() == Some(&',') {
                chars.next();
            }
        }
        let expected_keys: Vec<i64> = (0..map.len() as i64).collect();
        let actual_keys: Vec<i64> = map.keys().copied().collect();
        if actual_keys != expected_keys {
            return Err(EngineError::msg("ID class trong model phải liên tục từ 0."));
        }
        let names: Vec<String> = map.into_values().collect();
        return normalize_model_names(names);
    }
    if (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
    {
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut names = Vec::new();
        let mut chars = inner.chars().peekable();
        while let Some(&c) = chars.peek() {
            if c.is_whitespace() || c == ',' {
                chars.next();
                continue;
            }
            names.push(parse_py_string(&mut chars)?);
            skip_ws(&mut chars);
            if chars.peek() == Some(&',') {
                chars.next();
            }
        }
        return normalize_model_names(names);
    }
    Err(EngineError::msg(
        "Model ONNX thiếu metadata names (hãy xuất model bằng Ultralytics).",
    ))
}

fn skip_ws(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
        } else {
            break;
        }
    }
}

fn parse_py_token(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> EngineResult<String> {
    skip_ws(chars);
    if matches!(chars.peek(), Some('\'' | '"')) {
        return parse_py_string(chars);
    }
    let mut buf = String::new();
    while let Some(&c) = chars.peek() {
        if c == ':' || c == ',' || c.is_whitespace() {
            break;
        }
        buf.push(c);
        chars.next();
    }
    Ok(buf)
}

fn parse_py_string(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> EngineResult<String> {
    skip_ws(chars);
    let quote = match chars.next() {
        Some(q @ ('\'' | '"')) => q,
        _ => {
            return Err(EngineError::msg(
                "Danh sách names trong model phải có ít nhất một tên class hợp lệ.",
            ));
        }
    };
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == quote {
            return Ok(out);
        }
        if c == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '\\' => out.push('\\'),
                    '\'' => out.push('\''),
                    '"' => out.push('"'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            }
        } else {
            out.push(c);
        }
    }
    Err(EngineError::msg(
        "Danh sách names trong model phải có ít nhất một tên class hợp lệ.",
    ))
}

fn names_from_json(v: &Value) -> EngineResult<Vec<String>> {
    match v {
        Value::Object(map) => {
            let mut indexed: BTreeMap<i64, String> = BTreeMap::new();
            for (k, val) in map {
                let id: i64 = k.parse().map_err(|_| {
                    EngineError::msg("Tên class trong model phải dùng ID số nguyên liên tục từ 0.")
                })?;
                let s = val.as_str().ok_or_else(|| {
                    EngineError::msg(
                        "Danh sách names trong model phải có ít nhất một tên class hợp lệ.",
                    )
                })?;
                indexed.insert(id, s.to_string());
            }
            let expected: Vec<i64> = (0..indexed.len() as i64).collect();
            let actual: Vec<i64> = indexed.keys().copied().collect();
            if actual != expected {
                return Err(EngineError::msg("ID class trong model phải liên tục từ 0."));
            }
            normalize_model_names(indexed.into_values().collect())
        }
        Value::Array(arr) => {
            let mut names = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    EngineError::msg(
                        "Danh sách names trong model phải có ít nhất một tên class hợp lệ.",
                    )
                })?;
                names.push(s.to_string());
            }
            normalize_model_names(names)
        }
        _ => Err(EngineError::msg(
            "Model ONNX thiếu metadata names (hãy xuất model bằng Ultralytics).",
        )),
    }
}

fn normalize_model_names(names: Vec<String>) -> EngineResult<Vec<String>> {
    if names.is_empty() {
        return Err(EngineError::msg(
            "Danh sách names trong model phải có ít nhất một tên class hợp lệ.",
        ));
    }
    let mut normalized = Vec::with_capacity(names.len());
    let mut seen = HashSet::with_capacity(names.len());
    for n in names {
        let t = n.trim();
        if t.is_empty() {
            return Err(EngineError::msg(
                "Danh sách names trong model phải có ít nhất một tên class hợp lệ.",
            ));
        }
        if !seen.insert(t.to_lowercase()) {
            return Err(EngineError::msg("Tên class trong model bị trùng nhau."));
        }
        normalized.push(t.to_string());
    }
    Ok(normalized)
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub class_names: Vec<String>,
    pub input_name: String,
    pub input_height: usize,
    pub input_width: usize,
    pub input_float16: bool,
    pub end2end: bool,
    pub output_shape: Vec<i64>,
    pub architecture: String,
    pub model_label: String,
    pub ultralytics_version: Option<String>,
}

fn ort_env() -> EngineResult<&'static ort::environment::Environment> {
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    match ENV.get_or_init(|| ort::init().build().map_err(|e| e.to_string())) {
        Ok(env) => Ok(env),
        Err(msg) => Err(EngineError::msg(format!(
            "Không khởi tạo được ONNX Runtime: {msg}"
        ))),
    }
}

fn open_gpu_session(path: &Path) -> EngineResult<Session> {
    if let Some(message) = gpu_error() {
        return Err(EngineError::msg(message));
    }
    let env = ort_env()?;
    let mut builder = Session::builder(env)
        .map_err(|e| EngineError::msg(format!("Không tạo được phiên ONNX Runtime: {e}")))?
        .with_memory_pattern(false)
        .map_err(|e| EngineError::msg(format!("Không cấu hình được DirectML: {e}")))?
        .with_parallel_execution(false)
        .map_err(|e| {
            EngineError::msg(format!("Không cấu hình được chế độ thực thi DirectML: {e}"))
        })?
        .with_config_entry("session.disable_cpu_ep_fallback", "1")
        .map_err(|e| EngineError::msg(format!("Không tắt được CPU fallback: {e}")))?
        .with_execution_providers([DirectML::default().build().error_on_failure()])
        .map_err(|e| EngineError::msg(format!("Không bật được DirectML: {e}")))?;

    builder.commit_from_file(path).map_err(|err| {
        let msg = err.to_string();
        if msg.contains("fallback to CPU EP has been explicitly disabled") {
            EngineError::msg(
                "Model có phần không chạy được trên GPU (DirectML) và FrameForge không chạy model bằng CPU. \
                 Hãy xuất lại ONNX không dùng end2end (Ultralytics `end2end=False`), ví dụ `best_320.onnx` \
                 thay cho `best_320_end2end.onnx`.",
            )
        } else {
            EngineError::msg(format!("GPU (DirectML) không chạy được model ONNX này: {msg}"))
        }
    })
}

pub fn inspect_session(session: &Session) -> EngineResult<ModelInfo> {
    let meta = session
        .metadata()
        .map_err(|e| EngineError::msg(format!("Không đọc được metadata model ONNX: {e}")))?;

    let task_raw = meta.custom("task").unwrap_or_default();
    let task = task_raw.trim().trim_matches('\'').trim_matches('"');
    if task != "detect" {
        return Err(EngineError::msg(
            "Chỉ hỗ trợ model ONNX object detection xuất từ Ultralytics (task = detect).",
        ));
    }

    let names_raw = meta.custom("names").ok_or_else(|| {
        EngineError::msg("Model ONNX thiếu metadata names (hãy xuất model bằng Ultralytics).")
    })?;
    let class_names = parse_py_names(&names_raw)?;

    let inputs = session.inputs();
    if inputs.len() != 1 {
        return Err(EngineError::msg("Model ONNX phải có đúng một đầu vào ảnh."));
    }
    let inp = &inputs[0];
    let (input_float16, dims) = match inp.dtype() {
        ValueType::Tensor { ty, shape, .. } => {
            let is_fp16 = match ty {
                TensorElementType::Float32 => false,
                TensorElementType::Float16 => true,
                _ => {
                    return Err(EngineError::msg(
                        "Đầu vào model phải là float32 hoặc float16.",
                    ));
                }
            };
            let d: Vec<i64> = shape.iter().copied().collect();
            (is_fp16, d)
        }
        _ => {
            return Err(EngineError::msg(
                "Đầu vào model phải có kích thước cố định [1, 3, H, W]; xuất lại với dynamic=False.",
            ));
        }
    };

    if dims.len() != 4 || dims[1] <= 0 || dims[2] <= 0 || dims[3] <= 0 {
        return Err(EngineError::msg(
            "Đầu vào model phải có kích thước cố định [1, 3, H, W]; xuất lại với dynamic=False.",
        ));
    }
    if dims[0] > 0 && dims[0] != 1 {
        return Err(EngineError::msg("Model ONNX phải nhận batch 1."));
    }
    let channels = dims[1] as usize;
    let height = dims[2] as usize;
    let width = dims[3] as usize;
    if channels != 3
        || !(32..=MAX_INPUT_SIDE).contains(&height)
        || !(32..=MAX_INPUT_SIDE).contains(&width)
    {
        return Err(EngineError::msg(
            "Đầu vào model phải là ảnh 3 kênh, cạnh 32–2048 px.",
        ));
    }

    let outputs = session.outputs();
    if outputs.is_empty() {
        return Err(EngineError::msg("Model ONNX không có đầu ra."));
    }
    let output_shape: Vec<i64> = match outputs[0].dtype() {
        ValueType::Tensor { shape, .. } => shape.iter().copied().collect(),
        _ => {
            return Err(EngineError::msg(
                "Đầu ra model không phải dạng detection của Ultralytics.",
            ));
        }
    };
    let end2end_raw = meta.custom("end2end").unwrap_or_default();
    let end2end = end2end_raw.trim().eq_ignore_ascii_case("true");
    if output_shape.len() != 3 {
        return Err(EngineError::msg(
            "Đầu ra model không phải dạng detection của Ultralytics.",
        ));
    }
    if end2end {
        if output_shape[2] != 6 {
            return Err(EngineError::msg("Đầu ra end2end phải có dạng [1, N, 6]."));
        }
    } else if output_shape[1] > 0 && output_shape[1] != (4 + class_names.len() as i64) {
        return Err(EngineError::msg(format!(
            "Đầu ra model có {} kênh, không khớp 4 + {} class.",
            output_shape[1],
            class_names.len()
        )));
    }

    let desc = meta.custom("description").unwrap_or_default();
    let architecture = desc_model_re()
        .captures(&desc)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_lowercase())
        .unwrap_or_else(|| "onnx".to_string());
    let model_label = if let Some(rest) = architecture.strip_prefix("yolov") {
        format!("YOLOv{rest}")
    } else if let Some(rest) = architecture.strip_prefix("yolo") {
        format!("YOLO{rest}")
    } else {
        architecture.to_uppercase()
    };

    Ok(ModelInfo {
        class_names,
        input_name: inp.name().to_string(),
        input_height: height,
        input_width: width,
        input_float16,
        end2end,
        output_shape,
        architecture,
        model_label,
        ultralytics_version: meta.custom("version"),
    })
}

pub fn inspect_model(path: &Path) -> EngineResult<ModelInfo> {
    let session = open_gpu_session(path)?;
    inspect_session(&session)
}

fn letterbox_rgb(img: &RgbImage, target_h: u32, target_w: u32) -> (RgbImage, f64, f64, f64) {
    let (sw, sh) = img.dimensions();
    let ratio = (target_h as f64 / sh as f64).min(target_w as f64 / sw as f64);
    let rw = ((sw as f64 * ratio).round() as u32).max(1);
    let rh = ((sh as f64 * ratio).round() as u32).max(1);
    let pad_x = (target_w as f64 - rw as f64) / 2.0;
    let pad_y = (target_h as f64 - rh as f64) / 2.0;

    let resized = if (rw, rh) != (sw, sh) {
        imageops::resize(img, rw, rh, imageops::FilterType::Triangle)
    } else {
        img.clone()
    };
    let top = (pad_y - 0.1).round().max(0.0) as u32;
    let left = (pad_x - 0.1).round().max(0.0) as u32;
    let mut padded = RgbImage::from_pixel(target_w, target_h, Rgb([114, 114, 114]));
    imageops::overlay(&mut padded, &resized, left as i64, top as i64);
    (padded, ratio, left as f64, top as f64)
}

fn iou_xyxy(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn nms_per_class(
    candidates: &[([f64; 4], f64, i64)],
    iou_threshold: f64,
    max_det: usize,
) -> Vec<usize> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        candidates[b]
            .1
            .total_cmp(&candidates[a].1)
            .then_with(|| a.cmp(&b))
    });

    let mut kept: Vec<usize> = Vec::new();
    for idx in order {
        let (box_i, _, cls_i) = candidates[idx];
        let suppressed = kept.iter().any(|&k| {
            let (box_k, _, cls_k) = candidates[k];
            cls_k == cls_i && iou_xyxy(box_i, box_k) > iou_threshold
        });
        if !suppressed {
            kept.push(idx);
            if kept.len() >= max_det {
                break;
            }
        }
    }
    kept
}

pub struct RawDetection {
    pub bbox_xyxy: [f64; 4],
    pub confidence: f64,
    pub class_id: i64,
}

pub struct ImagePrediction {
    pub orig_width: u32,
    pub orig_height: u32,
    pub detections: Vec<RawDetection>,
}

pub struct OnnxDetector {
    session: Session,
    pub info: ModelInfo,
    pub device: String,
    output_name: String,
}

enum PreparedTensor {
    F32(Array4<f32>),
    F16(Array4<f16>),
}

struct PreparedInput {
    orig_width: u32,
    orig_height: u32,
    ratio: f64,
    left: f64,
    top: f64,
    tensor: PreparedTensor,
}

fn prepare_rgb_input(
    img: &RgbImage,
    h: usize,
    w: usize,
    input_float16: bool,
) -> EngineResult<PreparedInput> {
    let (sw, sh) = img.dimensions();
    let (padded, ratio, left, top) = letterbox_rgb(img, h as u32, w as u32);
    let raw = padded.as_raw();
    let hw = h * w;
    let tensor = if input_float16 {
        let mut data = vec![f16::ZERO; 3 * hw];
        for i in 0..hw {
            data[i] = f16::from_f32(raw[i * 3] as f32 / 255.0);
            data[hw + i] = f16::from_f32(raw[i * 3 + 1] as f32 / 255.0);
            data[2 * hw + i] = f16::from_f32(raw[i * 3 + 2] as f32 / 255.0);
        }
        let arr = Array4::from_shape_vec((1, 3, h, w), data)
            .map_err(|e| EngineError::msg(format!("Lỗi tạo tensor đầu vào: {e}")))?;
        PreparedTensor::F16(arr)
    } else {
        let mut data = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            data[i] = raw[i * 3] as f32 / 255.0;
            data[hw + i] = raw[i * 3 + 1] as f32 / 255.0;
            data[2 * hw + i] = raw[i * 3 + 2] as f32 / 255.0;
        }
        let arr = Array4::from_shape_vec((1, 3, h, w), data)
            .map_err(|e| EngineError::msg(format!("Lỗi tạo tensor đầu vào: {e}")))?;
        PreparedTensor::F32(arr)
    };
    Ok(PreparedInput {
        orig_width: sw,
        orig_height: sh,
        ratio,
        left,
        top,
        tensor,
    })
}

impl OnnxDetector {
    pub fn load(path: &Path) -> EngineResult<Self> {
        let session = open_gpu_session(path)?;
        let info = inspect_session(&session)?;
        let output_name = session.outputs()[0].name().to_string();
        Ok(Self {
            session,
            info,
            device: GPU_DEVICE.to_string(),
            output_name,
        })
    }

    fn run_prepared(
        &mut self,
        prepared: PreparedInput,
    ) -> EngineResult<(Vec<f32>, Vec<usize>, f64, f64, f64)> {
        let PreparedInput {
            ratio,
            left,
            top,
            tensor,
            ..
        } = prepared;
        let outputs = match tensor {
            PreparedTensor::F16(arr) => {
                let t = Tensor::from_array(arr)
                    .map_err(|e| EngineError::msg(format!("Lỗi tạo tensor ONNX: {e}")))?;
                self.session
                    .run(ort::inputs![self.info.input_name.as_str() => t])
                    .map_err(|e| EngineError::msg(format!("Inference thất bại: {e}")))?
            }
            PreparedTensor::F32(arr) => {
                let t = Tensor::from_array(arr)
                    .map_err(|e| EngineError::msg(format!("Lỗi tạo tensor ONNX: {e}")))?;
                self.session
                    .run(ort::inputs![self.info.input_name.as_str() => t])
                    .map_err(|e| EngineError::msg(format!("Inference thất bại: {e}")))?
            }
        };

        let out_val = outputs
            .get(self.output_name.as_str())
            .ok_or_else(|| EngineError::msg("Model ONNX không trả về đầu ra."))?;

        if let Ok((shape, slice)) = out_val.try_extract_tensor::<f32>() {
            let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
            Ok((slice.to_vec(), dims, ratio, left, top))
        } else if let Ok((shape, slice)) = out_val.try_extract_tensor::<f16>() {
            let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
            let vec_f32: Vec<f32> = slice.iter().map(|v| v.to_f32()).collect();
            Ok((vec_f32, dims, ratio, left, top))
        } else {
            Err(EngineError::msg(
                "Đầu ra model ONNX không phải float32/float16.",
            ))
        }
    }

    fn detect_prepared(
        &mut self,
        prepared: PreparedInput,
        confidence: f64,
        iou: f64,
        classes: Option<&[i64]>,
        max_det: usize,
    ) -> EngineResult<ImagePrediction> {
        let sw = prepared.orig_width;
        let sh = prepared.orig_height;
        let (flat, dims, ratio, left, top) = self.run_prepared(prepared)?;
        if dims.len() != 3 || dims[0] < 1 {
            return Err(EngineError::msg("Đầu ra model không hợp lệ."));
        }
        let d1 = dims[1];
        let d2 = dims[2];

        let mut raw_cands: Vec<([f64; 4], f64, i64)> = Vec::new();
        if self.info.end2end {
            // [1, N, 6] => x1, y1, x2, y2, score, class_id
            for i in 0..d1 {
                let base = i * d2;
                let score = flat[base + 4] as f64;
                if !score.is_finite() || score < confidence {
                    continue;
                }
                let cls_f = flat[base + 5] as f64;
                let cls_id = cls_f.round() as i64;
                if let Some(sel) = classes {
                    if !sel.contains(&cls_id) {
                        continue;
                    }
                }
                let b = [
                    flat[base] as f64,
                    flat[base + 1] as f64,
                    flat[base + 2] as f64,
                    flat[base + 3] as f64,
                ];
                raw_cands.push((b, score, cls_id));
            }
            raw_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            raw_cands.truncate(max_det);
        } else {
            // [1, 4 + nc, anchors]
            let nc = d1.saturating_sub(4);
            let anchors = d2;
            let mut pre_nms: Vec<([f64; 4], f64, i64)> = Vec::new();
            for a in 0..anchors {
                let mut best_cls = 0usize;
                let mut best_score = f32::NEG_INFINITY;
                for c in 0..nc {
                    let s = flat[(4 + c) * anchors + a];
                    if s > best_score {
                        best_score = s;
                        best_cls = c;
                    }
                }
                let score = best_score as f64;
                if !score.is_finite() || score < confidence {
                    continue;
                }
                let cls_id = best_cls as i64;
                if let Some(sel) = classes {
                    if !sel.contains(&cls_id) {
                        continue;
                    }
                }
                let cx = flat[a] as f64;
                let cy = flat[anchors + a] as f64;
                let bw = flat[2 * anchors + a] as f64;
                let bh = flat[3 * anchors + a] as f64;
                let b = [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0];
                pre_nms.push((b, score, cls_id));
            }
            let keep = nms_per_class(&pre_nms, iou, max_det);
            for k in keep {
                raw_cands.push(pre_nms[k]);
            }
        }

        let sw_f = sw as f64;
        let sh_f = sh as f64;
        let mut detections = Vec::with_capacity(raw_cands.len());
        for (b, score, cls_id) in raw_cands {
            let x1 = ((b[0] - left) / ratio).clamp(0.0, sw_f);
            let y1 = ((b[1] - top) / ratio).clamp(0.0, sh_f);
            let x2 = ((b[2] - left) / ratio).clamp(0.0, sw_f);
            let y2 = ((b[3] - top) / ratio).clamp(0.0, sh_f);
            if x2 > x1 && y2 > y1 {
                detections.push(RawDetection {
                    bbox_xyxy: [x1, y1, x2, y2],
                    confidence: score,
                    class_id: cls_id,
                });
            }
        }

        Ok(ImagePrediction {
            orig_width: sw,
            orig_height: sh,
            detections,
        })
    }

    pub fn detect(
        &mut self,
        img: &RgbImage,
        confidence: f64,
        iou: f64,
        classes: Option<&[i64]>,
        max_det: usize,
    ) -> EngineResult<ImagePrediction> {
        let prepared = prepare_rgb_input(
            img,
            self.info.input_height,
            self.info.input_width,
            self.info.input_float16,
        )?;
        self.detect_prepared(prepared, confidence, iou, classes, max_det)
    }

    pub fn predict_paths(
        &mut self,
        paths: &[std::path::PathBuf],
        conf: f64,
        iou: f64,
        classes: Option<&[i64]>,
        max_det: usize,
    ) -> EngineResult<Vec<ImagePrediction>> {
        let h = self.info.input_height;
        let w = self.info.input_width;
        let is_fp16 = self.info.input_float16;

        let load_one = |p: &std::path::PathBuf| -> EngineResult<PreparedInput> {
            let img = read_rgb_image(p).ok_or_else(|| {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                EngineError::msg(format!("Không đọc được ảnh inference: {name}"))
            })?;
            prepare_rgb_input(&img, h, w, is_fp16)
        };

        if paths.len() <= 1 {
            let mut out = Vec::with_capacity(paths.len());
            for p in paths {
                out.push(self.detect_prepared(load_one(p)?, conf, iou, classes, max_det)?);
            }
            return Ok(out);
        }

        // Overlap CPU decode + letterbox preprocessing (parallel sub-batches) with GPU DirectML execution.
        let mut out = Vec::with_capacity(paths.len());
        std::thread::scope(|scope| -> EngineResult<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<EngineResult<PreparedInput>>(8);
            scope.spawn(move || {
                for sub in paths.chunks(4) {
                    let prepared: Vec<EngineResult<PreparedInput>> =
                        sub.par_iter().map(load_one).collect();
                    for item in prepared {
                        if tx.send(item).is_err() {
                            return;
                        }
                    }
                }
            });
            for item in rx {
                out.push(self.detect_prepared(item?, conf, iou, classes, max_det)?);
            }
            Ok(())
        })?;
        Ok(out)
    }
}
