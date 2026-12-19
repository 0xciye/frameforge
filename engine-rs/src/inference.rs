use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use image::RgbImage;
use serde_json::{Map, Value, json};

use crate::ProgressFn;
use crate::box_rules::{ObjectBox, redundant_boxes};
use crate::error::{EngineError, EngineResult};
use crate::media::is_image_ext;
use crate::models::{MODEL_SUFFIX, inference_capabilities, verified_checkpoint_record};
use crate::onnx_detector::{ImagePrediction, OnnxDetector};
use crate::project_annotations::{BatchItem, save_ai_suggestions_batch};
use crate::project_store::project_images_for_inference;
use crate::util::{app_data_dir, has_ext, resolve_existing, resolve_path, sha256_bytes};

pub const MAX_INFERENCE_IMAGES: usize = 500;
pub const DEFAULT_CONFIDENCE_THRESHOLD: f64 = 0.35;
pub const DEFAULT_IOU_THRESHOLD: f64 = 0.7;
pub const INFERENCE_BATCH_SIZE: usize = 16;
pub const MAX_DETECTIONS_PER_IMAGE: usize = 300;
pub const CLIPPED_BOX_EDGE_MARGIN_PX: f64 = 1.0;
pub const PROJECT_PERSIST_BATCH_SIZE: usize = 64;
pub const MAX_PROJECT_INFERENCE_IMAGES: usize = 100_000;

fn names_in_order(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::Object(map)) => {
            let mut ordered = BTreeMap::new();
            for (k, v) in map {
                let Ok(id) = k.parse::<i64>() else {
                    return Vec::new();
                };
                let Some(s) = v.as_str().filter(|s| !s.trim().is_empty()) else {
                    return Vec::new();
                };
                ordered.insert(id, s.to_string());
            }
            let expected: Vec<i64> = (0..ordered.len() as i64).collect();
            let actual: Vec<i64> = ordered.keys().copied().collect();
            if actual != expected {
                return Vec::new();
            }
            ordered.into_values().collect()
        }
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let Some(s) = v.as_str().filter(|s| !s.trim().is_empty()) else {
                    return Vec::new();
                };
                out.push(s.to_string());
            }
            out
        }
        _ => Vec::new(),
    }
}

pub(crate) fn cancel_path(value: Option<&Value>) -> EngineResult<Option<PathBuf>> {
    let Some(v) = value else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    let Some(s) = v.as_str().filter(|s| !s.is_empty()) else {
        return Err(EngineError::msg("Cancel marker không hợp lệ."));
    };
    let allowed_parent = app_data_dir().join("inference").join("cancel");
    fs::create_dir_all(&allowed_parent)?;
    let allowed_canon = dunce::canonicalize(&allowed_parent).unwrap_or(allowed_parent);
    let candidate = resolve_path(s)?;
    if candidate.parent() != Some(allowed_canon.as_path()) {
        return Err(EngineError::msg(
            "Cancel marker nằm ngoài thư mục điều khiển của FrameForge.",
        ));
    }
    Ok(Some(candidate))
}

fn drop_duplicate_boxes(items: Vec<Value>, class_names: &[String]) -> Vec<Value> {
    let boxes: Vec<ObjectBox> = items.iter().map(prediction_box).collect();
    let drop = redundant_boxes(&boxes, class_names);
    let mut kept: Vec<Value> = items
        .into_iter()
        .zip(drop)
        .filter_map(|(item, drop)| (!drop).then_some(item))
        .collect();
    kept.sort_by(|a, b| {
        let ca = a["confidence"].as_f64().unwrap_or(0.0);
        let cb = b["confidence"].as_f64().unwrap_or(0.0);
        cb.total_cmp(&ca)
    });
    kept
}

fn prediction_box(item: &Value) -> ObjectBox {
    let coord = |i: usize| item["bbox_xyxy"][i].as_f64().unwrap_or(0.0);
    ObjectBox {
        class_id: item["class_id"].as_i64().unwrap_or(-1),
        bbox: [coord(0), coord(1), coord(2), coord(3)],
        confidence: Some(item["confidence"].as_f64().unwrap_or(0.0)),
    }
}

fn decode_batch(
    predictions: &[ImagePrediction],
    paths: &[PathBuf],
    expected_names: &[String],
    confidence: f64,
    selected_classes: Option<&[i64]>,
) -> EngineResult<Vec<Value>> {
    if predictions.len() != paths.len() {
        return Err(EngineError::msg(
            "Model trả về số kết quả không khớp số ảnh đầu vào.",
        ));
    }
    let mut results = Vec::with_capacity(paths.len());
    for (path, pred) in paths.iter().zip(predictions.iter()) {
        let w = pred.orig_width as f64;
        let h = pred.orig_height as f64;
        let mut items = Vec::new();
        let mut skipped_large = 0i64;
        for det in &pred.detections {
            if !det.confidence.is_finite() || det.confidence < confidence {
                continue;
            }
            if det.class_id < 0 || (det.class_id as usize) >= expected_names.len() {
                return Err(EngineError::msg(
                    "YOLO trả về class ID ngoài schema của checkpoint.",
                ));
            }
            if let Some(sel) = selected_classes {
                if !sel.contains(&det.class_id) {
                    continue;
                }
            }
            let [x1, y1, x2, y2] = det.bbox_xyxy;
            if ![x1, y1, x2, y2].iter().all(|v| v.is_finite())
                || !(0.0 <= x1 && x1 < x2 && x2 <= w && 0.0 <= y1 && y1 < y2 && y2 <= h)
            {
                return Err(EngineError::msg(
                    "YOLO trả về bounding box ngoài pixel bounds của ảnh.",
                ));
            }
            if x1 <= CLIPPED_BOX_EDGE_MARGIN_PX
                || y1 <= CLIPPED_BOX_EDGE_MARGIN_PX
                || w - x2 <= CLIPPED_BOX_EDGE_MARGIN_PX
                || h - y2 <= CLIPPED_BOX_EDGE_MARGIN_PX
            {
                skipped_large += 1;
                continue;
            }
            items.push(json!({
                "class_id": det.class_id,
                "class_name": expected_names[det.class_id as usize],
                "confidence": det.confidence,
                "bbox_xyxy": [x1, y1, x2, y2],
            }));
        }
        results.push(json!({
            "image_path": path.to_string_lossy(),
            "width": pred.orig_width,
            "height": pred.orig_height,
            "predictions": drop_duplicate_boxes(items, expected_names),
            "skipped_large_objects": skipped_large,
        }));
    }
    Ok(results)
}

fn parse_unit_float(
    val: Option<&Value>,
    default: f64,
    err_num: &str,
    err_range: &str,
) -> EngineResult<f64> {
    let f = match val {
        None => default,
        Some(v) if v.is_boolean() => return Err(EngineError::msg(err_num)),
        Some(v) => v.as_f64().ok_or_else(|| EngineError::msg(err_num))?,
    };
    if !f.is_finite() || !(0.0..=1.0).contains(&f) {
        return Err(EngineError::msg(err_range));
    }
    Ok(f)
}

fn parse_confidence(value: Option<&Value>) -> EngineResult<f64> {
    parse_unit_float(
        value,
        DEFAULT_CONFIDENCE_THRESHOLD,
        "Confidence threshold phải là số từ 0 đến 1.",
        "Confidence threshold phải nằm trong khoảng 0–1.",
    )
}

struct VerifiedModel {
    checkpoint: PathBuf,
    /// Registry record of the checkpoint.
    run: Map<String, Value>,
    class_names: Vec<String>,
}

fn verified_model(checkpoint_value: &str) -> EngineResult<VerifiedModel> {
    if checkpoint_value.is_empty() {
        return Err(EngineError::msg("Chọn checkpoint YOLO đã đăng ký."));
    }
    let checkpoint = resolve_existing(checkpoint_value)
        .map_err(|_| EngineError::msg("Checkpoint không tồn tại."))?;
    if !checkpoint.is_file() || !has_ext(&checkpoint, MODEL_SUFFIX) {
        return Err(EngineError::msg(
            "Inference chỉ nhận model `.onnx` nội bộ đã xác minh.",
        ));
    }
    let run = verified_checkpoint_record(&checkpoint)?.ok_or_else(|| {
        EngineError::msg(
            "Checkpoint chưa được xác minh trong registry FrameForge hoặc checksum đã thay đổi.",
        )
    })?;
    let class_names = names_in_order(run.get("class_names"));
    if class_names.is_empty() {
        return Err(EngineError::msg(
            "Checkpoint thiếu schema class hợp lệ trong registry.",
        ));
    }
    Ok(VerifiedModel {
        checkpoint,
        run,
        class_names,
    })
}

/// What the GPU offers, or why inference cannot run.
fn require_gpu() -> EngineResult<Value> {
    let caps = inference_capabilities();
    if caps.get("available").and_then(Value::as_bool) != Some(true) {
        let msg = caps
            .get("gpu_error")
            .and_then(Value::as_str)
            .unwrap_or("Không có GPU DirectML để chạy inference.");
        return Err(EngineError::msg(msg));
    }
    Ok(caps)
}

/// Tells whether a picture shows an object, so extraction can leave out the others.
pub(crate) struct ObjectFilter {
    detector: OnnxDetector,
    confidence: f64,
    /// `None` accepts every class of the model.
    class_ids: Option<Vec<i64>>,
}

impl ObjectFilter {
    /// `None` when the extraction options leave the filter off.
    pub(crate) fn from_options(options: &Map<String, Value>) -> EngineResult<Option<Self>> {
        if options.get("ai_filter").and_then(Value::as_bool) != Some(true) {
            return Ok(None);
        }
        let confidence = parse_confidence(options.get("ai_confidence"))?;
        let model = verified_model(
            options
                .get("ai_checkpoint")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        )?;
        let class_ids = wanted_classes(options.get("ai_class_names"), &model.class_names)?;
        require_gpu()?;
        Ok(Some(Self {
            detector: load_verified_detector(&model.checkpoint, &model.class_names)?,
            confidence,
            class_ids,
        }))
    }

    /// Objects cut off by the picture's edge count too: the picture is not empty.
    pub(crate) fn shows_object(&mut self, image: &RgbImage) -> EngineResult<bool> {
        let found = self.detector.detect(
            image,
            self.confidence,
            DEFAULT_IOU_THRESHOLD,
            self.class_ids.as_deref(),
            1,
        )?;
        Ok(!found.detections.is_empty())
    }
}

/// Class IDs of the named classes; naming none means any class.
fn wanted_classes(value: Option<&Value>, known: &[String]) -> EngineResult<Option<Vec<i64>>> {
    let names = match value {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(names)) => names,
        Some(_) => return Err(EngineError::msg("Danh sách lớp để lọc AI không hợp lệ.")),
    };
    let ids = names
        .iter()
        .map(|name| {
            known
                .iter()
                .position(|known| Some(known.as_str()) == name.as_str())
                .map(|id| id as i64)
                .ok_or_else(|| {
                    EngineError::msg(format!(
                        "Model không có lớp {}.",
                        name.as_str().unwrap_or("đã chọn")
                    ))
                })
        })
        .collect::<EngineResult<Vec<i64>>>()?;
    Ok((!ids.is_empty()).then_some(ids))
}

fn load_verified_detector(
    checkpoint: &Path,
    expected_names: &[String],
) -> EngineResult<OnnxDetector> {
    let detector = OnnxDetector::load(checkpoint)?;
    if detector.info.class_names != expected_names {
        return Err(EngineError::msg(
            "Schema class trong model không khớp registry; dừng inference để tránh sai class ID.",
        ));
    }
    Ok(detector)
}

struct CachedDetector {
    checkpoint: PathBuf,
    checkpoint_sha256: String,
    detector: OnnxDetector,
}

/// Last detector used by `predict_crops`, so a worker that stays alive answers the next image
/// without reloading the model. The key is the checksum verified for the current request.
static LAST_DETECTOR: Mutex<Option<CachedDetector>> = Mutex::new(None);

fn take_cached_detector(
    checkpoint: &Path,
    checkpoint_sha256: &str,
    expected_names: &[String],
) -> Option<OnnxDetector> {
    let cached = LAST_DETECTOR.lock().ok()?.take()?;
    (cached.checkpoint == checkpoint
        && cached.checkpoint_sha256 == checkpoint_sha256
        && cached.detector.info.class_names == expected_names)
        .then_some(cached.detector)
}

pub fn predict_crops(
    checkpoint_value: &str,
    image_values: &Value,
    confidence_val: Option<&Value>,
    iou_val: Option<&Value>,
    class_ids_val: Option<&Value>,
    cancel_file_val: Option<&Value>,
    mut progress: Option<ProgressFn<'_>>,
) -> EngineResult<Value> {
    let VerifiedModel {
        checkpoint,
        run,
        class_names: expected_names,
    } = verified_model(checkpoint_value)?;

    let confidence = parse_confidence(confidence_val)?;
    let iou = parse_unit_float(
        iou_val,
        DEFAULT_IOU_THRESHOLD,
        "NMS IoU phải là số từ 0 đến 1.",
        "NMS IoU phải nằm trong khoảng 0–1.",
    )?;

    let Some(img_arr) = image_values.as_array() else {
        return Err(EngineError::msg(format!(
            "Inference nhận từ 1 đến {MAX_INFERENCE_IMAGES} ảnh mỗi lượt."
        )));
    };
    if img_arr.is_empty() || img_arr.len() > MAX_INFERENCE_IMAGES {
        return Err(EngineError::msg(format!(
            "Inference nhận từ 1 đến {MAX_INFERENCE_IMAGES} ảnh mỗi lượt."
        )));
    }
    let mut paths = Vec::with_capacity(img_arr.len());
    let mut seen = HashSet::new();
    for v in img_arr {
        let Some(s) = v.as_str().filter(|s| !s.is_empty()) else {
            return Err(EngineError::msg("Đường dẫn ảnh inference không hợp lệ."));
        };
        let p = resolve_existing(s)
            .map_err(|_| EngineError::msg(format!("Không tìm thấy ảnh inference: {s}")))?;
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !p.is_file() || !is_image_ext(&p) {
            return Err(EngineError::msg(format!(
                "Inference chỉ nhận ảnh được hỗ trợ: {name}"
            )));
        }
        if fs::metadata(&p)?.len() == 0 {
            return Err(EngineError::msg(format!("Ảnh inference rỗng: {name}")));
        }
        if !seen.insert(p.clone()) {
            return Err(EngineError::msg(
                "Danh sách ảnh inference không được trùng đường dẫn.",
            ));
        }
        paths.push(p);
    }

    let selected_classes: Option<Vec<i64>> = match class_ids_val {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) => {
            if arr.len() > expected_names.len() {
                return Err(EngineError::msg("Bộ lọc class inference không hợp lệ."));
            }
            let mut out = Vec::with_capacity(arr.len());
            let mut set = HashSet::new();
            for item in arr {
                let Some(cid) = item.as_i64().filter(|_| !item.is_boolean()) else {
                    return Err(EngineError::msg("Class ID phải là số nguyên."));
                };
                if cid < 0 || (cid as usize) >= expected_names.len() {
                    return Err(EngineError::msg(
                        "Class ID nằm ngoài schema của checkpoint.",
                    ));
                }
                if !set.insert(cid) {
                    return Err(EngineError::msg("Danh sách class ID không được trùng."));
                }
                out.push(cid);
            }
            if out.is_empty() { None } else { Some(out) }
        }
        _ => return Err(EngineError::msg("Bộ lọc class inference không hợp lệ.")),
    };

    let cpath = cancel_path(cancel_file_val)?;
    require_gpu()?;

    let run_id = run["run_id"].as_str().unwrap_or("").to_string();
    let ckpt_sha = run["checkpoint_sha256"].as_str().unwrap_or("").to_string();
    let mut detector = match take_cached_detector(&checkpoint, &ckpt_sha, &expected_names) {
        Some(cached) => cached,
        None => load_verified_detector(&checkpoint, &expected_names)?,
    };
    let device = detector.device.clone();

    if let Some(cb) = progress.as_mut() {
        cb(json!({
            "stage": "inference_started",
            "total_images": paths.len(),
            "checkpoint_run_id": run_id,
            "device_selected": device,
        }));
    }

    let mut results = Vec::new();
    let mut cancelled = false;
    for chunk in paths.chunks(INFERENCE_BATCH_SIZE) {
        if cpath.as_ref().map(|p| p.exists()).unwrap_or(false) {
            cancelled = true;
            break;
        }
        let raw_preds = detector.predict_paths(
            chunk,
            (confidence - 1e-9).max(0.0),
            iou,
            selected_classes.as_deref(),
            MAX_DETECTIONS_PER_IMAGE,
        )?;
        if cpath.as_ref().map(|p| p.exists()).unwrap_or(false) {
            cancelled = true;
            break;
        }
        let decoded = decode_batch(
            &raw_preds,
            chunk,
            &expected_names,
            confidence,
            selected_classes.as_deref(),
        )?;
        results.extend(decoded);
        if let Some(cb) = progress.as_mut() {
            cb(json!({
                "stage": "inference_batch_completed",
                "completed_images": results.len(),
                "total_images": paths.len(),
            }));
        }
    }

    if let Ok(mut slot) = LAST_DETECTOR.lock() {
        *slot = Some(CachedDetector {
            checkpoint,
            checkpoint_sha256: ckpt_sha.clone(),
            detector,
        });
    }

    if let Some(cb) = progress.as_mut() {
        cb(json!({
            "stage": if cancelled { "inference_cancelled" } else { "inference_completed" },
            "completed_images": results.len(),
            "total_images": paths.len(),
        }));
    }

    let skipped_total: i64 = results
        .iter()
        .map(|r| r["skipped_large_objects"].as_i64().unwrap_or(0))
        .sum();
    Ok(json!({
        "status": if cancelled { "cancelled" } else { "completed" },
        "checkpoint_run_id": run_id,
        "checkpoint_sha256": ckpt_sha,
        "confidence_threshold": confidence,
        "iou_threshold": iou,
        "device_actual": device,
        "processed_images": results.len(),
        "total_images": paths.len(),
        "skipped_large_objects": skipped_total,
        "results": results,
    }))
}

pub fn auto_label_project(
    project_path: &str,
    checkpoint_value: &str,
    confidence_val: Option<&Value>,
    iou_val: Option<&Value>,
    cancel_file_val: Option<&Value>,
    mut progress: Option<ProgressFn<'_>>,
    replace: bool,
) -> EngineResult<Value> {
    let VerifiedModel {
        checkpoint,
        run,
        class_names: expected_names,
    } = verified_model(checkpoint_value)?;
    let confidence = parse_confidence(confidence_val)?;
    let iou = parse_unit_float(
        iou_val,
        DEFAULT_IOU_THRESHOLD,
        "NMS IoU phải là số từ 0 đến 1.",
        "NMS IoU phải nằm trong khoảng 0–1.",
    )?;

    let project = project_images_for_inference(project_path, replace)?;
    let proj_classes: Vec<String> = project["class_names"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    if proj_classes != expected_names {
        return Err(EngineError::msg(
            "Schema class của checkpoint không khớp với dự án.",
        ));
    }
    let proj_images = project["images"].as_array().cloned().unwrap_or_default();
    if proj_images.len() > MAX_PROJECT_INFERENCE_IMAGES {
        return Err(EngineError::msg(
            "Dự án vượt giới hạn 100.000 ảnh cho một lượt inference.",
        ));
    }

    let cpath = cancel_path(cancel_file_val)?;
    let caps = require_gpu()?;
    let mut device = caps["preferred_device"]
        .as_str()
        .unwrap_or("directml")
        .to_string();
    let run_id = run["run_id"].as_str().unwrap_or("").to_string();
    let ckpt_sha = run["checkpoint_sha256"].as_str().unwrap_or("").to_string();

    struct Row {
        path: PathBuf,
        fingerprint: String,
        width: u32,
        height: u32,
    }

    let mut image_rows = Vec::new();
    let mut skipped_changed = 0usize;
    let mut skipped_attempted = 0usize;

    for item in &proj_images {
        let pstr = item["path"].as_str().unwrap_or("");
        let Ok(p) = resolve_existing(pstr) else {
            skipped_changed += 1;
            continue;
        };
        if !p.is_file() || !is_image_ext(&p) {
            skipped_changed += 1;
            continue;
        }
        let Ok(bytes) = fs::read(&p) else {
            skipped_changed += 1;
            continue;
        };
        let fp = sha256_bytes(&bytes);
        if !replace {
            let attempted = item["inference_attempts"]
                .as_array()
                .map(|arr| {
                    arr.iter().any(|pair| {
                        pair.as_array()
                            .map(|a| {
                                a.len() == 2
                                    && a[0].as_str() == Some(ckpt_sha.as_str())
                                    && a[1].as_str() == Some(fp.as_str())
                            })
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false);
            if attempted {
                skipped_attempted += 1;
                continue;
            }
        }
        image_rows.push(Row {
            path: p,
            fingerprint: fp,
            width: item["width"].as_u64().unwrap_or(0) as u32,
            height: item["height"].as_u64().unwrap_or(0) as u32,
        });
    }

    if let Some(cb) = progress.as_mut() {
        cb(json!({
            "stage": "project_inference_started",
            "total_images": proj_images.len(),
            "eligible_images": image_rows.len(),
            "checkpoint_run_id": run_id,
            "device_selected": device,
        }));
    }

    if image_rows.is_empty() {
        if let Some(cb) = progress.as_mut() {
            cb(json!({
                "stage": "project_inference_completed",
                "completed_images": 0,
                "total_images": 0,
            }));
        }
        return Ok(json!({
            "status": "completed",
            "checkpoint_run_id": run_id,
            "checkpoint_sha256": ckpt_sha,
            "device_actual": device,
            "total_images": 0,
            "processed_images": 0,
            "images_with_detections": 0,
            "candidate_negative_count": 0,
            "annotation_count": 0,
            "skipped_large_objects": 0,
            "skipped_changed": skipped_changed,
            "skipped_duplicate": 0,
            "skipped_attempted": skipped_attempted,
        }));
    }

    let mut detector = load_verified_detector(&checkpoint, &expected_names)?;
    device = detector.device.clone();

    let ckpt_meta = fs::metadata(&checkpoint)?;
    let ckpt_sig = (
        ckpt_meta.len(),
        ckpt_meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0),
    );

    let mut processed_images = 0usize;
    let mut images_with_detections = 0usize;
    let mut candidate_negative_count = 0usize;
    let mut annotation_count = 0usize;
    let mut skipped_duplicate = 0usize;
    let mut skipped_large_objects = 0i64;
    let mut completed = 0usize;
    let mut pending: Vec<BatchItem> = Vec::new();

    macro_rules! persist_pending {
        () => {
            if !pending.is_empty() {
                let cur_meta = fs::metadata(&checkpoint)
                    .map_err(|_| EngineError::msg("Checkpoint biến mất trong lúc inference."))?;
                let cur_sig = (
                    cur_meta.len(),
                    cur_meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos())
                        .unwrap_or(0),
                );
                if cur_sig != ckpt_sig {
                    return Err(EngineError::msg(
                        "Checkpoint đã thay đổi trong lúc inference; dừng để tránh sai provenance.",
                    ));
                }
                let saved = save_ai_suggestions_batch(
                    project_path,
                    &pending,
                    &run_id,
                    &ckpt_sha,
                    &expected_names,
                    replace,
                )?;
                processed_images += saved.processed_images;
                images_with_detections += saved.images_with_detections;
                candidate_negative_count += saved.candidate_negative_count;
                annotation_count += saved.annotation_count;
                skipped_duplicate += saved.skipped_duplicate;
                skipped_large_objects += saved.skipped_large_objects;
                skipped_changed += saved.skipped_changed;
                pending.clear();
                if let Some(cb) = progress.as_mut() {
                    cb(json!({
                        "stage": "project_inference_saved",
                        "completed_images": completed,
                        "total_images": proj_images.len(),
                        "saved_images": processed_images,
                    }));
                }
            }
        };
    }

    let mut cancelled = false;
    for chunk in image_rows.chunks(INFERENCE_BATCH_SIZE) {
        if cpath.as_ref().map(|p| p.exists()).unwrap_or(false) {
            cancelled = true;
            break;
        }
        let batch_paths: Vec<PathBuf> = chunk.iter().map(|r| r.path.clone()).collect();
        let raw_preds = detector.predict_paths(
            &batch_paths,
            (confidence - 1e-9).max(0.0),
            iou,
            None,
            MAX_DETECTIONS_PER_IMAGE,
        )?;
        let decoded = decode_batch(&raw_preds, &batch_paths, &expected_names, confidence, None)?;
        for (row, res) in chunk.iter().zip(decoded.into_iter()) {
            completed += 1;
            let rw = res["width"].as_u64().unwrap_or(0) as u32;
            let rh = res["height"].as_u64().unwrap_or(0) as u32;
            if rw != row.width || rh != row.height {
                skipped_changed += 1;
                continue;
            }
            pending.push(BatchItem {
                image_path: row.path.to_string_lossy().into_owned(),
                image_fingerprint: row.fingerprint.clone(),
                predictions: res["predictions"].as_array().cloned().unwrap_or_default(),
                skipped_large_objects: res["skipped_large_objects"].as_i64().unwrap_or(0),
            });
            if pending.len() >= PROJECT_PERSIST_BATCH_SIZE {
                persist_pending!();
            }
        }
        if let Some(cb) = progress.as_mut() {
            cb(json!({
                "stage": "project_inference_batch_completed",
                "completed_images": completed,
                "total_images": proj_images.len(),
            }));
        }
        if cpath.as_ref().map(|p| p.exists()).unwrap_or(false) {
            cancelled = true;
            break;
        }
    }

    persist_pending!();

    if let Some(cb) = progress.as_mut() {
        cb(json!({
            "stage": if cancelled { "project_inference_cancelled" } else { "project_inference_completed" },
            "completed_images": completed,
            "total_images": proj_images.len(),
        }));
    }

    Ok(json!({
        "status": if cancelled { "cancelled" } else { "completed" },
        "checkpoint_run_id": run_id,
        "checkpoint_sha256": ckpt_sha,
        "device_actual": device,
        "total_images": proj_images.len(),
        "processed_images": processed_images,
        "images_with_detections": images_with_detections,
        "candidate_negative_count": candidate_negative_count,
        "annotation_count": annotation_count,
        "skipped_large_objects": skipped_large_objects,
        "skipped_duplicate": skipped_duplicate,
        "skipped_changed": skipped_changed,
        "skipped_attempted": skipped_attempted,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_filter_classes_are_named_and_none_means_any() {
        let known = ["body".to_owned(), "head".to_owned()];
        assert_eq!(wanted_classes(None, &known).unwrap(), None);
        assert_eq!(wanted_classes(Some(&json!([])), &known).unwrap(), None);
        assert_eq!(
            wanted_classes(Some(&json!(["head"])), &known).unwrap(),
            Some(vec![1])
        );
        assert!(wanted_classes(Some(&json!(["flash"])), &known).is_err());
    }
}
