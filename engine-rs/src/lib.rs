pub mod box_rules;
pub mod dataset;
pub mod deletion;
pub mod error;
pub mod inference;
pub mod labelme;
pub mod media;
pub mod models;
pub mod onnx_detector;
pub mod project_annotations;
pub mod project_schema;
pub mod project_store;
pub mod relocate;
pub mod review;
pub mod session;
pub mod sidecar;
pub mod similarity;
pub mod util;
pub mod video;

use std::io::{self, BufRead, Write};

use serde_json::{Map, Value, json};

use crate::error::{EngineError, EngineResult};

pub type ProgressFn<'a> = &'a mut dyn FnMut(Value);

pub const SUPPORTED_COMMANDS: &[&str] = &[
    "health",
    "inspect_sources",
    "preview_frame",
    "preview_center_crop",
    "image_thumbnails",
    "extract_frames",
    "create_project",
    "save_project",
    "save_annotations",
    "save_ai_suggestions",
    "set_project_classes",
    "delete_images",
    "relocate_images",
    "review_images",
    "import_images",
    "import_labelme_folder",
    "review_ai_negative_candidate",
    "load_project",
    "save_session",
    "load_session",
    "inference_capabilities",
    "list_models",
    "delete_model",
    "import_yolo_checkpoint",
    "predict_crops",
    "auto_label_project",
    "validate_dataset",
    "export_yolo_dataset",
];

const READS_SIDECARS: &[&str] = &[
    "load_project",
    "validate_dataset",
    "export_yolo_dataset",
    "auto_label_project",
    "review_images",
    "set_project_classes",
];

const WRITES_ONE_SIDECAR: &[&str] = &[
    "save_annotations",
    "save_ai_suggestions",
    "review_ai_negative_candidate",
];

const WRITES_ALL_SIDECARS: &[&str] = &["save_project", "review_images"];

pub fn handle_health() -> Value {
    json!({
        "status": "ok",
        "engine": "FrameForge Engine",
        "runtime": "rust",
        "engine_version": env!("CARGO_PKG_VERSION"),
        "capabilities": [
            "health",
            "inspect_sources",
            "preview_frame",
            "preview_center_crop",
            "image_thumbnails",
            "extract_frames",
            "save_annotations",
            "ai_annotation_review",
            "dataset_validation",
            "yolo_export",
            "project_persistence",
            "project_class_schema",
            "inference_capabilities",
            "yolo11n_inference",
            "project_batch_inference",
            "candidate_negative_review",
            "model_registry",
            "trusted_model_import",
            "session_recovery"
        ]
    })
}

fn req_str<'a>(args: &'a Map<String, Value>, key: &str) -> EngineResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::MissingField(key.to_string()))
}

fn req_val<'a>(args: &'a Map<String, Value>, key: &str) -> EngineResult<&'a Value> {
    args.get(key)
        .ok_or_else(|| EngineError::MissingField(key.to_string()))
}

fn opt_f64(args: &Map<String, Value>, key: &str, default: f64) -> EngineResult<f64> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) if v.is_boolean() => Err(EngineError::msg(format!("Tham số {key} không hợp lệ."))),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| EngineError::msg(format!("Tham số {key} không hợp lệ."))),
    }
}

fn opt_i64(args: &Map<String, Value>, key: &str, default: i64) -> EngineResult<i64> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) if v.is_boolean() => Err(EngineError::msg(format!("Tham số {key} không hợp lệ."))),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| EngineError::msg(format!("Tham số {key} không hợp lệ."))),
    }
}

fn opt_bool(args: &Map<String, Value>, key: &str, default: bool) -> EngineResult<bool> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(EngineError::msg(format!("Tham số {key} không hợp lệ."))),
    }
}

fn dispatch(
    cmd: &str,
    args: &Map<String, Value>,
    progress: Option<ProgressFn<'_>>,
) -> EngineResult<Value> {
    if READS_SIDECARS.contains(&cmd) {
        let path = req_str(args, "path")?;
        sidecar::sync_project(path, None, &[])?;
    }

    let mut result = match cmd {
        "health" => Ok(handle_health()),
        "inspect_sources" => {
            let paths: Vec<String> = args
                .get("paths")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            Ok(media::inspect_sources(&paths))
        }
        "preview_frame" => {
            let path = req_str(args, "path")?;
            let frame_index = opt_i64(args, "frame_index", 0)?;
            let lossless = args.get("lossless").and_then(Value::as_bool) == Some(true);
            media::preview_frame(path, frame_index, 1600, lossless)
        }
        "preview_center_crop" => {
            let path = req_str(args, "path")?;
            let frame_index = opt_i64(args, "frame_index", 0)?;
            let width = req_val(args, "width")?
                .as_i64()
                .ok_or_else(|| EngineError::msg("Chiều rộng crop không hợp lệ."))?;
            let height = req_val(args, "height")?
                .as_i64()
                .ok_or_else(|| EngineError::msg("Chiều cao crop không hợp lệ."))?;
            media::preview_center_crop(path, frame_index, width, height, 1600)
        }
        "image_thumbnails" => media::image_thumbnails(args.get("paths").unwrap_or(&Value::Null)),
        "extract_frames" => {
            let paths: Vec<String> = args
                .get("paths")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let output_dir = req_str(args, "output_dir")?;
            let options = args
                .get("options")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            media::extract_frames(&paths, output_dir, &options, progress)
        }
        "create_project" => {
            let path = req_str(args, "path")?;
            let name = args
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("Dự án mới");
            project_store::create_project(path, name)
        }
        "save_project" => {
            let path = req_str(args, "path")?;
            let project = req_val(args, "project")?;
            project_store::save_project(path, project)
        }
        "save_annotations" => {
            let path = req_str(args, "path")?;
            let image_path = req_str(args, "image_path")?;
            let annotations = req_val(args, "annotations")?;
            let status = req_str(args, "status")?;
            let fp = req_str(args, "image_fingerprint")?;
            project_annotations::save_annotations(path, image_path, annotations, status, fp)
        }
        "save_ai_suggestions" => {
            let path = req_str(args, "path")?;
            let image_path = req_str(args, "image_path")?;
            let predictions = req_val(args, "predictions")?;
            let fp = req_str(args, "image_fingerprint")?;
            let ckpt = req_str(args, "checkpoint")?;
            let replace = args.get("replace").and_then(Value::as_bool) == Some(true);
            project_annotations::save_ai_suggestions(
                path,
                image_path,
                predictions,
                fp,
                ckpt,
                args.get("skipped_large_objects"),
                replace,
            )
        }
        "set_project_classes" => {
            let path = req_str(args, "path")?;
            let class_names = req_val(args, "class_names")?;
            let mut res = project_store::set_project_classes(path, class_names)?;
            let added: Vec<String> = res
                .as_object_mut()
                .and_then(|o| o.remove("added_class_names"))
                .and_then(|v| v.as_array().cloned())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            if !added.is_empty() {
                let synced = sidecar::sync_project(path, None, &added)?;
                if synced
                    .get("read_images")
                    .and_then(Value::as_array)
                    .map(|a| !a.is_empty())
                    .unwrap_or(false)
                {
                    let loaded = project_store::load_project(path)?;
                    if let Some(obj) = res.as_object_mut() {
                        obj.insert("images".into(), loaded["images"].clone());
                    }
                }
            }
            Ok(res)
        }
        "delete_images" => {
            let path = req_str(args, "path")?;
            let image_paths = req_val(args, "image_paths")?;
            deletion::delete_images(path, image_paths)
        }
        "relocate_images" => {
            let path = req_str(args, "path")?;
            let root = args.get("root").and_then(Value::as_str);
            relocate::relocate_images(path, root)
        }
        "review_images" => {
            let path = req_str(args, "path")?;
            let image_paths = req_val(args, "image_paths")?;
            review::review_images(path, image_paths)
        }
        "import_images" => {
            let path = req_str(args, "path")?;
            let paths = req_val(args, "paths")?;
            let mark_reviewed = opt_bool(args, "mark_reviewed", false)?;
            let dry_run = opt_bool(args, "dry_run", false)?;
            labelme::import_images(path, paths, mark_reviewed, dry_run)
        }
        "import_labelme_folder" => {
            let path = req_str(args, "path")?;
            let folder = req_str(args, "folder")?;
            let mark_reviewed = opt_bool(args, "mark_reviewed", false)?;
            labelme::import_labelme_folder(path, folder, mark_reviewed)
        }
        "review_ai_negative_candidate" => {
            let path = req_str(args, "path")?;
            let cand_id = req_str(args, "candidate_id")?;
            let action = req_str(args, "action")?;
            let fp = args.get("image_fingerprint").and_then(Value::as_str);
            project_annotations::review_ai_negative_candidate(path, cand_id, action, fp)
        }
        "load_project" => {
            let path = req_str(args, "path")?;
            let compact = opt_bool(args, "compact", false)?;
            project_store::load_project_wire(path, compact)
        }
        "save_session" => {
            let project = req_val(args, "project")?;
            let session_val = req_val(args, "session")?;
            session::save_session(project, session_val)
        }
        "load_session" => session::load_session(),
        "inference_capabilities" => Ok(models::inference_capabilities()),
        "list_models" => models::list_models(),
        "delete_model" => models::delete_model(args.get("run_id").and_then(Value::as_str)),
        "import_yolo_checkpoint" => models::import_yolo_checkpoint(
            args.get("path").and_then(Value::as_str),
            args.get("trust_source").and_then(Value::as_bool),
        ),
        "predict_crops" => {
            let ckpt = req_str(args, "checkpoint")?;
            let images = req_val(args, "images")?;
            inference::predict_crops(
                ckpt,
                images,
                args.get("confidence_threshold"),
                args.get("iou_threshold"),
                args.get("class_ids"),
                args.get("cancel_file"),
                progress,
            )
        }
        "auto_label_project" => {
            let path = req_str(args, "path")?;
            let ckpt = req_str(args, "checkpoint")?;
            let replace = args.get("replace").and_then(Value::as_bool) == Some(true);
            let res = inference::auto_label_project(
                path,
                ckpt,
                args.get("confidence_threshold"),
                args.get("iou_threshold"),
                args.get("cancel_file"),
                progress,
                replace,
            );
            let _ = sidecar::write_project(path, None);
            res
        }
        "validate_dataset" => {
            let path = req_str(args, "path")?;
            let split_mode = args
                .get("split_mode")
                .and_then(Value::as_str)
                .unwrap_or("source");
            let train_ratio = opt_f64(args, "train_ratio", 0.8)?;
            let val_ratio = opt_f64(args, "val_ratio", 0.1)?;
            let test_ratio = opt_f64(args, "test_ratio", 0.1)?;
            let seed = opt_i64(args, "seed", 42)?;
            let segment_seconds = opt_f64(args, "segment_seconds", 30.0)?;
            let negative_ratio = opt_f64(args, "negative_ratio", 0.1)?;
            dataset::validate_dataset(
                path,
                split_mode,
                train_ratio,
                val_ratio,
                test_ratio,
                seed,
                segment_seconds,
                negative_ratio,
                args.get("required_class_ids"),
            )
        }
        "export_yolo_dataset" => {
            let path = req_str(args, "path")?;
            let output_dir = req_str(args, "output_dir")?;
            let split_mode = args
                .get("split_mode")
                .and_then(Value::as_str)
                .unwrap_or("source");
            let train_ratio = opt_f64(args, "train_ratio", 0.8)?;
            let val_ratio = opt_f64(args, "val_ratio", 0.1)?;
            let test_ratio = opt_f64(args, "test_ratio", 0.1)?;
            let seed = opt_i64(args, "seed", 42)?;
            let segment_seconds = opt_f64(args, "segment_seconds", 30.0)?;
            let negative_ratio = opt_f64(args, "negative_ratio", 0.1)?;
            dataset::export_yolo_dataset(
                path,
                output_dir,
                split_mode,
                train_ratio,
                val_ratio,
                test_ratio,
                seed,
                segment_seconds,
                negative_ratio,
                args.get("required_class_ids"),
            )
        }
        _ => unreachable!(),
    }?;

    let written = if WRITES_ONE_SIDECAR.contains(&cmd) {
        let path = req_str(args, "path")?;
        let target_img = result
            .get("image_path")
            .and_then(Value::as_str)
            .or_else(|| args.get("image_path").and_then(Value::as_str))
            .map(|s| vec![s.to_string()]);
        Some(sidecar::write_project(path, target_img.as_deref())?)
    } else if WRITES_ALL_SIDECARS.contains(&cmd)
        || (cmd == "set_project_classes"
            && result.get("preserved_class_ids").and_then(Value::as_bool) == Some(false))
    {
        let path = req_str(args, "path")?;
        Some(sidecar::write_project(path, None)?)
    } else {
        None
    };

    if let Some(w) = written {
        if let Some(errs) = w.get("errors").and_then(Value::as_array) {
            if !errs.is_empty() {
                if let Some(obj) = result.as_object_mut() {
                    obj.insert("json_errors".into(), Value::Array(errs.clone()));
                }
            }
        }
    }

    Ok(result)
}

/// Serves the JSON-lines protocol until `input` ends. Progress lines are
/// `{"id", "ok": true, "event": {...}}`; the final line of a request has no `event`.
pub fn serve_json_lines<R: BufRead, W: Write>(input: R, mut output: W) -> io::Result<()> {
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(&line) {
            Ok(request) => {
                let request_id = request.get("id").cloned().unwrap_or(Value::Null);
                let mut emit_progress = |event: Value| {
                    let message = json!({ "id": request_id, "ok": true, "event": event });
                    let _ = writeln!(output, "{message}");
                    let _ = output.flush();
                };
                handle_request(request, Some(&mut emit_progress))
            }
            Err(err) => {
                eprintln!("Invalid JSON request: {err}");
                json!({
                    "id": Value::Null,
                    "ok": false,
                    "error": { "code": "invalid_json", "message": "Request is not valid JSON." }
                })
            }
        };
        writeln!(output, "{response}")?;
        output.flush()?;
    }
    Ok(())
}

pub fn handle_request(request: Value, progress: Option<ProgressFn<'_>>) -> Value {
    let Some(obj) = request.as_object() else {
        return json!({
            "id": Value::Null,
            "ok": false,
            "error": { "code": "invalid_request", "message": "Request must be a JSON object." }
        });
    };

    let request_id = obj.get("id").cloned().unwrap_or(Value::Null);
    let command = obj.get("command").and_then(Value::as_str);

    if command == Some("health") {
        return json!({ "id": request_id, "ok": true, "data": handle_health() });
    }

    let arguments = match obj.get("arguments") {
        None => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            return json!({
                "id": request_id,
                "ok": false,
                "error": { "code": "invalid_arguments", "message": "Arguments must be a JSON object." }
            });
        }
    };

    let Some(cmd) = command else {
        return json!({
            "id": request_id,
            "ok": false,
            "error": {
                "code": "unknown_command",
                "message": format!("Supported commands: {}.", SUPPORTED_COMMANDS.join(", "))
            }
        });
    };

    if !SUPPORTED_COMMANDS.contains(&cmd) {
        return json!({
            "id": request_id,
            "ok": false,
            "error": {
                "code": "unknown_command",
                "message": format!("Supported commands: {}.", SUPPORTED_COMMANDS.join(", "))
            }
        });
    }

    match dispatch(cmd, &arguments, progress) {
        Ok(data) => json!({ "id": request_id, "ok": true, "data": data }),
        Err(err) => json!({
            "id": request_id,
            "ok": false,
            "error": { "code": "processing_error", "message": err.to_string() }
        }),
    }
}
