#![allow(clippy::type_complexity)]

pub mod box_rules;
mod dataset;
mod deletion;
mod error;
mod inference;
mod labelme;
pub mod media;
mod models;
mod onnx_detector;
mod project_annotations;
mod project_schema;
pub mod project_store;
mod relocate;
mod review;
pub mod sidecar;
mod similarity;
pub mod util;
mod video;
pub mod workspace;

use std::io::{self, BufRead, Write};

use serde_json::{Map, Value, json};

use crate::error::{EngineError, EngineResult};

pub type ProgressFn<'a> = &'a mut dyn FnMut(Value);

pub const SUPPORTED_COMMANDS: &[&str] = &[
    "health",
    "inspect_sources",
    "extract_frames",
    "open_workspace",
    "sync_workspace",
    "save_workspace",
    "create_project",
    "save_project",
    "save_annotations",
    "save_ai_suggestions",
    "set_project_classes",
    "delete_images",
    "review_images",
    "import_images",
    "review_ai_negative_candidate",
    "load_project",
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
    })
}

/// The strings of a JSON array; anything else in it is skipped.
pub(crate) fn str_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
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
        Some(v) if v.is_boolean() => Err(EngineError::msg(format!("Giá trị {key} không đúng."))),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| EngineError::msg(format!("Giá trị {key} không đúng."))),
    }
}

fn opt_i64(args: &Map<String, Value>, key: &str, default: i64) -> EngineResult<i64> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) if v.is_boolean() => Err(EngineError::msg(format!("Giá trị {key} không đúng."))),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| EngineError::msg(format!("Giá trị {key} không đúng."))),
    }
}

fn opt_bool(args: &Map<String, Value>, key: &str, default: bool) -> EngineResult<bool> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(EngineError::msg(format!("Giá trị {key} không đúng."))),
    }
}

fn reborrow<'a>(progress: &'a mut Option<ProgressFn<'_>>) -> Option<ProgressFn<'a>> {
    match progress {
        Some(report) => Some(&mut **report),
        None => None,
    }
}

fn dispatch(
    cmd: &str,
    args: &Map<String, Value>,
    mut progress: Option<ProgressFn<'_>>,
) -> EngineResult<Value> {
    if READS_SIDECARS.contains(&cmd) {
        let path = req_str(args, "path")?;
        sidecar::sync_project(path, None, &[])?;
    }

    let mut result = match cmd {
        "health" => Ok(handle_health()),
        "inspect_sources" => {
            let paths = str_list(args.get("paths"));
            Ok(media::inspect_sources(&paths))
        }
        "extract_frames" => {
            let paths = str_list(args.get("paths"));
            let output_dir = req_str(args, "output_dir")?;
            let options = args
                .get("options")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let cancel_file = inference::cancel_path(args.get("cancel_file"))?;
            let others: Vec<String> = args
                .get("other_sources")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            media::extract_frames(
                &paths,
                &others,
                output_dir,
                &options,
                cancel_file,
                reborrow(&mut progress),
            )
        }
        "open_workspace" => workspace::open_workspace(req_str(args, "path")?),
        "sync_workspace" => {
            let path = req_str(args, "path")?;
            workspace::sync_workspace(path, opt_bool(args, "labels", true)?)
        }
        "save_workspace" => workspace::save_workspace(
            req_str(args, "path")?,
            req_val(args, "settings")?,
            req_val(args, "sources")?,
        ),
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
            let added = res
                .as_object_mut()
                .and_then(|o| o.remove("added_class_names"));
            let added = str_list(added.as_ref());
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
        "review_ai_negative_candidate" => {
            let path = req_str(args, "path")?;
            let cand_id = req_str(args, "candidate_id")?;
            let action = req_str(args, "action")?;
            let fp = args.get("image_fingerprint").and_then(Value::as_str);
            project_annotations::review_ai_negative_candidate(path, cand_id, action, fp)
        }
        "load_project" => {
            let path = req_str(args, "path")?;
            project_store::load_project(path)
        }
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
                reborrow(&mut progress),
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
                reborrow(&mut progress),
                replace,
            );
            let _ = sidecar::write_project(path, None, None);
            res
        }
        "validate_dataset" => {
            let path = req_str(args, "path")?;
            dataset::validate_dataset(path, &dataset::DatasetOptions::from_args(args)?)
        }
        "export_yolo_dataset" => {
            let path = req_str(args, "path")?;
            let output_dir = req_str(args, "output_dir")?;
            let options = dataset::DatasetOptions::from_args(args)?;
            dataset::export_yolo_dataset(path, output_dir, &options)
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
        Some(sidecar::write_project(path, target_img.as_deref(), None)?)
    } else if WRITES_ALL_SIDECARS.contains(&cmd)
        || (cmd == "set_project_classes"
            && result.get("preserved_class_ids").and_then(Value::as_bool) == Some(false))
    {
        let path = req_str(args, "path")?;
        Some(sidecar::write_project(path, None, progress)?)
    } else {
        None
    };

    if let Some(w) = written
        && let Some(errs) = w.get("errors").and_then(Value::as_array)
        && !errs.is_empty()
        && let Some(obj) = result.as_object_mut()
    {
        obj.insert("json_errors".into(), Value::Array(errs.clone()));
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
