use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use rusqlite::{Connection, params};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::error::{EngineError, EngineResult};
use crate::onnx_detector::{
    GPU_DEVICE, GPU_PROVIDER, available_providers, gpu_error, inspect_model, onnxruntime_version,
};
use crate::util::{app_data_dir, has_ext, resolve_existing, utc_now_iso};

pub const MAX_IMPORTED_CHECKPOINT_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const MODEL_SUFFIX: &str = ".onnx";
pub const MODEL_FORMAT: &str = "onnx";

fn model_root() -> EngineResult<PathBuf> {
    let root = app_data_dir().join("training");
    fs::create_dir_all(&root)?;
    Ok(root)
}

fn registry_connection() -> EngineResult<Connection> {
    let path = model_root()?.join("registry.sqlite3");
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_secs(30))?;
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE IF NOT EXISTS training_runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT NOT NULL,
            image_size INTEGER NOT NULL,
            checkpoint_path TEXT,
            checkpoint_sha256 TEXT,
            record_json TEXT NOT NULL
         );",
    )?;
    Ok(conn)
}

fn persist_run(record: &Map<String, Value>) -> EngineResult<()> {
    let conn = registry_connection()?;
    let now = utc_now_iso();
    let run_id = record.get("run_id").and_then(Value::as_str).unwrap_or("");
    let created_at = record
        .get("created_at")
        .and_then(Value::as_str)
        .unwrap_or(&now);
    let status = record
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("completed");
    let image_size = record
        .get("requested_imgsz")
        .and_then(Value::as_i64)
        .unwrap_or(640);
    let checkpoint_path = record.get("checkpoint_path").and_then(Value::as_str);
    let checkpoint_sha256 = record.get("checkpoint_sha256").and_then(Value::as_str);
    let record_json = serde_json::to_string(&Value::Object(record.clone()))?;

    conn.execute(
        "INSERT INTO training_runs (
            run_id, created_at, updated_at, status, image_size,
            checkpoint_path, checkpoint_sha256, record_json
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
        ON CONFLICT(run_id) DO UPDATE SET
            updated_at=excluded.updated_at,
            status=excluded.status,
            checkpoint_path=excluded.checkpoint_path,
            checkpoint_sha256=excluded.checkpoint_sha256,
            record_json=excluded.record_json",
        params![
            run_id,
            created_at,
            now,
            status,
            image_size,
            checkpoint_path,
            checkpoint_sha256,
            record_json
        ],
    )?;
    Ok(())
}

fn sha256_file_bounded(path: &Path, max_bytes: Option<u64>) -> EngineResult<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if let Some(limit) = max_bytes {
            if total > limit {
                return Err(EngineError::msg("Tệp vượt giới hạn kích thước cho phép."));
            }
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn is_trusted_model_record(record: &Map<String, Value>, checkpoint: &Path) -> bool {
    if record.get("source").and_then(Value::as_str) == Some("external_discovery")
        || record.get("checkpoint_trusted").and_then(Value::as_bool) == Some(false)
    {
        return false;
    }
    if record.get("format").and_then(Value::as_str) != Some(MODEL_FORMAT)
        || record.get("task").and_then(Value::as_str) != Some("detect")
    {
        return false;
    }
    if !has_ext(checkpoint, MODEL_SUFFIX) {
        return false;
    }
    if record
        .get("queue_id")
        .and_then(Value::as_str)
        .map(|s| s.is_empty())
        .unwrap_or(true)
    {
        return false;
    }
    if !matches!(
        record.get("status").and_then(Value::as_str),
        Some("completed" | "cancelled")
    ) {
        return false;
    }
    let Some(out_str) = record
        .get("output_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    let Ok(out_dir) = resolve_existing(out_str) else {
        return false;
    };
    out_dir.is_dir() && checkpoint.starts_with(&out_dir)
}

pub fn verified_checkpoint_record(checkpoint: &Path) -> EngineResult<Option<Map<String, Value>>> {
    let conn = registry_connection()?;
    let mut stmt = conn.prepare(
        "SELECT run_id, status, checkpoint_path, checkpoint_sha256, record_json FROM training_runs",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, Option<String>>(2)?,
            r.get::<_, Option<String>>(3)?,
            r.get::<_, String>(4)?,
        ))
    })?;

    for row in rows {
        let (run_id, row_status, path_opt, reg_sha_opt, rec_json) = row?;
        let Some(path_str) = path_opt else { continue };
        let Ok(reg_path) = resolve_existing(&path_str) else {
            continue;
        };
        if reg_path != checkpoint {
            continue;
        }
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(&rec_json) else {
            continue;
        };
        if !matches!(row_status.as_str(), "completed" | "cancelled")
            || record.get("status").and_then(Value::as_str) != Some(row_status.as_str())
            || record.get("run_id").and_then(Value::as_str) != Some(run_id.as_str())
        {
            continue;
        }
        let Some(rec_path_str) = record.get("checkpoint_path").and_then(Value::as_str) else {
            continue;
        };
        let Ok(rec_path) = resolve_existing(rec_path_str) else {
            continue;
        };
        if rec_path != reg_path {
            continue;
        }
        if !is_trusted_model_record(&record, &reg_path) {
            continue;
        }
        let Some(rec_sha) = record.get("checkpoint_sha256").and_then(Value::as_str) else {
            continue;
        };
        let Some(reg_sha) = reg_sha_opt.as_deref() else {
            continue;
        };
        if rec_sha != reg_sha {
            continue;
        }
        if sha256_file_bounded(&reg_path, None).ok().as_deref() != Some(rec_sha) {
            continue;
        }
        return Ok(Some(record));
    }
    Ok(None)
}

pub fn inference_capabilities() -> Value {
    let providers = available_providers();
    let gpu = providers.iter().any(|p| p == GPU_PROVIDER);
    let mut res = Map::new();
    res.insert("available".into(), json!(gpu));
    res.insert("missing_packages".into(), json!([]));
    res.insert("install_command".into(), json!(""));
    res.insert("engine_version".into(), json!(env!("CARGO_PKG_VERSION")));
    res.insert("onnxruntime_version".into(), json!(onnxruntime_version()));
    res.insert("providers".into(), json!(providers));
    res.insert("devices".into(), json!({ GPU_DEVICE: gpu }));
    res.insert(
        "preferred_device".into(),
        if gpu { json!(GPU_DEVICE) } else { Value::Null },
    );
    if let Some(message) = gpu_error() {
        res.insert("gpu_error".into(), json!(message));
    }
    Value::Object(res)
}

pub fn import_yolo_checkpoint(
    path_value: Option<&str>,
    trust_source: Option<bool>,
) -> EngineResult<Value> {
    if trust_source != Some(true) {
        return Err(EngineError::msg(
            "Hãy xác nhận bạn tin cậy nguồn model trước khi nạp tệp `.onnx`.",
        ));
    }
    let Some(pv) = path_value.filter(|s| !s.is_empty()) else {
        return Err(EngineError::msg("Chọn tệp model YOLO `.onnx`."));
    };
    let source =
        resolve_existing(pv).map_err(|_| EngineError::msg("Không tìm thấy model đã chọn."))?;
    if !source.is_file() || !has_ext(&source, MODEL_SUFFIX) {
        return Err(EngineError::msg(
            "Chỉ nhận model YOLO detection dạng `.onnx` (xuất từ Ultralytics).",
        ));
    }
    let source_size = fs::metadata(&source)?.len();
    if source_size == 0 || source_size > MAX_IMPORTED_CHECKPOINT_BYTES {
        return Err(EngineError::msg(
            "Model phải có kích thước lớn hơn 0 và không vượt quá 2 GiB.",
        ));
    }
    let source_sha256 = sha256_file_bounded(&source, Some(MAX_IMPORTED_CHECKPOINT_BYTES))?;
    let run_id = Uuid::new_v4().to_string();
    let display_name: String = source
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .trim()
        .chars()
        .take(120)
        .collect();

    let import_root = model_root()?.join("imported");
    fs::create_dir_all(&import_root)?;
    let run_dir = import_root.join(&run_id);
    let weights_dir = run_dir.join("weights");
    fs::create_dir_all(&weights_dir)?;
    let temporary = weights_dir.join(format!(".model-{}.partial.onnx", Uuid::new_v4().simple()));
    let checkpoint = weights_dir.join("model.onnx");

    let import_res = (|| -> EngineResult<Value> {
        {
            let mut input = File::open(&source)?;
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            let mut hasher = Sha256::new();
            let mut copied = 0u64;
            let mut buf = vec![0u8; 1024 * 1024];
            loop {
                let n = input.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                copied += n as u64;
                if copied > MAX_IMPORTED_CHECKPOINT_BYTES {
                    return Err(EngineError::msg(
                        "Model vượt quá giới hạn 2 GiB trong khi sao chép.",
                    ));
                }
                hasher.update(&buf[..n]);
                output.write_all(&buf[..n])?;
            }
            output.flush()?;
            let copied_sha = hex::encode(hasher.finalize());
            if copied != source_size
                || copied_sha != source_sha256
                || sha256_file_bounded(&source, Some(MAX_IMPORTED_CHECKPOINT_BYTES))?
                    != source_sha256
            {
                return Err(EngineError::msg(
                    "Checksum nguồn hoặc bản sao model không khớp.",
                ));
            }
        }

        let info = inspect_model(&temporary)?;

        if sha256_file_bounded(&temporary, Some(MAX_IMPORTED_CHECKPOINT_BYTES))? != source_sha256 {
            return Err(EngineError::msg(
                "Bản sao model thay đổi trong khi xác minh; hãy nhập lại tệp.",
            ));
        }
        fs::rename(&temporary, &checkpoint)?;
        let imgsz = info.input_height.max(info.input_width) as i64;
        let now = utc_now_iso();
        let final_display = if display_name.is_empty() {
            info.model_label.clone()
        } else {
            display_name.clone()
        };
        let record_val = json!({
            "run_id": run_id,
            "source": "frameforge_import",
            "checkpoint_trusted": true,
            "queue_id": format!("import-{run_id}"),
            "created_at": now,
            "imported_at": now,
            "completed_at": now,
            "status": "completed",
            "format": MODEL_FORMAT,
            "model": info.model_label,
            "architecture": info.architecture,
            "task": "detect",
            "display_name": final_display,
            "requested_imgsz": imgsz,
            "effective_imgsz": imgsz,
            "input_height": info.input_height,
            "input_width": info.input_width,
            "end2end": info.end2end,
            "imgsz_source": "onnx_input_shape",
            "exporter_version": info.ultralytics_version,
            "base_model": "external model",
            "parent_model_id": Value::Null,
            "class_names": info.class_names,
            "output_dir": run_dir.to_string_lossy(),
            "checkpoint_path": checkpoint.to_string_lossy(),
            "best_checkpoint": checkpoint.to_string_lossy(),
            "last_checkpoint": Value::Null,
            "checkpoint_sha256": source_sha256,
            "origin_path": source.to_string_lossy(),
            "origin_sha256": source_sha256,
            "settings": {},
            "metrics": {},
            "error": Value::Null,
        });
        persist_run(record_val.as_object().unwrap())?;
        Ok(json!({
            "run_id": run_id,
            "checkpoint_path": checkpoint.to_string_lossy(),
            "checkpoint_sha256": source_sha256,
            "class_names": info.class_names,
            "architecture": info.architecture,
            "model": info.model_label,
            "display_name": final_display,
            "requested_imgsz": imgsz,
            "imgsz_source": "onnx_input_shape",
        }))
    })();

    if import_res.is_err() {
        let _ = fs::remove_dir_all(&run_dir);
    }
    import_res
}

pub fn list_models() -> EngineResult<Value> {
    let conn = registry_connection()?;
    let mut stmt = conn.prepare(
        "SELECT status, checkpoint_sha256, record_json FROM training_runs ORDER BY created_at DESC LIMIT 250",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, String>(2)?,
        ))
    })?;

    let mut runs = Vec::new();
    let mut available_count = 0usize;
    for row in rows {
        let (row_status, row_sha, rec_json) = row?;
        let Ok(Value::Object(mut record)) = serde_json::from_str::<Value>(&rec_json) else {
            continue;
        };
        if record.get("format").and_then(Value::as_str) != Some(MODEL_FORMAT) {
            continue;
        }
        let ckpt_opt = record
            .get("checkpoint_path")
            .and_then(Value::as_str)
            .map(PathBuf::from);
        let exists = ckpt_opt.as_ref().map(|p| p.is_file()).unwrap_or(false);
        let mut checksum_matches: Option<bool> = None;
        if exists {
            if let (Some(p), Some(expected)) = (
                ckpt_opt.as_ref(),
                record.get("checkpoint_sha256").and_then(Value::as_str),
            ) {
                checksum_matches = Some(
                    sha256_file_bounded(p, None)
                        .map(|d| d == expected)
                        .unwrap_or(false),
                );
            }
        }
        if checksum_matches == Some(true)
            && row_sha.as_deref() != record.get("checkpoint_sha256").and_then(Value::as_str)
        {
            checksum_matches = Some(false);
        }
        let trusted = exists
            && record.get("status").and_then(Value::as_str) == Some(row_status.as_str())
            && ckpt_opt
                .as_ref()
                .and_then(|p| dunce::canonicalize(p).ok())
                .map(|p| is_trusted_model_record(&record, &p))
                .unwrap_or(false);
        let usable = exists && checksum_matches == Some(true) && trusted;
        if usable {
            available_count += 1;
        }
        record.insert("checkpoint_exists".into(), json!(exists));
        record.insert(
            "checkpoint_checksum_matches".into(),
            json!(checksum_matches),
        );
        record.insert("checkpoint_trusted".into(), json!(trusted));
        record.insert("checkpoint_usable".into(), json!(usable));
        runs.push(Value::Object(record));
    }

    Ok(json!({
        "runs": runs,
        "available_count": available_count,
    }))
}

pub fn delete_model(run_id: Option<&str>) -> EngineResult<Value> {
    let Some(rid) = run_id.filter(|s| !s.is_empty() && s.len() <= 128) else {
        return Err(EngineError::msg("Mã model không hợp lệ."));
    };
    let conn = registry_connection()?;
    let rec_json: String = conn
        .query_row(
            "SELECT record_json FROM training_runs WHERE run_id = ?1",
            params![rid],
            |r| r.get(0),
        )
        .map_err(|_| EngineError::msg("Model không còn trong danh sách."))?;

    let record: Value = serde_json::from_str(&rec_json)?;
    let imported_root = dunce::canonicalize(model_root()?.join("imported"))
        .unwrap_or_else(|_| model_root().unwrap().join("imported"));
    if let Some(out_str) = record
        .get("output_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if let Ok(folder) = resolve_existing(out_str) {
            if folder != imported_root && folder.starts_with(&imported_root) && folder.is_dir() {
                let _ = fs::remove_dir_all(&folder);
            }
        }
    }
    conn.execute("DELETE FROM training_runs WHERE run_id = ?1", params![rid])?;
    Ok(json!({ "run_id": rid, "deleted": true }))
}
