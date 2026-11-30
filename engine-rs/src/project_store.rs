use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, OpenOptions};

use rusqlite::{Connection, params};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::error::{EngineError, EngineResult};
use crate::project_schema::{
    SCHEMA_VERSION, SETTINGS_VERSION, connect, connect_readonly, initialize, is_frameforge_project,
    migrate, validate_class_names,
};
use crate::util::{has_ext, resolve_existing, resolve_path, utc_now_iso};

fn save_inner(conn: &mut Connection, project: &Map<String, Value>) -> EngineResult<Value> {
    let project_id = project
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let name_raw = project
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("Dự án mới");
    let name: String = name_raw.trim().chars().take(200).collect();
    let now = utc_now_iso();

    let settings_version = match project.get("settings_version") {
        None => SETTINGS_VERSION,
        Some(v) => {
            if v.is_boolean() {
                return Err(EngineError::msg("Phiên bản cài đặt dự án không hợp lệ."));
            }
            let Some(sv) = v.as_i64() else {
                return Err(EngineError::msg("Phiên bản cài đặt dự án không hợp lệ."));
            };
            if !(0..=SETTINGS_VERSION).contains(&sv) {
                return Err(EngineError::msg("Phiên bản cài đặt dự án không hợp lệ."));
            }
            sv
        }
    };

    let settings_obj = match project.get("settings") {
        None => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => return Err(EngineError::msg("Cài đặt dự án không hợp lệ.")),
    };

    let tx = conn.transaction()?;

    let mut meta: HashMap<String, String> = {
        let mut stmt = tx.prepare("SELECT key, value FROM project_meta")?;
        stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .filter_map(Result::ok)
            .collect()
    };
    meta.entry("project_id".to_string()).or_insert(project_id);
    meta.entry("created_at".to_string())
        .or_insert_with(|| now.clone());
    meta.insert("application".to_string(), "FrameForge".to_string());
    meta.insert("name".to_string(), name.clone());
    meta.insert("modified_at".to_string(), now.clone());
    meta.insert("settings_version".to_string(), settings_version.to_string());

    for (k, v) in &meta {
        tx.execute(
            "INSERT OR REPLACE INTO project_meta(key, value) VALUES(?1, ?2)",
            params![k, v],
        )?;
    }

    tx.execute("DELETE FROM sources", [])?;
    if let Some(sources) = project.get("sources").and_then(Value::as_array) {
        for (index, source) in sources.iter().enumerate() {
            let Some(sobj) = source.as_object() else {
                continue;
            };
            let Some(sp) = sobj
                .get("path")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let kind = sobj
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            tx.execute(
                "INSERT INTO sources(path, position, kind, metadata_json) VALUES(?1, ?2, ?3, ?4)",
                params![sp, index as i64, kind, serde_json::to_string(source)?],
            )?;
        }
    }

    tx.execute("DELETE FROM project_settings", [])?;
    for (k, v) in &settings_obj {
        tx.execute(
            "INSERT INTO project_settings(key, value_json) VALUES(?1, ?2)",
            params![k, serde_json::to_string(v)?],
        )?;
    }

    tx.execute("DELETE FROM annotations", [])?;
    tx.execute("DELETE FROM ai_negative_candidates", [])?;
    tx.execute("DELETE FROM images", [])?;

    if let Some(images) = project.get("images").and_then(Value::as_array) {
        for image in images {
            let Some(iobj) = image.as_object() else {
                continue;
            };
            let Some(img_path) = iobj
                .get("path")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let source_path = iobj.get("source_path").and_then(Value::as_str);
            let source_id = iobj.get("source_id").and_then(Value::as_str);
            let frame_index = iobj.get("frame_index").and_then(Value::as_i64);
            let timestamp_seconds = iobj.get("timestamp_seconds").and_then(Value::as_f64);
            let crop_rect_json = iobj
                .get("crop_rect")
                .filter(|v| !v.is_null())
                .map(serde_json::to_string)
                .transpose()?;
            let sharpness_score = iobj.get("sharpness_score").and_then(Value::as_f64);
            let extraction_settings_json = iobj
                .get("extraction_settings")
                .filter(|v| !v.is_null())
                .map(serde_json::to_string)
                .transpose()?;
            let width = iobj.get("width").and_then(Value::as_i64).unwrap_or(0);
            let height = iobj.get("height").and_then(Value::as_i64).unwrap_or(0);
            let status = iobj
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("ready");

            tx.execute(
                "INSERT INTO images(
                    path, source_path, source_id, frame_index, timestamp_seconds, crop_rect_json,
                    sharpness_score, extraction_settings_json, width, height, status
                ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    img_path,
                    source_path,
                    source_id,
                    frame_index,
                    timestamp_seconds,
                    crop_rect_json,
                    sharpness_score,
                    extraction_settings_json,
                    width,
                    height,
                    status
                ],
            )?;

            if let Some(anns) = iobj.get("annotations").and_then(Value::as_array) {
                for ann in anns {
                    let Some(aobj) = ann.as_object() else {
                        continue;
                    };
                    let ann_id = aobj
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .unwrap_or_else(|| Uuid::new_v4().to_string());
                    let class_id = aobj
                        .get("class_id")
                        .and_then(Value::as_i64)
                        .ok_or_else(|| EngineError::MissingField("class_id".into()))?;
                    let x_min = aobj
                        .get("x_min")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| EngineError::MissingField("x_min".into()))?;
                    let y_min = aobj
                        .get("y_min")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| EngineError::MissingField("y_min".into()))?;
                    let x_max = aobj
                        .get("x_max")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| EngineError::MissingField("x_max".into()))?;
                    let y_max = aobj
                        .get("y_max")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| EngineError::MissingField("y_max".into()))?;
                    let confidence = aobj.get("confidence").and_then(Value::as_f64);
                    let source = aobj
                        .get("source")
                        .and_then(Value::as_str)
                        .unwrap_or("manual");
                    let review_status = aobj
                        .get("review_status")
                        .and_then(Value::as_str)
                        .unwrap_or("unreviewed");
                    let source_model_id = aobj.get("source_model_id").and_then(Value::as_str);
                    let checkpoint_sha256 = aobj.get("checkpoint_sha256").and_then(Value::as_str);

                    tx.execute(
                        "INSERT INTO annotations(
                            annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                            confidence, source, review_status, source_model_id, checkpoint_sha256
                        ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                        params![
                            ann_id,
                            img_path,
                            class_id,
                            x_min,
                            y_min,
                            x_max,
                            y_max,
                            confidence,
                            source,
                            review_status,
                            source_model_id,
                            checkpoint_sha256
                        ],
                    )?;
                }
            }

            if let Some(cands) = iobj.get("negative_candidates").and_then(Value::as_array) {
                for cand in cands {
                    let Some(cobj) = cand.as_object() else {
                        continue;
                    };
                    let cand_id = cobj
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .unwrap_or_else(|| Uuid::new_v4().to_string());
                    let source_model_id = cobj
                        .get("source_model_id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| EngineError::MissingField("source_model_id".into()))?;
                    let checkpoint_sha256 =
                        cobj.get("checkpoint_sha256")
                            .and_then(Value::as_str)
                            .ok_or_else(|| EngineError::MissingField("checkpoint_sha256".into()))?;
                    let image_fingerprint =
                        cobj.get("image_fingerprint")
                            .and_then(Value::as_str)
                            .ok_or_else(|| EngineError::MissingField("image_fingerprint".into()))?;
                    let review_status = cobj
                        .get("review_status")
                        .and_then(Value::as_str)
                        .unwrap_or("needs_review");
                    let created_at = cobj
                        .get("created_at")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(&now);
                    let reviewed_at = cobj.get("reviewed_at").and_then(Value::as_str);

                    tx.execute(
                        "INSERT INTO ai_negative_candidates(
                            candidate_id, image_path, source_model_id, checkpoint_sha256,
                            image_fingerprint, review_status, created_at, reviewed_at
                        ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                        params![
                            cand_id,
                            img_path,
                            source_model_id,
                            checkpoint_sha256,
                            image_fingerprint,
                            review_status,
                            created_at,
                            reviewed_at
                        ],
                    )?;
                }
            }
        }
    }

    tx.execute("DELETE FROM classes", [])?;
    if let Some(classes) = project.get("class_names").and_then(Value::as_array) {
        for (class_id, cname) in classes.iter().enumerate() {
            let name_str = cname
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| cname.to_string());
            tx.execute(
                "INSERT INTO classes(class_id, name) VALUES(?1, ?2)",
                params![class_id as i64, name_str],
            )?;
        }
    }

    tx.commit()?;
    Ok(json!({
        "id": meta.get("project_id").cloned().unwrap_or_default(),
        "name": name,
        "modified_at": now,
    }))
}

pub fn create_project(path_value: &str, name: &str) -> EngineResult<Value> {
    let path = resolve_path(path_value)?;
    if !has_ext(&path, ".ffproj") {
        return Err(EngineError::msg("Dự án phải có phần mở rộng .ffproj."));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                EngineError::msg("Tệp dự án đã tồn tại; hãy chọn tên khác hoặc mở dự án đó.")
            } else {
                EngineError::Io(e)
            }
        })?;

    let result = (|| {
        let mut conn = connect(&path)?;
        initialize(&conn)?;
        let project = json!({
            "id": Uuid::new_v4().to_string(),
            "name": name,
            "sources": [],
            "settings": {},
            "settings_version": SETTINGS_VERSION,
            "images": [],
            "class_names": [],
        });
        save_inner(&mut conn, project.as_object().unwrap())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&path);
    }
    result
}

pub fn save_project(path_value: &str, project: &Value) -> EngineResult<Value> {
    let Some(project_obj) = project.as_object() else {
        return Err(EngineError::msg("Dữ liệu dự án không hợp lệ."));
    };
    let path = resolve_path(path_value)?;
    if !has_ext(&path, ".ffproj") {
        return Err(EngineError::msg("Dự án phải có phần mở rộng .ffproj."));
    }
    let Some(parent) = path.parent() else {
        return Err(EngineError::msg("Thư mục lưu dự án không tồn tại."));
    };
    if !parent.is_dir() {
        return Err(EngineError::msg("Thư mục lưu dự án không tồn tại."));
    }

    let mut created = false;
    if path.exists() {
        if !path.is_file() {
            return Err(EngineError::msg("Đường dẫn dự án không phải là tệp."));
        }
        let valid = is_frameforge_project(&path).unwrap_or(false);
        if !valid {
            return Err(EngineError::msg(
                "Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.",
            ));
        }
    } else {
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(_) => created = true,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let valid = path.is_file() && is_frameforge_project(&path).unwrap_or(false);
                if !valid {
                    return Err(EngineError::msg(
                        "Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.",
                    ));
                }
            }
            Err(e) => return Err(EngineError::Io(e)),
        }
    }

    let result = (|| {
        let mut conn = connect(&path)?;
        if created {
            initialize(&conn)?;
        } else {
            migrate(&conn)?;
        }
        save_inner(&mut conn, project_obj)
    })();

    if result.is_err() && created {
        let _ = fs::remove_file(&path);
    }
    result
}

pub fn project_images_for_inference(
    path_value: &str,
    include_labeled: bool,
) -> EngineResult<Value> {
    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() || !is_frameforge_project(&path)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj hợp lệ.",
        ));
    }
    let conn = connect(&path)?;
    migrate(&conn)?;
    let class_names: Vec<String> = {
        let mut stmt = conn.prepare("SELECT name FROM classes ORDER BY class_id")?;
        stmt.query_map([], |row| row.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    let sql = if include_labeled {
        "SELECT i.path, i.width, i.height FROM images AS i ORDER BY i.rowid"
    } else {
        "SELECT i.path, i.width, i.height FROM images AS i
         WHERE i.status != 'reviewed'
           AND NOT EXISTS (
             SELECT 1 FROM annotations AS a
             WHERE a.image_path = i.path AND (a.source = 'manual' OR a.review_status != 'rejected')
           )
           AND NOT EXISTS (
             SELECT 1 FROM ai_negative_candidates AS c
             WHERE c.image_path = i.path AND c.review_status != 'rejected'
           )
         ORDER BY i.rowid"
    };
    let mut stmt = conn.prepare(sql)?;
    let rows: Vec<(String, i64, i64)> = stmt
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
        .collect::<Result<Vec<_>, _>>()?;

    let mut attempts: HashMap<String, BTreeSet<(String, String)>> = HashMap::new();
    {
        let mut astmt = conn.prepare(
            "SELECT image_path, checkpoint_sha256, image_fingerprint FROM ai_inference_attempts",
        )?;
        let arows = astmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        for r in arows {
            let (ip, sha, fp) = r?;
            attempts.entry(ip).or_default().insert((sha, fp));
        }
    }

    let images: Vec<Value> = rows
        .into_iter()
        .map(|(p, w, h)| {
            let att: Vec<Value> = attempts
                .get(&p)
                .map(|s| s.iter().map(|(a, b)| json!([a, b])).collect())
                .unwrap_or_default();
            json!({
                "path": p,
                "width": w,
                "height": h,
                "inference_attempts": att,
            })
        })
        .collect();

    Ok(json!({
        "class_names": class_names,
        "images": images,
    }))
}

fn split_dir_and_name(p: &str) -> Option<(&str, &str)> {
    let pos = p.rfind(['\\', '/'])?;
    let name = &p[pos + 1..];
    if name.is_empty() {
        return None;
    }
    Some((&p[..=pos], name))
}

fn intern_string(
    table: &mut Vec<String>,
    index: &mut HashMap<String, usize>,
    value: &str,
) -> usize {
    if let Some(&idx) = index.get(value) {
        return idx;
    }
    let idx = table.len();
    table.push(value.to_string());
    index.insert(value.to_string(), idx);
    idx
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactImageSource {
    path: String,
    name: String,
    kind: String,
    width: i64,
    height: i64,
    fps: Option<f64>,
    frame_count: Option<i64>,
    duration_seconds: Option<f64>,
    size_bytes: Option<i64>,
}

pub fn load_project(path_value: &str) -> EngineResult<Value> {
    load_project_wire(path_value, false)
}

pub fn load_project_wire(path_value: &str, compact: bool) -> EngineResult<Value> {
    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }
    let conn = connect_readonly(&path)
        .map_err(|e| EngineError::msg(format!("Không đọc được dự án: {e}")))?;

    let check: String = conn
        .query_row("PRAGMA quick_check", [], |row| row.get(0))
        .map_err(|e| EngineError::msg(format!("Không đọc được dự án: {e}")))?;
    if check != "ok" {
        return Err(EngineError::msg("Tệp dự án SQLite không hợp lệ."));
    }

    let meta: HashMap<String, String> = {
        let mut stmt = conn
            .prepare("SELECT key, value FROM project_meta")
            .map_err(|e| EngineError::msg(format!("Không đọc được dự án: {e}")))?;
        stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .map_err(|e| EngineError::msg(format!("Không đọc được dự án: {e}")))?
            .filter_map(Result::ok)
            .collect()
    };

    let version: i64 = meta
        .get("schema_version")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if !(1..=SCHEMA_VERSION).contains(&version) {
        return Err(EngineError::msg(
            "Phiên bản cấu trúc dự án không được hỗ trợ.",
        ));
    }
    let settings_version: i64 = meta
        .get("settings_version")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if !(0..=SETTINGS_VERSION).contains(&settings_version) {
        return Err(EngineError::msg(
            "Phiên bản cài đặt dự án không được hỗ trợ.",
        ));
    }

    let mut settings = Map::new();
    {
        let mut stmt = conn.prepare("SELECT key, value_json FROM project_settings")?;
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (k, vj) = row?;
            let val: Value = serde_json::from_str(&vj)
                .map_err(|e| EngineError::msg(format!("Không đọc được dự án: {e}")))?;
            settings.insert(k, val);
        }
    }
    let settings_migrated = settings_version < SETTINGS_VERSION
        && settings.get("duplicate_threshold").and_then(Value::as_i64) == Some(5);
    if settings_migrated {
        settings.insert("duplicate_threshold".to_string(), json!(1));
    }

    let ann_cols: HashSet<String> = {
        let mut stmt = conn.prepare("PRAGMA table_info(annotations)")?;
        stmt.query_map([], |r| r.get(1))?
            .filter_map(Result::ok)
            .collect()
    };
    let has_prov = ann_cols.contains("source_model_id") && ann_cols.contains("checkpoint_sha256");

    let mut annotations: HashMap<String, Vec<Value>> = HashMap::new();
    {
        let sql = if has_prov {
            "SELECT annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                    confidence, source, review_status, source_model_id, checkpoint_sha256
             FROM annotations"
        } else {
            "SELECT annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                    confidence, source, review_status, NULL, NULL
             FROM annotations"
        };
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt.query_map([], |r| {
            let source: String = r.get(8)?;
            let mut review_status: String = r.get(9)?;
            if source == "ai" && review_status == "unreviewed" {
                review_status = "needs_review".to_string();
            }
            let image_path: String = r.get(1)?;
            let mut obj = Map::new();
            obj.insert("id".into(), json!(r.get::<_, String>(0)?));
            obj.insert("class_id".into(), json!(r.get::<_, i64>(2)?));
            obj.insert("x_min".into(), json!(r.get::<_, f64>(3)?));
            obj.insert("y_min".into(), json!(r.get::<_, f64>(4)?));
            obj.insert("x_max".into(), json!(r.get::<_, f64>(5)?));
            obj.insert("y_max".into(), json!(r.get::<_, f64>(6)?));
            let confidence: Option<f64> = r.get(7)?;
            if !compact || confidence.is_some() {
                obj.insert("confidence".into(), json!(confidence));
            }
            obj.insert("source".into(), json!(source));
            obj.insert("review_status".into(), json!(review_status));
            if has_prov {
                let model_id: Option<String> = r.get(10)?;
                let ckpt_sha: Option<String> = r.get(11)?;
                if !compact || model_id.is_some() {
                    obj.insert("source_model_id".into(), json!(model_id));
                }
                if !compact || ckpt_sha.is_some() {
                    obj.insert("checkpoint_sha256".into(), json!(ckpt_sha));
                }
            }
            Ok((image_path, Value::Object(obj)))
        })?;
        for r in rows {
            let (ip, val) = r?;
            annotations.entry(ip).or_default().push(val);
        }
    }

    let mut negative_candidates: HashMap<String, Vec<Value>> = HashMap::new();
    if version >= 4 {
        let mut stmt = conn.prepare(
            "SELECT candidate_id, image_path, source_model_id, checkpoint_sha256,
                    image_fingerprint, review_status, created_at, reviewed_at
             FROM ai_negative_candidates",
        )?;
        let rows = stmt.query_map([], |r| {
            let ip: String = r.get(1)?;
            let mut obj = Map::new();
            obj.insert("id".into(), json!(r.get::<_, String>(0)?));
            obj.insert("source_model_id".into(), json!(r.get::<_, String>(2)?));
            obj.insert("checkpoint_sha256".into(), json!(r.get::<_, String>(3)?));
            obj.insert("image_fingerprint".into(), json!(r.get::<_, String>(4)?));
            obj.insert("review_status".into(), json!(r.get::<_, String>(5)?));
            obj.insert("created_at".into(), json!(r.get::<_, String>(6)?));
            let reviewed_at: Option<String> = r.get(7)?;
            if !compact || reviewed_at.is_some() {
                obj.insert("reviewed_at".into(), json!(reviewed_at));
            }
            Ok((ip, Value::Object(obj)))
        })?;
        for r in rows {
            let (ip, val) = r?;
            negative_candidates.entry(ip).or_default().push(val);
        }
    }

    let mut inference_attempts: HashMap<String, Vec<Value>> = HashMap::new();
    let has_attempts: bool = conn
        .prepare(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'ai_inference_attempts'",
        )?
        .exists([])?;
    if has_attempts {
        let mut stmt = conn.prepare(
            "SELECT image_path, source_model_id, checkpoint_sha256, image_fingerprint, skipped_large_objects, created_at
             FROM ai_inference_attempts",
        )?;
        let rows = stmt.query_map([], |r| {
            let ip: String = r.get(0)?;
            Ok((
                ip,
                json!({
                    "source_model_id": r.get::<_, String>(1)?,
                    "checkpoint_sha256": r.get::<_, String>(2)?,
                    "image_fingerprint": r.get::<_, String>(3)?,
                    "skipped_large_objects": r.get::<_, i64>(4)?,
                    "created_at": r.get::<_, String>(5)?,
                }),
            ))
        })?;
        for r in rows {
            let (ip, val) = r?;
            inference_attempts.entry(ip).or_default().push(val);
        }
    }

    let img_cols: HashSet<String> = {
        let mut stmt = conn.prepare("PRAGMA table_info(images)")?;
        stmt.query_map([], |r| r.get(1))?
            .filter_map(Result::ok)
            .collect()
    };
    let has_v2 = img_cols.contains("source_id");
    let img_sql = if has_v2 {
        "SELECT path, source_path, frame_index, width, height, status,
                source_id, timestamp_seconds, sharpness_score, crop_rect_json, extraction_settings_json
         FROM images"
    } else {
        "SELECT path, source_path, frame_index, width, height, status,
                NULL, NULL, NULL, NULL, NULL
         FROM images"
    };

    let mut path_prefixes: Vec<String> = Vec::new();
    let mut prefix_index: HashMap<String, usize> = HashMap::new();
    let mut source_ids: Vec<String> = Vec::new();
    let mut source_id_index: HashMap<String, usize> = HashMap::new();
    let mut source_paths: Vec<String> = Vec::new();
    let mut source_path_index: HashMap<String, usize> = HashMap::new();
    let mut image_index_by_path: HashMap<String, (usize, i64, i64)> = HashMap::new();

    let mut images = Vec::new();
    {
        let mut stmt = conn.prepare(img_sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, Option<i64>>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, Option<f64>>(7)?,
                r.get::<_, Option<f64>>(8)?,
                r.get::<_, Option<String>>(9)?,
                r.get::<_, Option<String>>(10)?,
            ))
        })?;
        for r in rows {
            let (ip, sp, fi, w, h, status, sid, ts, sharp, cr, es) = r?;
            let img_idx = images.len();
            if compact {
                image_index_by_path.insert(ip.clone(), (img_idx, w, h));
            }
            let mut obj = Map::new();
            if compact {
                if let Some((dir, name)) = split_dir_and_name(&ip) {
                    let d = intern_string(&mut path_prefixes, &mut prefix_index, dir);
                    obj.insert("d".into(), json!(d));
                    obj.insert("f".into(), json!(name));
                } else {
                    obj.insert("path".into(), json!(ip));
                }
                match sp {
                    Some(ref s) if s == &ip => {}
                    Some(ref s) => {
                        let spi = intern_string(&mut source_paths, &mut source_path_index, s);
                        obj.insert("sp".into(), json!(spi));
                    }
                    None => {
                        obj.insert("source_path".into(), Value::Null);
                    }
                }
                if let Some(fi_val) = fi {
                    obj.insert("frame_index".into(), json!(fi_val));
                }
                obj.insert("w".into(), json!(w));
                obj.insert("h".into(), json!(h));
                if status != "ready" {
                    obj.insert("status".into(), json!(status));
                }
                if has_v2 {
                    if let Some(ref sid_val) = sid {
                        let sidi = intern_string(&mut source_ids, &mut source_id_index, sid_val);
                        obj.insert("sid".into(), json!(sidi));
                    }
                    if let Some(ts_val) = ts {
                        obj.insert("timestamp_seconds".into(), json!(ts_val));
                    }
                    if let Some(sharp_val) = sharp {
                        obj.insert("sharpness_score".into(), json!(sharp_val));
                    }
                    if let Some(cr_str) = cr
                        && let Ok(v) = serde_json::from_str::<Value>(&cr_str)
                    {
                        obj.insert("crop_rect".into(), v);
                    }
                    if let Some(es_str) = es
                        && let Ok(v) = serde_json::from_str::<Value>(&es_str)
                    {
                        obj.insert("extraction_settings".into(), v);
                    }
                }
                if let Some(anns) = annotations.remove(&ip)
                    && !anns.is_empty()
                {
                    obj.insert("annotations".into(), Value::Array(anns));
                }
                if let Some(cands) = negative_candidates.remove(&ip)
                    && !cands.is_empty()
                {
                    obj.insert("negative_candidates".into(), Value::Array(cands));
                }
                if let Some(atts) = inference_attempts.remove(&ip)
                    && !atts.is_empty()
                {
                    obj.insert("inference_attempts".into(), Value::Array(atts));
                }
            } else {
                obj.insert("path".into(), json!(ip));
                obj.insert("source_path".into(), json!(sp));
                obj.insert("frame_index".into(), json!(fi));
                obj.insert("width".into(), json!(w));
                obj.insert("height".into(), json!(h));
                obj.insert("status".into(), json!(status));
                if has_v2 {
                    obj.insert("source_id".into(), json!(sid));
                    obj.insert("timestamp_seconds".into(), json!(ts));
                    obj.insert("sharpness_score".into(), json!(sharp));
                    if let Some(cr_str) = cr
                        && let Ok(v) = serde_json::from_str::<Value>(&cr_str)
                    {
                        obj.insert("crop_rect".into(), v);
                    }
                    if let Some(es_str) = es
                        && let Ok(v) = serde_json::from_str::<Value>(&es_str)
                    {
                        obj.insert("extraction_settings".into(), v);
                    }
                }
                obj.insert(
                    "annotations".into(),
                    Value::Array(annotations.remove(&ip).unwrap_or_default()),
                );
                obj.insert(
                    "negative_candidates".into(),
                    Value::Array(negative_candidates.remove(&ip).unwrap_or_default()),
                );
                obj.insert(
                    "inference_attempts".into(),
                    Value::Array(inference_attempts.remove(&ip).unwrap_or_default()),
                );
            }
            images.push(Value::Object(obj));
        }
    }

    let sources: Vec<Value> = {
        let mut stmt = conn.prepare("SELECT metadata_json FROM sources ORDER BY position")?;
        let mut out = Vec::new();
        for row in stmt.query_map([], |r| r.get::<_, String>(0))? {
            let s = row?;
            if compact
                && let Ok(src) = serde_json::from_str::<CompactImageSource>(&s)
                && src.kind == "image"
                && src.fps.is_none()
                && src.frame_count == Some(1)
                && src.duration_seconds == Some(0.0)
                && let Some(size_bytes) = src.size_bytes
                && let Some(&(img_idx, iw, ih)) = image_index_by_path.get(&src.path)
                && iw == src.width
                && ih == src.height
                && split_dir_and_name(&src.path).map(|(_, f)| f) == Some(src.name.as_str())
            {
                out.push(json!([img_idx, size_bytes]));
                continue;
            }
            out.push(
                serde_json::from_str(&s)
                    .map_err(|e| EngineError::msg(format!("Không đọc được dự án: {e}")))?,
            );
        }
        out
    };

    let class_names: Vec<String> = {
        let mut stmt = conn.prepare("SELECT name FROM classes ORDER BY class_id")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };

    let project_id = meta
        .get("project_id")
        .ok_or_else(|| EngineError::msg("Không đọc được dự án: thiếu project_id"))?;
    let project_name = meta
        .get("name")
        .ok_or_else(|| EngineError::msg("Không đọc được dự án: thiếu name"))?;

    let mut result = Map::new();
    result.insert("id".into(), json!(project_id));
    result.insert("name".into(), json!(project_name));
    result.insert("created_at".into(), json!(meta.get("created_at")));
    result.insert("modified_at".into(), json!(meta.get("modified_at")));
    result.insert("settings_version".into(), json!(settings_version));
    result.insert("settings_migrated".into(), json!(settings_migrated));
    result.insert("sources".into(), Value::Array(sources));
    result.insert("settings".into(), Value::Object(settings));
    result.insert("images".into(), Value::Array(images));
    result.insert("class_names".into(), json!(class_names));
    if compact {
        result.insert("wire_format".into(), json!("compact-v1"));
        result.insert("path_prefixes".into(), json!(path_prefixes));
        result.insert("source_ids".into(), json!(source_ids));
        result.insert("source_paths".into(), json!(source_paths));
    }
    Ok(Value::Object(result))
}

pub fn set_project_classes(path_value: &str, class_names: &Value) -> EngineResult<Value> {
    let normalized = validate_class_names(class_names)?;
    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() || !is_frameforge_project(&path)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj hợp lệ.",
        ));
    }
    let mut conn = connect(&path)?;
    migrate(&conn)?;
    let now = utc_now_iso();

    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let previous: Vec<String> = {
        let mut stmt = tx.prepare("SELECT name FROM classes ORDER BY class_id")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    if normalized == previous {
        return Ok(json!({
            "class_names": normalized,
            "preserved_class_ids": true,
            "added_class_names": [],
        }));
    }
    let append_only =
        normalized.len() >= previous.len() && normalized[..previous.len()] == previous[..];
    if !append_only {
        let has_ann = tx
            .prepare("SELECT 1 FROM annotations LIMIT 1")?
            .exists([])?;
        let has_cand = tx
            .prepare("SELECT 1 FROM ai_negative_candidates LIMIT 1")?
            .exists([])?;
        if has_ann || has_cand {
            return Err(EngineError::msg(
                "Dự án đã có nhãn hoặc candidate AI. Chỉ có thể thêm lớp vào cuối danh sách.",
            ));
        }
        tx.execute("DELETE FROM classes", [])?;
        tx.execute("DELETE FROM ai_inference_attempts", [])?;
        tx.execute(
            "UPDATE images SET status = 'ready' WHERE status = 'reviewed'",
            [],
        )?;
    }
    let start = if append_only { previous.len() } else { 0 };
    for (offset, name) in normalized[start..].iter().enumerate() {
        tx.execute(
            "INSERT INTO classes(class_id, name) VALUES(?1, ?2)",
            params![(start + offset) as i64, name],
        )?;
    }
    tx.execute(
        "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?1)",
        params![now],
    )?;
    tx.commit()?;

    let old_lower: HashSet<String> = previous.iter().map(|s| s.to_lowercase()).collect();
    let added: Vec<String> = normalized
        .iter()
        .filter(|s| !old_lower.contains(&s.to_lowercase()))
        .cloned()
        .collect();

    Ok(json!({
        "class_names": normalized,
        "preserved_class_ids": append_only,
        "added_class_names": added,
    }))
}

pub fn delete_project_class(path_value: &str, class_id: usize) -> EngineResult<Value> {
    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() || !is_frameforge_project(&path)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj hợp lệ.",
        ));
    }
    let mut conn = connect(&path)?;
    migrate(&conn)?;
    let now = utc_now_iso();

    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let previous: Vec<String> = {
        let mut stmt = tx.prepare("SELECT name FROM classes ORDER BY class_id")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    if class_id >= previous.len() {
        return Err(EngineError::msg("Lớp cần xóa không tồn tại trong dự án."));
    }

    let removed_name = previous[class_id].clone();
    let cid = class_id as i64;

    let deleted_images: Vec<String> = {
        let mut stmt =
            tx.prepare("SELECT DISTINCT image_path FROM annotations WHERE class_id = ?1")?;
        stmt.query_map(params![cid], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    let deleted_boxes = tx.execute("DELETE FROM annotations WHERE class_id = ?1", params![cid])?;
    tx.execute(
        "UPDATE annotations SET class_id = class_id - 1 WHERE class_id > ?1",
        params![cid],
    )?;

    // Images that lost their last box must return to ready instead of becoming silent negatives.
    for img_path in &deleted_images {
        tx.execute(
            "UPDATE images SET status = 'ready'
             WHERE path = ?1
               AND status = 'reviewed'
               AND NOT EXISTS (SELECT 1 FROM annotations WHERE image_path = ?1)
               AND NOT EXISTS (
                   SELECT 1 FROM ai_negative_candidates
                   WHERE image_path = ?1 AND review_status = 'confirmed_negative'
               )",
            params![img_path],
        )?;
    }

    let mut remaining = previous;
    remaining.remove(class_id);
    tx.execute("DELETE FROM classes", [])?;
    for (idx, name) in remaining.iter().enumerate() {
        tx.execute(
            "INSERT INTO classes(class_id, name) VALUES(?1, ?2)",
            params![idx as i64, name],
        )?;
    }
    tx.execute("DELETE FROM ai_inference_attempts", [])?;
    tx.execute(
        "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?1)",
        params![now],
    )?;
    tx.commit()?;

    Ok(json!({
        "class_names": remaining,
        "deleted_class": removed_name,
        "deleted_boxes": deleted_boxes,
    }))
}

pub fn open_valid_project(path_value: &str) -> EngineResult<std::path::PathBuf> {
    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() || !is_frameforge_project(&path)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }
    Ok(path)
}
