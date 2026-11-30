use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use rayon::prelude::*;
use rusqlite::{Connection, params};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::error::{EngineError, EngineResult};
use crate::project_schema::{connect, is_frameforge_project, migrate};
use crate::util::{has_ext, norm_case, resolve_existing, sha256_bytes};

pub const LABELME_VERSION: &str = "4.2.0";
pub const FORMAT_VERSION: i64 = 1;
pub const MAX_JSON_BYTES: u64 = 64 * 1024 * 1024;

pub fn json_path_for(image_path: &str) -> PathBuf {
    PathBuf::from(image_path).with_extension("json")
}

pub fn ensure_state(conn: &Connection) -> EngineResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS sidecar_state (
            image_path TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL
        );",
    )?;
    let cols: HashSet<String> = {
        let mut stmt = conn.prepare("PRAGMA table_info(sidecar_state)")?;
        stmt.query_map([], |r| r.get(1))?
            .filter_map(Result::ok)
            .collect()
    };
    for (name, def) in [
        ("mtime_ns", "INTEGER"),
        ("size", "INTEGER"),
        ("db_digest", "TEXT"),
    ] {
        if !cols.contains(name) {
            conn.execute(
                &format!("ALTER TABLE sidecar_state ADD COLUMN {name} {def}"),
                [],
            )?;
        }
    }
    Ok(())
}

fn file_stat(path: &Path) -> Option<(i64, i64)> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0);
    Some((mtime_ns, meta.len() as i64))
}

/// Below this many images, stat each JSON directly instead of listing its whole folder.
const DIRECT_STAT_LIMIT: usize = 64;

pub struct JsonStats {
    folders: HashMap<String, HashMap<String, (i64, i64)>>,
}

impl JsonStats {
    pub fn new() -> Self {
        Self {
            folders: HashMap::new(),
        }
    }

    pub fn get(&mut self, path: &Path) -> Option<(i64, i64)> {
        let folder = path
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let listing = self.folders.entry(folder.clone()).or_insert_with(|| {
            let mut map = HashMap::new();
            if let Ok(entries) = fs::read_dir(&folder) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.to_lowercase().ends_with(".json") {
                        if let Ok(meta) = entry.metadata() {
                            if meta.is_file() {
                                let mtime_ns = meta
                                    .modified()
                                    .ok()
                                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                                    .map(|d| d.as_nanos() as i64)
                                    .unwrap_or(0);
                                map.insert(norm_case(&name), (mtime_ns, meta.len() as i64));
                            }
                        }
                    }
                }
            }
            map
        });
        let fname = path.file_name()?.to_string_lossy();
        listing.get(&norm_case(&fname)).copied()
    }
}

fn read_json_bytes(path: &Path) -> EngineResult<Option<Vec<u8>>> {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(EngineError::Io(e)),
    };
    if meta.len() > MAX_JSON_BYTES {
        return Err(EngineError::msg("tệp JSON quá lớn"));
    }
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(EngineError::Io(e)),
    }
}

fn decode_json(data: &[u8]) -> EngineResult<Map<String, Value>> {
    let text = std::str::from_utf8(data).map_err(|e| EngineError::msg(e.to_string()))?;
    let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);
    let val: Value = serde_json::from_str(stripped)?;
    match val {
        Value::Object(map) => Ok(map),
        _ => Err(EngineError::msg("JSON không phải object LabelMe")),
    }
}

fn class_id_map(class_names: &[String]) -> HashMap<String, i64> {
    class_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.trim().to_lowercase(), i as i64))
        .collect()
}

fn is_managed_shape(shape: &Value, class_ids: &HashMap<String, i64>) -> bool {
    let Some(obj) = shape.as_object() else {
        return false;
    };
    let shape_type = obj
        .get("shape_type")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("polygon");
    if shape_type != "rectangle" && shape_type != "polygon" {
        return false;
    }
    let label = obj
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    class_ids.contains_key(&label)
}

fn finite_box(
    points: Option<&Value>,
    width: i64,
    height: i64,
) -> Option<(f64, f64, f64, f64, bool)> {
    let arr = points?.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    let mut xs = Vec::with_capacity(arr.len());
    let mut ys = Vec::with_capacity(arr.len());
    for pt in arr {
        let p = pt.as_array()?;
        if p.len() < 2 {
            return None;
        }
        let x = p[0].as_f64()?;
        let y = p[1].as_f64()?;
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        xs.push(x);
        ys.push(y);
    }
    let min_x = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let max_x = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_y = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let max_y = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w = width as f64;
    let h = height as f64;
    let x_min = min_x.max(0.0);
    let x_max = max_x.min(w);
    let y_min = min_y.max(0.0);
    let y_max = max_y.min(h);
    let clipped = min_x < 0.0 || min_y < 0.0 || max_x > w || max_y > h;
    if x_max - x_min < 1.0 || y_max - y_min < 1.0 {
        return None;
    }
    Some((x_min, y_min, x_max, y_max, clipped))
}

fn round3(v: f64) -> i64 {
    (v * 1000.0).round() as i64
}

#[derive(Clone)]
struct SidecarImage {
    path: String,
    width: i64,
    height: i64,
    status: String,
    annotations: Vec<Value>,
    negative_candidates: Vec<Value>,
}

fn load_images(
    conn: &Connection,
    image_paths: Option<&[String]>,
) -> EngineResult<Vec<SidecarImage>> {
    let wanted: Option<Vec<String>> = image_paths.map(|slice| {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for p in slice {
            if seen.insert(p.clone()) {
                out.push(p.clone());
            }
        }
        out
    });
    if let Some(w) = &wanted {
        if w.is_empty() {
            return Ok(Vec::new());
        }
    }

    let mut images_map: HashMap<String, SidecarImage> = HashMap::new();
    let mut order: Vec<String> = Vec::new();

    if let Some(w) = &wanted {
        if w.len() <= 500 {
            let marks = vec!["?"; w.len()].join(",");
            let params_ref: Vec<&dyn rusqlite::ToSql> =
                w.iter().map(|s| s as &dyn rusqlite::ToSql).collect();

            {
                let mut stmt = conn.prepare(&format!(
                    "SELECT path, width, height, status FROM images WHERE path IN ({marks}) ORDER BY rowid"
                ))?;
                for r in stmt.query_map(params_ref.as_slice(), |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, i64>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                })? {
                    let (p, width, height, status) = r?;
                    order.push(p.clone());
                    images_map.insert(
                        p.clone(),
                        SidecarImage {
                            path: p,
                            width,
                            height,
                            status,
                            annotations: Vec::new(),
                            negative_candidates: Vec::new(),
                        },
                    );
                }
            }
            {
                let mut stmt = conn.prepare(&format!(
                    "SELECT annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                            confidence, source, review_status, source_model_id, checkpoint_sha256
                     FROM annotations WHERE image_path IN ({marks}) ORDER BY rowid"
                ))?;
                for r in stmt.query_map(params_ref.as_slice(), |row| {
                    let ip: String = row.get(1)?;
                    Ok((
                        ip,
                        json!({
                            "id": row.get::<_, String>(0)?,
                            "class_id": row.get::<_, i64>(2)?,
                            "x_min": row.get::<_, f64>(3)?,
                            "y_min": row.get::<_, f64>(4)?,
                            "x_max": row.get::<_, f64>(5)?,
                            "y_max": row.get::<_, f64>(6)?,
                            "confidence": row.get::<_, Option<f64>>(7)?,
                            "source": row.get::<_, String>(8)?,
                            "review_status": row.get::<_, String>(9)?,
                            "source_model_id": row.get::<_, Option<String>>(10)?,
                            "checkpoint_sha256": row.get::<_, Option<String>>(11)?,
                        }),
                    ))
                })? {
                    let (ip, ann) = r?;
                    if let Some(img) = images_map.get_mut(&ip) {
                        img.annotations.push(ann);
                    }
                }
            }
            {
                let mut stmt = conn.prepare(&format!(
                    "SELECT candidate_id, image_path, source_model_id, checkpoint_sha256,
                            image_fingerprint, review_status, created_at, reviewed_at
                     FROM ai_negative_candidates WHERE image_path IN ({marks}) ORDER BY rowid"
                ))?;
                for r in stmt.query_map(params_ref.as_slice(), |row| {
                    let ip: String = row.get(1)?;
                    Ok((
                        ip,
                        json!({
                            "id": row.get::<_, String>(0)?,
                            "source_model_id": row.get::<_, String>(2)?,
                            "checkpoint_sha256": row.get::<_, String>(3)?,
                            "image_fingerprint": row.get::<_, String>(4)?,
                            "review_status": row.get::<_, String>(5)?,
                            "created_at": row.get::<_, String>(6)?,
                            "reviewed_at": row.get::<_, Option<String>>(7)?,
                        }),
                    ))
                })? {
                    let (ip, cand) = r?;
                    if let Some(img) = images_map.get_mut(&ip) {
                        img.negative_candidates.push(cand);
                    }
                }
            }

            let mut out = Vec::new();
            for p in w {
                if let Some(img) = images_map.remove(p) {
                    out.push(img);
                }
            }
            return Ok(out);
        }
    }

    {
        let mut stmt =
            conn.prepare("SELECT path, width, height, status FROM images ORDER BY rowid")?;
        for r in stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, String>(3)?,
            ))
        })? {
            let (p, width, height, status) = r?;
            order.push(p.clone());
            images_map.insert(
                p.clone(),
                SidecarImage {
                    path: p,
                    width,
                    height,
                    status,
                    annotations: Vec::new(),
                    negative_candidates: Vec::new(),
                },
            );
        }
    }
    {
        let mut stmt = conn.prepare(
            "SELECT annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                    confidence, source, review_status, source_model_id, checkpoint_sha256
             FROM annotations ORDER BY rowid",
        )?;
        for r in stmt.query_map([], |row| {
            let ip: String = row.get(1)?;
            Ok((
                ip,
                json!({
                    "id": row.get::<_, String>(0)?,
                    "class_id": row.get::<_, i64>(2)?,
                    "x_min": row.get::<_, f64>(3)?,
                    "y_min": row.get::<_, f64>(4)?,
                    "x_max": row.get::<_, f64>(5)?,
                    "y_max": row.get::<_, f64>(6)?,
                    "confidence": row.get::<_, Option<f64>>(7)?,
                    "source": row.get::<_, String>(8)?,
                    "review_status": row.get::<_, String>(9)?,
                    "source_model_id": row.get::<_, Option<String>>(10)?,
                    "checkpoint_sha256": row.get::<_, Option<String>>(11)?,
                }),
            ))
        })? {
            let (ip, ann) = r?;
            if let Some(img) = images_map.get_mut(&ip) {
                img.annotations.push(ann);
            }
        }
    }
    {
        let mut stmt = conn.prepare(
            "SELECT candidate_id, image_path, source_model_id, checkpoint_sha256,
                    image_fingerprint, review_status, created_at, reviewed_at
             FROM ai_negative_candidates ORDER BY rowid",
        )?;
        for r in stmt.query_map([], |row| {
            let ip: String = row.get(1)?;
            Ok((
                ip,
                json!({
                    "id": row.get::<_, String>(0)?,
                    "source_model_id": row.get::<_, String>(2)?,
                    "checkpoint_sha256": row.get::<_, String>(3)?,
                    "image_fingerprint": row.get::<_, String>(4)?,
                    "review_status": row.get::<_, String>(5)?,
                    "created_at": row.get::<_, String>(6)?,
                    "reviewed_at": row.get::<_, Option<String>>(7)?,
                }),
            ))
        })? {
            let (ip, cand) = r?;
            if let Some(img) = images_map.get_mut(&ip) {
                img.negative_candidates.push(cand);
            }
        }
    }

    if let Some(w) = wanted {
        let mut out = Vec::new();
        for p in w {
            if let Some(img) = images_map.remove(&p) {
                out.push(img);
            }
        }
        Ok(out)
    } else {
        let mut out = Vec::with_capacity(order.len());
        for p in order {
            if let Some(img) = images_map.remove(&p) {
                out.push(img);
            }
        }
        Ok(out)
    }
}

fn db_digest(image: &SidecarImage, class_names: &[String]) -> String {
    let content = json!([
        image.status,
        image.width,
        image.height,
        class_names,
        image.annotations,
        image.negative_candidates,
    ]);
    let s = serde_json::to_string(&content).unwrap_or_default();
    sha256_bytes(s.as_bytes())
}

struct StateRow {
    sha256: String,
    mtime_ns: Option<i64>,
    size: Option<i64>,
    db_digest: Option<String>,
}

fn load_states(
    conn: &Connection,
    image_paths: Option<&[String]>,
) -> EngineResult<HashMap<String, StateRow>> {
    const COLUMNS: &str = "SELECT image_path, sha256, mtime_ns, size, db_digest FROM sidecar_state";
    let read_row = |row: &rusqlite::Row<'_>| {
        Ok((
            row.get::<_, String>(0)?,
            StateRow {
                sha256: row.get(1)?,
                mtime_ns: row.get(2)?,
                size: row.get(3)?,
                db_digest: row.get(4)?,
            },
        ))
    };
    let mut map = HashMap::new();
    if let Some(paths) = image_paths.filter(|p| p.len() <= DIRECT_STAT_LIMIT) {
        let mut stmt = conn.prepare(&format!("{COLUMNS} WHERE image_path = ?1"))?;
        for path in paths {
            for row in stmt.query_map(params![path], read_row)? {
                let (k, v) = row?;
                map.insert(k, v);
            }
        }
        return Ok(map);
    }
    let mut stmt = conn.prepare(COLUMNS)?;
    for row in stmt.query_map([], read_row)? {
        let (k, v) = row?;
        map.insert(k, v);
    }
    Ok(map)
}

fn remember_state(
    conn: &Connection,
    image_path: &str,
    sha256: &str,
    stat: Option<(i64, i64)>,
    digest: &str,
) -> EngineResult<()> {
    conn.prepare_cached(
        "INSERT OR REPLACE INTO sidecar_state(image_path, sha256, mtime_ns, size, db_digest)
         VALUES(?1, ?2, ?3, ?4, ?5)",
    )?
    .execute(params![
        image_path,
        sha256,
        stat.map(|s| s.0),
        stat.map(|s| s.1),
        digest
    ])?;
    Ok(())
}

fn has_labels(image: &SidecarImage) -> bool {
    !image.annotations.is_empty()
        || !image.negative_candidates.is_empty()
        || image.status == "reviewed"
}

fn build_shape(ann: &Value, class_names: &[String], base: Option<&Map<String, Value>>) -> Value {
    let mut shape = match base {
        Some(b) => b.clone(),
        None => {
            let mut m = Map::new();
            m.insert("label".into(), json!(""));
            m.insert("score".into(), Value::Null);
            m.insert("points".into(), json!([]));
            m.insert("group_id".into(), Value::Null);
            m.insert("description".into(), json!(""));
            m.insert("difficult".into(), json!(false));
            m.insert("shape_type".into(), json!("rectangle"));
            m.insert("flags".into(), json!({}));
            m.insert("attributes".into(), json!({}));
            m.insert("kie_linking".into(), json!([]));
            m
        }
    };
    let cid = ann.get("class_id").and_then(Value::as_i64).unwrap_or(0) as usize;
    let label = class_names.get(cid).cloned().unwrap_or_default();
    let x_min = ann.get("x_min").and_then(Value::as_f64).unwrap_or(0.0);
    let y_min = ann.get("y_min").and_then(Value::as_f64).unwrap_or(0.0);
    let x_max = ann.get("x_max").and_then(Value::as_f64).unwrap_or(0.0);
    let y_max = ann.get("y_max").and_then(Value::as_f64).unwrap_or(0.0);
    shape.insert("label".into(), json!(label));
    shape.insert(
        "score".into(),
        ann.get("confidence").cloned().unwrap_or(Value::Null),
    );
    shape.insert(
        "points".into(),
        json!([
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max]
        ]),
    );
    shape.insert("shape_type".into(), json!("rectangle"));
    shape.insert(
        "frameforge".into(),
        json!({
            "id": ann.get("id").cloned().unwrap_or(Value::Null),
            "source": ann.get("source").cloned().unwrap_or(json!("manual")),
            "review_status": ann.get("review_status").cloned().unwrap_or(json!("unreviewed")),
            "source_model_id": ann.get("source_model_id").cloned().unwrap_or(Value::Null),
            "checkpoint_sha256": ann.get("checkpoint_sha256").cloned().unwrap_or(Value::Null),
        }),
    );
    Value::Object(shape)
}

fn compose(
    existing: Option<&Map<String, Value>>,
    image: &SidecarImage,
    class_names: &[String],
) -> Map<String, Value> {
    let class_ids = class_id_map(class_names);
    let mut doc = match existing {
        Some(e) => e.clone(),
        None => {
            let mut m = Map::new();
            m.insert("version".into(), json!(LABELME_VERSION));
            m.insert("flags".into(), json!({}));
            m
        }
    };

    let old_shapes: Vec<Map<String, Value>> = doc
        .get("shapes")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(|v| v.as_object().cloned()).collect())
        .unwrap_or_default();

    let foreign: Vec<Value> = old_shapes
        .iter()
        .filter(|s| !is_managed_shape(&Value::Object((*s).clone()), &class_ids))
        .map(|s| Value::Object(s.clone()))
        .collect();

    let mut by_id: HashMap<String, Map<String, Value>> = HashMap::new();
    for s in &old_shapes {
        if let Some(id) = s
            .get("frameforge")
            .and_then(Value::as_object)
            .and_then(|f| f.get("id"))
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        {
            by_id.insert(id.to_string(), s.clone());
        }
    }
    if let Some(old_sugg) = doc
        .get("frameforge")
        .and_then(Value::as_object)
        .and_then(|f| f.get("suggestions"))
        .and_then(Value::as_array)
    {
        for s in old_sugg {
            if let Some(sobj) = s.as_object() {
                if let Some(id) = sobj
                    .get("frameforge")
                    .and_then(Value::as_object)
                    .and_then(|f| f.get("id"))
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                {
                    by_id.entry(id.to_string()).or_insert_with(|| sobj.clone());
                }
            }
        }
    }

    let mut by_box: HashMap<(String, i64, i64, i64, i64), Map<String, Value>> = HashMap::new();
    for s in &old_shapes {
        let has_ff_id = s
            .get("frameforge")
            .and_then(Value::as_object)
            .and_then(|f| f.get("id"))
            .and_then(Value::as_str)
            .map(|id| !id.is_empty())
            .unwrap_or(false);
        if is_managed_shape(&Value::Object(s.clone()), &class_ids) && !has_ff_id {
            if let Some((x1, y1, x2, y2, _)) =
                finite_box(s.get("points"), image.width, image.height)
            {
                let lbl = s
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_lowercase();
                by_box
                    .entry((lbl, round3(x1), round3(y1), round3(x2), round3(y2)))
                    .or_insert_with(|| s.clone());
            }
        }
    }

    let mut labels = Vec::new();
    let mut suggestions = Vec::new();
    for ann in &image.annotations {
        let cid = ann.get("class_id").and_then(Value::as_i64).unwrap_or(0) as usize;
        let lbl = class_names
            .get(cid)
            .map(|s| s.trim().to_lowercase())
            .unwrap_or_default();
        let x1 = ann.get("x_min").and_then(Value::as_f64).unwrap_or(0.0);
        let y1 = ann.get("y_min").and_then(Value::as_f64).unwrap_or(0.0);
        let x2 = ann.get("x_max").and_then(Value::as_f64).unwrap_or(0.0);
        let y2 = ann.get("y_max").and_then(Value::as_f64).unwrap_or(0.0);
        let box_key = (lbl, round3(x1), round3(y1), round3(x2), round3(y2));
        let base = ann
            .get("id")
            .and_then(Value::as_str)
            .and_then(|id| by_id.get(id))
            .or_else(|| by_box.get(&box_key));
        let shape = build_shape(ann, class_names, base);
        let src = ann
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("manual");
        let rs = ann
            .get("review_status")
            .and_then(Value::as_str)
            .unwrap_or("unreviewed");
        if src == "manual" || rs == "reviewed" {
            labels.push(shape);
        } else {
            suggestions.push(shape);
        }
    }

    let mut all_shapes = foreign;
    all_shapes.extend(labels);
    doc.insert("shapes".into(), Value::Array(all_shapes));
    let image_name = Path::new(&image.path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    doc.insert("imagePath".into(), json!(image_name));
    doc.entry("imageData".to_string()).or_insert(Value::Null);
    doc.insert("imageHeight".into(), json!(image.height));
    doc.insert("imageWidth".into(), json!(image.width));
    doc.insert("checked".into(), json!(image.status == "reviewed"));
    doc.insert(
        "frameforge".into(),
        json!({
            "version": FORMAT_VERSION,
            "status": image.status,
            "suggestions": suggestions,
            "negative_candidates": image.negative_candidates,
        }),
    );
    doc
}

fn encode_doc(doc: &Map<String, Value>) -> EngineResult<Vec<u8>> {
    let mut s = serde_json::to_string_pretty(&Value::Object(doc.clone()))?;
    s.push('\n');
    Ok(s.into_bytes())
}

fn atomic_write(path: &Path, data: &[u8]) -> EngineResult<()> {
    let fname = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "sidecar.json".to_string());
    let tmp_name = format!(
        ".{}.{}.tmp",
        fname,
        &Uuid::new_v4().simple().to_string()[..8]
    );
    let tmp_path = path.with_file_name(tmp_name);
    let write_res = (|| -> EngineResult<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(data)?;
        f.flush()?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

#[derive(Default)]
pub struct ParseCounts {
    pub unsupported_shapes: i64,
    pub unknown_labels: i64,
    pub degenerate_boxes: i64,
    pub clipped_boxes: i64,
}

fn parse_doc(
    doc: &Map<String, Value>,
    width: i64,
    height: i64,
    class_names: &[String],
    default_reviewed: bool,
    counts: &mut ParseCounts,
) -> EngineResult<(String, Vec<Value>, Vec<Value>)> {
    let class_ids = class_id_map(class_names);
    let dw = doc.get("imageWidth").and_then(Value::as_i64);
    let dh = doc.get("imageHeight").and_then(Value::as_i64);
    if let (Some(w), Some(h)) = (dw, dh) {
        if w > 0 && h > 0 && (w != width || h != height) {
            return Err(EngineError::msg(format!(
                "JSON ghi kích thước {w}×{h} nhưng ảnh là {width}×{height}"
            )));
        }
    }

    let meta = doc
        .get("frameforge")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut status: Option<String> = meta
        .get("status")
        .and_then(Value::as_str)
        .filter(|s| *s == "ready" || *s == "reviewed")
        .map(String::from);

    let mut parse_shape = |shape: &Map<String, Value>, pending: bool| -> Option<Value> {
        let st = shape
            .get("shape_type")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("polygon");
        if st != "rectangle" && st != "polygon" {
            counts.unsupported_shapes += 1;
            return None;
        }
        let lbl = shape
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_lowercase();
        let Some(&class_id) = class_ids.get(&lbl) else {
            counts.unknown_labels += 1;
            return None;
        };
        let Some((x_min, y_min, x_max, y_max, clipped)) =
            finite_box(shape.get("points"), width, height)
        else {
            counts.degenerate_boxes += 1;
            return None;
        };
        if clipped {
            counts.clipped_boxes += 1;
        }
        let info = shape
            .get("frameforge")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let mut source = info
            .get("source")
            .and_then(Value::as_str)
            .filter(|s| *s == "manual" || *s == "ai")
            .unwrap_or("manual")
            .to_string();
        let mut review_status: Option<String> = info
            .get("review_status")
            .and_then(Value::as_str)
            .map(String::from);
        let mut confidence = shape
            .get("score")
            .filter(|v| !v.is_boolean())
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));

        let src_model = info
            .get("source_model_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let ckpt_sha = info
            .get("checkpoint_sha256")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from);

        if source == "ai" {
            if src_model.is_none() || ckpt_sha.is_none() {
                source = "manual".to_string();
                review_status = None;
            } else if pending {
                if !matches!(review_status.as_deref(), Some("needs_review" | "rejected")) {
                    review_status = Some("needs_review".to_string());
                }
            } else {
                review_status = Some("reviewed".to_string());
            }
        }
        if source == "manual" {
            confidence = None;
            if pending {
                return None;
            }
            if !matches!(review_status.as_deref(), Some("unreviewed" | "reviewed")) {
                review_status = None;
            }
        }
        let id = info
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty() && s.len() <= 128)
            .map(String::from)
            .unwrap_or_else(|| Uuid::new_v4().to_string());

        Some(json!({
            "id": id,
            "class_id": class_id,
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "confidence": confidence,
            "source": source,
            "review_status": review_status,
            "source_model_id": if source == "ai" { src_model } else { None },
            "checkpoint_sha256": if source == "ai" { ckpt_sha } else { None },
        }))
    };

    let mut annotations = Vec::new();
    if let Some(shapes) = doc.get("shapes").and_then(Value::as_array) {
        for s in shapes {
            if let Some(sobj) = s.as_object() {
                if let Some(item) = parse_shape(sobj, false) {
                    annotations.push(item);
                }
            }
        }
    }
    if let Some(suggs) = meta.get("suggestions").and_then(Value::as_array) {
        for s in suggs {
            if let Some(sobj) = s.as_object() {
                if let Some(item) = parse_shape(sobj, true) {
                    annotations.push(item);
                }
            }
        }
    }

    let mut candidates = Vec::new();
    if let Some(cands) = meta.get("negative_candidates").and_then(Value::as_array) {
        for c in cands {
            let Some(cobj) = c.as_object() else { continue };
            let sm = cobj
                .get("source_model_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let cs = cobj
                .get("checkpoint_sha256")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let fp = cobj
                .get("image_fingerprint")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let rs = cobj
                .get("review_status")
                .and_then(Value::as_str)
                .filter(|s| matches!(*s, "needs_review" | "confirmed_negative" | "rejected"));
            if let (Some(sm), Some(cs), Some(fp), Some(rs)) = (sm, cs, fp, rs) {
                let cid = cobj
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| Uuid::new_v4().to_string());
                candidates.push(json!({
                    "id": cid,
                    "source_model_id": sm,
                    "checkpoint_sha256": cs,
                    "image_fingerprint": fp,
                    "review_status": rs,
                    "created_at": cobj.get("created_at").and_then(Value::as_str).unwrap_or(""),
                    "reviewed_at": cobj.get("reviewed_at").cloned().unwrap_or(Value::Null),
                }));
            }
        }
    }

    let has_real_labels = annotations.iter().any(|item| {
        item.get("source").and_then(Value::as_str) == Some("manual")
            || item.get("review_status").and_then(Value::as_str) == Some("reviewed")
    });
    let mut final_status = status.take().unwrap_or_else(|| {
        if doc.get("checked").and_then(Value::as_bool) == Some(true)
            || (default_reviewed && has_real_labels)
        {
            "reviewed".to_string()
        } else {
            "ready".to_string()
        }
    });
    let pending = annotations
        .iter()
        .any(|i| i.get("review_status").and_then(Value::as_str) == Some("needs_review"))
        || candidates
            .iter()
            .any(|c| c.get("review_status").and_then(Value::as_str) == Some("needs_review"));
    if pending {
        final_status = "ready".to_string();
    }

    let mut seen_ids = HashSet::new();
    for item in &mut annotations {
        if let Some(obj) = item.as_object_mut() {
            if obj.get("source").and_then(Value::as_str) == Some("manual")
                && obj.get("review_status").map(Value::is_null).unwrap_or(true)
            {
                let rs = if final_status == "reviewed" {
                    "reviewed"
                } else {
                    "unreviewed"
                };
                obj.insert("review_status".into(), json!(rs));
            }
            let cur_id = obj
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if !seen_ids.insert(cur_id) {
                let new_id = Uuid::new_v4().to_string();
                seen_ids.insert(new_id.clone());
                obj.insert("id".into(), json!(new_id));
            }
        }
    }

    Ok((final_status, annotations, candidates))
}

fn class_names_from(conn: &Connection) -> EngineResult<Vec<String>> {
    let mut stmt = conn.prepare("SELECT name FROM classes ORDER BY class_id")?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
    Ok(rows.collect::<Result<Vec<_>, _>>()?)
}

fn replace_in_db(
    conn: &Connection,
    image_path: &str,
    status: &str,
    annotations: &[Value],
    candidates: &[Value],
) -> EngineResult<()> {
    conn.prepare_cached("DELETE FROM annotations WHERE image_path = ?1")?
        .execute(params![image_path])?;
    conn.prepare_cached("DELETE FROM ai_negative_candidates WHERE image_path = ?1")?
        .execute(params![image_path])?;
    for item in annotations {
        conn.prepare_cached(
            "INSERT INTO annotations(
                annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                confidence, source, review_status, source_model_id, checkpoint_sha256
            ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )?
        .execute(params![
            item.get("id").and_then(Value::as_str).unwrap_or(""),
            image_path,
            item.get("class_id").and_then(Value::as_i64).unwrap_or(0),
            item.get("x_min").and_then(Value::as_f64).unwrap_or(0.0),
            item.get("y_min").and_then(Value::as_f64).unwrap_or(0.0),
            item.get("x_max").and_then(Value::as_f64).unwrap_or(0.0),
            item.get("y_max").and_then(Value::as_f64).unwrap_or(0.0),
            item.get("confidence").and_then(Value::as_f64),
            item.get("source")
                .and_then(Value::as_str)
                .unwrap_or("manual"),
            item.get("review_status")
                .and_then(Value::as_str)
                .unwrap_or("unreviewed"),
            item.get("source_model_id").and_then(Value::as_str),
            item.get("checkpoint_sha256").and_then(Value::as_str),
        ])?;
    }
    for item in candidates {
        conn.prepare_cached(
            "INSERT INTO ai_negative_candidates(
                candidate_id, image_path, source_model_id, checkpoint_sha256,
                image_fingerprint, review_status, created_at, reviewed_at
            ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        )?
        .execute(params![
            item.get("id").and_then(Value::as_str).unwrap_or(""),
            image_path,
            item.get("source_model_id")
                .and_then(Value::as_str)
                .unwrap_or(""),
            item.get("checkpoint_sha256")
                .and_then(Value::as_str)
                .unwrap_or(""),
            item.get("image_fingerprint")
                .and_then(Value::as_str)
                .unwrap_or(""),
            item.get("review_status")
                .and_then(Value::as_str)
                .unwrap_or("needs_review"),
            item.get("created_at").and_then(Value::as_str).unwrap_or(""),
            item.get("reviewed_at").and_then(Value::as_str),
        ])?;
    }
    conn.prepare_cached("UPDATE images SET status = ?1 WHERE path = ?2")?
        .execute(params![status, image_path])?;
    Ok(())
}

enum SidecarWrite {
    Unchanged,
    Failed(Value),
    Stored {
        sha256: String,
        stat: Option<(i64, i64)>,
        digest: String,
        written: bool,
    },
}

fn write_one_sidecar(
    image: &SidecarImage,
    path: &Path,
    state: Option<&StateRow>,
    stat: Option<(i64, i64)>,
    class_names: &[String],
) -> EngineResult<SidecarWrite> {
    if stat.is_none() && !has_labels(image) {
        return Ok(SidecarWrite::Unchanged);
    }
    let digest = db_digest(image, class_names);
    if let (Some(st), Some(fs_stat)) = (state, stat)
        && st.db_digest.as_deref() == Some(digest.as_str())
        && st.mtime_ns == Some(fs_stat.0)
        && st.size == Some(fs_stat.1)
    {
        return Ok(SidecarWrite::Unchanged);
    }
    let unreadable = |err: EngineError| {
        SidecarWrite::Failed(json!({
            "path": path.to_string_lossy(),
            "message": format!("Không đọc được JSON hiện có, không ghi đè: {err}"),
        }))
    };
    let current = match read_json_bytes(path) {
        Ok(current) => current,
        Err(err) => return Ok(unreadable(err)),
    };
    let existing = match current.as_deref().map(decode_json).transpose() {
        Ok(existing) => existing,
        Err(err) => return Ok(unreadable(err)),
    };
    if existing.is_none() && !has_labels(image) {
        return Ok(SidecarWrite::Unchanged);
    }
    let data = encode_doc(&compose(existing.as_ref(), image, class_names))?;
    let written = current.as_deref() != Some(data.as_slice());
    if written && let Err(err) = atomic_write(path, &data) {
        return Ok(SidecarWrite::Failed(json!({
            "path": path.to_string_lossy(),
            "message": format!("Không ghi được JSON: {err}"),
        })));
    }
    Ok(SidecarWrite::Stored {
        sha256: sha256_bytes(&data),
        stat: file_stat(path),
        digest,
        written,
    })
}

pub fn write_conn(conn: &mut Connection, image_paths: Option<&[String]>) -> EngineResult<Value> {
    ensure_state(conn)?;
    let class_names = class_names_from(conn)?;
    let states = load_states(conn, image_paths)?;
    let images = load_images(conn, image_paths)?;
    let mut stats = JsonStats::new();
    let targets: Vec<(&SidecarImage, PathBuf, Option<(i64, i64)>)> = images
        .iter()
        .map(|image| {
            let path = json_path_for(&image.path);
            let stat = if images.len() <= DIRECT_STAT_LIMIT {
                file_stat(&path)
            } else {
                stats.get(&path)
            };
            (image, path, stat)
        })
        .collect();

    // Two images that differ only by extension share one JSON, so each JSON is written by one thread.
    let mut by_json: Vec<(String, Vec<usize>)> = Vec::with_capacity(targets.len());
    let mut group_of: HashMap<String, usize> = HashMap::with_capacity(targets.len());
    for (index, (_, path, _)) in targets.iter().enumerate() {
        let key = norm_case(&path.to_string_lossy());
        match group_of.get(&key) {
            Some(&group) => by_json[group].1.push(index),
            None => {
                group_of.insert(key.clone(), by_json.len());
                by_json.push((key, vec![index]));
            }
        }
    }
    let mut outcomes: Vec<(usize, EngineResult<SidecarWrite>)> = by_json
        .par_iter()
        .flat_map_iter(|(_, indices)| {
            indices.iter().map(|&index| {
                let (image, path, stat) = &targets[index];
                let state = states.get(&image.path);
                (
                    index,
                    write_one_sidecar(image, path, state, *stat, &class_names),
                )
            })
        })
        .collect();
    outcomes.sort_by_key(|(index, _)| *index);

    let mut written_count = 0i64;
    let mut errors = Vec::new();
    let mut failure = None;
    let tx = conn.transaction()?;
    for (index, outcome) in outcomes {
        match outcome {
            Ok(SidecarWrite::Unchanged) => {}
            Ok(SidecarWrite::Failed(error)) => errors.push(error),
            Ok(SidecarWrite::Stored {
                sha256,
                stat,
                digest,
                written,
            }) => {
                written_count += i64::from(written);
                remember_state(&tx, &targets[index].0.path, &sha256, stat, &digest)?;
            }
            Err(err) => failure = Some(err),
        }
    }
    if image_paths.is_none() {
        tx.execute(
            "DELETE FROM sidecar_state WHERE image_path NOT IN (SELECT path FROM images)",
            [],
        )?;
    }
    tx.commit()?;
    if let Some(err) = failure {
        return Err(err);
    }
    Ok(json!({ "written": written_count, "errors": errors }))
}

pub fn sync_conn(
    conn: &mut Connection,
    image_paths: Option<&[String]>,
    default_reviewed: bool,
    added_class_names: &[String],
) -> EngineResult<Value> {
    ensure_state(conn)?;
    let class_names = class_names_from(conn)?;
    let added_labels: HashSet<String> =
        added_class_names.iter().map(|s| s.to_lowercase()).collect();
    let mut counts = ParseCounts::default();
    let mut read_images = Vec::new();
    let mut to_write = Vec::new();
    let mut errors = Vec::new();

    let states = load_states(conn, image_paths)?;
    let images = load_images(conn, image_paths)?;
    let mut stats = JsonStats::new();

    let tx = conn.transaction()?;
    for image in &images {
        let path = json_path_for(&image.path);
        let state = states.get(&image.path);
        let stat = stats.get(&path);
        let Some(fs_stat) = stat else {
            if has_labels(image) {
                to_write.push(image.path.clone());
            }
            continue;
        };
        if added_labels.is_empty() {
            if let Some(st) = state {
                if st.mtime_ns == Some(fs_stat.0) && st.size == Some(fs_stat.1) {
                    continue;
                }
            }
        }
        let data = match read_json_bytes(&path) {
            Ok(Some(d)) => d,
            Ok(None) => continue,
            Err(err) => {
                errors.push(json!({
                    "path": path.to_string_lossy(),
                    "message": format!("Không đọc được JSON: {err}"),
                }));
                continue;
            }
        };
        let digest = sha256_bytes(&data);
        let unchanged = state.map(|st| st.sha256 == digest).unwrap_or(false);
        if unchanged && added_labels.is_empty() {
            tx.execute(
                "UPDATE sidecar_state SET mtime_ns = ?1, size = ?2 WHERE image_path = ?3",
                params![fs_stat.0, fs_stat.1, image.path],
            )?;
            continue;
        }
        if state.is_none() && has_labels(image) {
            to_write.push(image.path.clone());
            continue;
        }
        let mut doc = match decode_json(&data) {
            Ok(d) => d,
            Err(err) => {
                errors.push(json!({
                    "path": path.to_string_lossy(),
                    "message": format!("JSON không hợp lệ, giữ nhãn hiện tại: {err}"),
                }));
                continue;
            }
        };
        if unchanged {
            doc.insert("checked".into(), json!(image.status == "reviewed"));
            doc.insert("frameforge".into(), Value::Null);
            let filtered: Vec<Value> = doc
                .get("shapes")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter(|s| {
                            s.as_object()
                                .and_then(|o| o.get("label"))
                                .and_then(Value::as_str)
                                .map(|l| added_labels.contains(&l.trim().to_lowercase()))
                                .unwrap_or(false)
                        })
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            doc.insert("shapes".into(), Value::Array(filtered));
        }

        let (mut status, mut annotations, mut candidates) = match parse_doc(
            &doc,
            image.width,
            image.height,
            &class_names,
            default_reviewed,
            &mut counts,
        ) {
            Ok(res) => res,
            Err(err) => {
                errors.push(json!({
                    "path": path.to_string_lossy(),
                    "message": format!("JSON không hợp lệ, giữ nhãn hiện tại: {err}"),
                }));
                continue;
            }
        };

        if unchanged {
            if annotations.is_empty() {
                continue;
            }
            for item in &mut annotations {
                if let Some(obj) = item.as_object_mut() {
                    let id = obj.get("id").and_then(Value::as_str).unwrap_or("");
                    let exists = tx
                        .prepare("SELECT 1 FROM annotations WHERE annotation_id = ?1")?
                        .exists(params![id])?;
                    if exists {
                        obj.insert("id".into(), json!(Uuid::new_v4().to_string()));
                    }
                }
            }
            let mut merged = image.annotations.clone();
            merged.extend(annotations);
            annotations = merged;
            candidates = image.negative_candidates.clone();
            status = image.status.clone();
        }

        replace_in_db(&tx, &image.path, &status, &annotations, &candidates)?;
        let refreshed = load_images(&tx, Some(&[image.path.clone()]))?;
        let stored_digest = refreshed
            .first()
            .map(|r| db_digest(r, &class_names))
            .unwrap_or_else(|| {
                db_digest(
                    &SidecarImage {
                        path: image.path.clone(),
                        width: image.width,
                        height: image.height,
                        status: status.clone(),
                        annotations: annotations.clone(),
                        negative_candidates: candidates.clone(),
                    },
                    &class_names,
                )
            });
        remember_state(&tx, &image.path, &digest, Some(fs_stat), &stored_digest)?;
        read_images.push(image.path.clone());
    }
    tx.commit()?;

    let write_res = if !to_write.is_empty() {
        write_conn(conn, Some(&to_write))?
    } else {
        json!({ "written": 0, "errors": [] })
    };
    let written = write_res
        .get("written")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    if let Some(werrs) = write_res.get("errors").and_then(Value::as_array) {
        errors.extend(werrs.iter().cloned());
    }

    Ok(json!({
        "read_images": read_images,
        "written": written,
        "errors": errors,
        "unsupported_shapes": counts.unsupported_shapes,
        "unknown_labels": counts.unknown_labels,
        "degenerate_boxes": counts.degenerate_boxes,
        "clipped_boxes": counts.clipped_boxes,
    }))
}

fn open_conn(project_value: &str) -> EngineResult<Connection> {
    let project = resolve_existing(project_value)?;
    if !has_ext(&project, ".ffproj") || !project.is_file() || !is_frameforge_project(&project)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }
    let conn = connect(&project)?;
    migrate(&conn)?;
    Ok(conn)
}

pub fn sync_project(
    project_value: &str,
    image_paths: Option<&[String]>,
    added_class_names: &[String],
) -> EngineResult<Value> {
    let mut conn = open_conn(project_value)?;
    sync_conn(&mut conn, image_paths, false, added_class_names)
}

pub fn write_project(project_value: &str, image_paths: Option<&[String]>) -> EngineResult<Value> {
    let mut conn = open_conn(project_value)?;
    write_conn(&mut conn, image_paths)
}
