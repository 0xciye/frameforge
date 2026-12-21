use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use rayon::prelude::*;
use rusqlite::{Connection, params, params_from_iter};
use serde_json::{Map, Value, json};
use uuid::Uuid;
use windows::Wdk::Storage::FileSystem::NtFlushBuffersFileEx;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::IO::IO_STATUS_BLOCK;

use crate::ProgressFn;
use crate::error::{EngineError, EngineResult};
use crate::media::{IMAGE_EXTENSIONS, is_image_ext};
use crate::project_schema::{INSERT_ANNOTATION, connect, migrate, resolve_project};
use crate::util::{norm_case, sha256_bytes};

pub const LABELME_VERSION: &str = "4.2.0";
pub const FORMAT_VERSION: i64 = 1;
pub const MAX_JSON_BYTES: u64 = 64 * 1024 * 1024;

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

fn stat_of(meta: &fs::Metadata) -> (i64, i64) {
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0);
    (mtime_ns, meta.len() as i64)
}

fn file_stat(path: &Path) -> Option<(i64, i64)> {
    let meta = fs::metadata(path).ok()?;
    meta.is_file().then(|| stat_of(&meta))
}

/// Below this many images, look at each JSON directly instead of listing its whole folder.
const DIRECT_STAT_LIMIT: usize = 64;

#[derive(Default)]
struct FolderListing {
    json: HashMap<String, (i64, i64)>,
    /// Image names by name without extension.
    images: HashMap<String, Vec<String>>,
}

/// Finds the JSON of an image: `a.png` has `a.json`. When `a.bmp` lies beside it, `a.json` belongs
/// to the image it names and the other one has `a.bmp.frameforge.json`.
pub struct LabelFiles {
    list_folders: bool,
    folders: HashMap<PathBuf, FolderListing>,
}

fn lower_name(path: &Path) -> String {
    norm_case(&path.file_name().unwrap_or_default().to_string_lossy())
}

fn own_json_path(image: &Path) -> PathBuf {
    let mut name = image.file_name().unwrap_or_default().to_os_string();
    name.push(".frameforge.json");
    image.with_file_name(name)
}

/// The image a JSON says it describes, by lower-case file name.
fn named_image(json_path: &Path) -> Option<String> {
    let doc = decode_json(&read_json_bytes(json_path).ok()??).ok()?;
    let name = doc.get("imagePath")?.as_str()?;
    Some(norm_case(name.rsplit(['/', '\\']).next()?))
}

impl LabelFiles {
    pub fn new(image_count: usize) -> Self {
        Self {
            list_folders: image_count > DIRECT_STAT_LIMIT,
            folders: HashMap::new(),
        }
    }

    /// The JSON path of an image, with the time and size of the file when it exists.
    pub fn find(&mut self, image_path: &str) -> (PathBuf, Option<(i64, i64)>) {
        let image = Path::new(image_path);
        let own = own_json_path(image);
        if let Some(stat) = self.stat(&own) {
            return (own, Some(stat));
        }
        let shared = image.with_extension("json");
        let name = lower_name(image);
        let mut others = self.same_name_images(image);
        others.retain(|other| {
            *other != name
                && self
                    .stat(&own_json_path(&image.with_file_name(other)))
                    .is_none()
        });
        if !others.is_empty() {
            let named = named_image(&shared).filter(|n| *n == name || others.contains(n));
            let is_owner = match named {
                Some(named) => named == name,
                None => others.iter().all(|other| name < *other),
            };
            if !is_owner {
                return (own, None);
            }
        }
        let stat = self.stat(&shared);
        (shared, stat)
    }

    fn stat(&mut self, json_path: &Path) -> Option<(i64, i64)> {
        if self.list_folders {
            let name = lower_name(json_path);
            self.listing(json_path).json.get(&name).copied()
        } else {
            file_stat(json_path)
        }
    }

    /// Images in the folder with the name of `image` but any extension, itself included.
    fn same_name_images(&mut self, image: &Path) -> Vec<String> {
        if self.list_folders {
            let stem = norm_case(&image.file_stem().unwrap_or_default().to_string_lossy());
            let images = &self.listing(image).images;
            return images.get(&stem).cloned().unwrap_or_default();
        }
        IMAGE_EXTENSIONS
            .iter()
            .map(|ext| image.with_extension(&ext[1..]))
            .filter(|path| path.is_file())
            .map(|path| lower_name(&path))
            .collect()
    }

    fn listing(&mut self, file: &Path) -> &FolderListing {
        let folder = file.parent().unwrap_or(Path::new("")).to_path_buf();
        self.folders.entry(folder).or_insert_with_key(|folder| {
            let mut listing = FolderListing::default();
            for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
                let path = entry.path();
                let name = lower_name(&path);
                if is_image_ext(&path) {
                    let stem = norm_case(&path.file_stem().unwrap_or_default().to_string_lossy());
                    listing.images.entry(stem).or_default().push(name);
                } else if name.ends_with(".json")
                    && let Ok(meta) = entry.metadata()
                    && meta.is_file()
                {
                    listing.json.insert(name, stat_of(&meta));
                }
            }
            listing
        })
    }
}

fn read_json_bytes(path: &Path) -> EngineResult<Option<Vec<u8>>> {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(EngineError::Io(e)),
    };
    if meta.len() > MAX_JSON_BYTES {
        return Err(EngineError::msg("tệp nhãn quá lớn"));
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
        _ => Err(EngineError::msg("không phải tệp nhãn LabelMe")),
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
    if let Some(w) = &wanted
        && w.is_empty()
    {
        return Ok(Vec::new());
    }

    // A short list is looked up by path; a long one reads the whole table and keeps what it needs.
    let lookup: &[String] = wanted.as_deref().filter(|w| w.len() <= 500).unwrap_or(&[]);
    let filter = |column: &str| {
        if lookup.is_empty() {
            String::new()
        } else {
            format!("WHERE {column} IN ({})", vec!["?"; lookup.len()].join(","))
        }
    };

    let mut images_map: HashMap<String, SidecarImage> = HashMap::new();
    let mut order: Vec<String> = Vec::new();

    let mut stmt = conn.prepare(&format!(
        "SELECT path, width, height, status FROM images {} ORDER BY rowid",
        filter("path")
    ))?;
    for image in stmt.query_map(params_from_iter(lookup), |row| {
        Ok(SidecarImage {
            path: row.get(0)?,
            width: row.get(1)?,
            height: row.get(2)?,
            status: row.get(3)?,
            annotations: Vec::new(),
            negative_candidates: Vec::new(),
        })
    })? {
        let image = image?;
        order.push(image.path.clone());
        images_map.insert(image.path.clone(), image);
    }

    let mut stmt = conn.prepare(&format!(
        "SELECT annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                confidence, source, review_status, source_model_id, checkpoint_sha256
         FROM annotations {} ORDER BY rowid",
        filter("image_path")
    ))?;
    for row in stmt.query_map(params_from_iter(lookup), |row| {
        let image_path: String = row.get(1)?;
        Ok((
            image_path,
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
        let (image_path, annotation) = row?;
        if let Some(image) = images_map.get_mut(&image_path) {
            image.annotations.push(annotation);
        }
    }

    let mut stmt = conn.prepare(&format!(
        "SELECT candidate_id, image_path, source_model_id, checkpoint_sha256,
                image_fingerprint, review_status, created_at, reviewed_at
         FROM ai_negative_candidates {} ORDER BY rowid",
        filter("image_path")
    ))?;
    for row in stmt.query_map(params_from_iter(lookup), |row| {
        let image_path: String = row.get(1)?;
        Ok((
            image_path,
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
        let (image_path, candidate) = row?;
        if let Some(image) = images_map.get_mut(&image_path) {
            image.negative_candidates.push(candidate);
        }
    }

    Ok(wanted
        .unwrap_or(order)
        .iter()
        .filter_map(|path| images_map.remove(path))
        .collect())
}

/// What the JSON of an image says about it. Boxes count by class name, as in the JSON, so
/// changing the class list leaves the digest of every image whose boxes keep their names.
fn db_digest(image: &SidecarImage, class_names: &[String]) -> String {
    let labels: Vec<Option<&String>> = image
        .annotations
        .iter()
        .map(|ann| class_names.get(ann["class_id"].as_i64().unwrap_or(0) as usize))
        .collect();
    let boxes: Vec<Value> = image
        .annotations
        .iter()
        .map(|ann| {
            let mut ann = ann.clone();
            if let Some(fields) = ann.as_object_mut() {
                fields.remove("class_id");
            }
            ann
        })
        .collect();
    let content = json!([
        image.status,
        image.width,
        image.height,
        labels,
        boxes,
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
    removed_class: Option<&str>,
) -> Map<String, Value> {
    let mut class_ids = class_id_map(class_names);
    if let Some(name) = removed_class {
        // Still a known label here, so its shapes are dropped instead of kept as unknown ones.
        class_ids.insert(name.trim().to_lowercase(), -1);
    }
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
            if let Some(sobj) = s.as_object()
                && let Some(id) = sobj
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

    // Shapes without the ID of a box here are matched by position: other tools write no ID, and
    // boxes copied from another image got a new one.
    let box_ids: HashSet<&str> = image
        .annotations
        .iter()
        .filter_map(|ann| ann["id"].as_str())
        .collect();
    let mut by_box: HashMap<(String, i64, i64, i64, i64), Map<String, Value>> = HashMap::new();
    for s in &old_shapes {
        let has_ff_id = s
            .get("frameforge")
            .and_then(Value::as_object)
            .and_then(|f| f.get("id"))
            .and_then(Value::as_str)
            .is_some_and(|id| box_ids.contains(id));
        if is_managed_shape(&Value::Object(s.clone()), &class_ids)
            && !has_ff_id
            && let Some((x1, y1, x2, y2, _)) =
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

/// Writes `data` beside `path` under a temporary name, on its way to the disk but not yet safe
/// from a power cut: call `flush_disk` before `path` is replaced.
fn write_temp(path: &Path, data: &[u8]) -> EngineResult<PathBuf> {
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
        // NTFS keeps a tiny file inside its file table, and flushing one then flushes the whole
        // journal: 10 times slower. A file that was once this large keeps its own cluster.
        let tiny = data.len() < 1024;
        if tiny {
            f.set_len(4096)?;
        }
        f.write_all(data)?;
        if tiny {
            f.set_len(data.len() as u64)?;
        }
        send_to_disk(&f)?;
        Ok(())
    })();
    match write_res {
        Ok(()) => Ok(tmp_path),
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(err)
        }
    }
}

/// Hands the data of a file to the disk without waiting for the disk to empty its own cache,
/// which is what makes `sync_all` slow. File systems other than NTFS get the full `sync_all`.
fn send_to_disk(file: &File) -> std::io::Result<()> {
    const FLUSH_FLAGS_NO_SYNC: u32 = 2;
    let mut io_status = IO_STATUS_BLOCK::default();
    // SAFETY: the handle is open for writing and `io_status` outlives this synchronous call.
    let status = unsafe {
        NtFlushBuffersFileEx(
            HANDLE(file.as_raw_handle()),
            FLUSH_FLAGS_NO_SYNC,
            std::ptr::null(),
            0,
            &mut io_status,
        )
    };
    if status.is_ok() {
        Ok(())
    } else {
        file.sync_all()
    }
}

/// Empties the cache of the disk holding `file`, so everything sent there before is safe.
fn flush_disk(file: &Path) -> std::io::Result<()> {
    File::options().write(true).open(file)?.sync_all()
}

fn replace_with_temp(tmp_path: &Path, path: &Path) -> std::io::Result<()> {
    fs::rename(tmp_path, path).inspect_err(|_| {
        let _ = fs::remove_file(tmp_path);
    })
}

fn atomic_write(path: &Path, data: &[u8]) -> EngineResult<()> {
    let tmp_path = write_temp(path, data)?;
    if let Err(err) = flush_disk(&tmp_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(replace_with_temp(&tmp_path, path)?)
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
    if let (Some(w), Some(h)) = (dw, dh)
        && w > 0
        && h > 0
        && (w != width || h != height)
    {
        return Err(EngineError::msg(format!(
            "Tệp nhãn ghi kích thước {w}×{h} nhưng ảnh là {width}×{height}"
        )));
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
            if let Some(sobj) = s.as_object()
                && let Some(item) = parse_shape(sobj, false)
            {
                annotations.push(item);
            }
        }
    }
    if let Some(suggs) = meta.get("suggestions").and_then(Value::as_array) {
        for s in suggs {
            if let Some(sobj) = s.as_object()
                && let Some(item) = parse_shape(sobj, true)
            {
                annotations.push(item);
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

const TAKEN_BOX_ID: &str =
    "SELECT 1 FROM annotations WHERE annotation_id = ?1 AND image_path != ?2";
const TAKEN_CANDIDATE_ID: &str =
    "SELECT 1 FROM ai_negative_candidates WHERE candidate_id = ?1 AND image_path != ?2";

/// Gives a new ID to every item whose ID already belongs to another image.
fn renew_taken_ids(
    conn: &Connection,
    taken: &str,
    image_path: &str,
    items: &mut [Value],
) -> EngineResult<()> {
    let mut stmt = conn.prepare_cached(taken)?;
    for item in items {
        if stmt.exists(params![item["id"].as_str(), image_path])? {
            item["id"] = json!(Uuid::new_v4().to_string());
        }
    }
    Ok(())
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
        conn.prepare_cached(INSERT_ANNOTATION)?.execute(params![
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

/// How many JSON files share one flush of the disk.
const WRITE_BATCH: usize = 512;

enum SidecarWrite {
    Unchanged,
    Failed(Value),
    /// The new content waits in `tmp_path` for the rest of its batch.
    Staged {
        tmp_path: PathBuf,
        sha256: String,
        digest: String,
    },
    Stored {
        sha256: String,
        stat: Option<(i64, i64)>,
        digest: String,
        written: bool,
    },
}

fn save_failed(path: &Path, err: impl std::fmt::Display) -> SidecarWrite {
    SidecarWrite::Failed(json!({
        "path": path.to_string_lossy(),
        "message": format!("Không lưu được tệp nhãn: {err}"),
    }))
}

/// Puts the staged files of a batch in place. One flush covers all of them, and no JSON is
/// replaced before its new content is safe on the disk.
fn finish_batch(batch: &mut [(usize, &Path, EngineResult<SidecarWrite>)]) {
    let mut folders: HashMap<PathBuf, PathBuf> = HashMap::new();
    for (_, _, outcome) in batch.iter() {
        if let Ok(SidecarWrite::Staged { tmp_path, .. }) = outcome
            && let Some(folder) = tmp_path.parent()
        {
            folders.insert(folder.to_path_buf(), tmp_path.clone());
        }
    }
    // Folders can be links to other disks, so each one gets its own flush.
    let failed: HashMap<PathBuf, String> = folders
        .into_iter()
        .filter_map(|(folder, tmp_path)| {
            let err = flush_disk(&tmp_path).err()?;
            Some((folder, err.to_string()))
        })
        .collect();
    batch.par_iter_mut().for_each(|(_, path, outcome)| {
        let Ok(SidecarWrite::Staged {
            tmp_path,
            sha256,
            digest,
        }) = outcome
        else {
            return;
        };
        let flush_error = tmp_path.parent().and_then(|folder| failed.get(folder));
        let next = if let Some(err) = flush_error {
            let _ = fs::remove_file(&*tmp_path);
            save_failed(path, err)
        } else if let Err(err) = replace_with_temp(tmp_path, path) {
            save_failed(path, err)
        } else {
            SidecarWrite::Stored {
                sha256: std::mem::take(sha256),
                stat: file_stat(path),
                digest: std::mem::take(digest),
                written: true,
            }
        };
        *outcome = Ok(next);
    });
}

fn write_one_sidecar(
    image: &SidecarImage,
    path: &Path,
    state: Option<&StateRow>,
    stat: Option<(i64, i64)>,
    class_names: &[String],
    removed_class: Option<&str>,
    staged: bool,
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
            "message": format!("Không đọc được tệp nhãn cũ nên chưa lưu: {err}"),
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
    let data = encode_doc(&compose(
        existing.as_ref(),
        image,
        class_names,
        removed_class,
    ))?;
    let written = current.as_deref() != Some(data.as_slice());
    if written && staged {
        return Ok(match write_temp(path, &data) {
            Ok(tmp_path) => SidecarWrite::Staged {
                tmp_path,
                sha256: sha256_bytes(&data),
                digest,
            },
            Err(err) => save_failed(path, err),
        });
    }
    if written && let Err(err) = atomic_write(path, &data) {
        return Ok(save_failed(path, err));
    }
    Ok(SidecarWrite::Stored {
        sha256: sha256_bytes(&data),
        stat: file_stat(path),
        digest,
        written,
    })
}

pub fn write_conn(conn: &mut Connection, image_paths: Option<&[String]>) -> EngineResult<Value> {
    write_labels(conn, image_paths, None, None)
}

/// Writes images that lost their boxes of a class just deleted, and removes its shapes from their JSON.
pub fn write_without_class(
    conn: &mut Connection,
    image_paths: &[String],
    removed_class: &str,
    progress: Option<ProgressFn<'_>>,
) -> EngineResult<Value> {
    write_labels(conn, Some(image_paths), Some(removed_class), progress)
}

fn write_labels(
    conn: &mut Connection,
    image_paths: Option<&[String]>,
    removed_class: Option<&str>,
    mut progress: Option<ProgressFn<'_>>,
) -> EngineResult<Value> {
    ensure_state(conn)?;
    let class_names = class_names_from(conn)?;
    let states = load_states(conn, image_paths)?;
    let images = load_images(conn, image_paths)?;
    let mut label_files = LabelFiles::new(images.len());
    let targets: Vec<(&SidecarImage, PathBuf, Option<(i64, i64)>)> = images
        .iter()
        .map(|image| {
            let (path, stat) = label_files.find(&image.path);
            (image, path, stat)
        })
        .collect();

    // Images that cannot be read right now can still end up on one JSON; one thread writes each JSON.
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
    let mut outcomes = Vec::with_capacity(targets.len());
    for groups in by_json.chunks(WRITE_BATCH) {
        let mut batch: Vec<(usize, &Path, EngineResult<SidecarWrite>)> = groups
            .par_iter()
            .flat_map_iter(|(_, indices)| {
                // Images sharing a JSON build on each other's result, so theirs is written at once.
                let staged = indices.len() == 1 && by_json.len() > 1;
                let (targets, states, class_names) = (&targets, &states, &class_names);
                indices.iter().map(move |&index| {
                    let (image, path, stat) = &targets[index];
                    let state = states.get(&image.path);
                    let outcome = write_one_sidecar(
                        image,
                        path,
                        state,
                        *stat,
                        class_names,
                        removed_class,
                        staged,
                    );
                    (index, path.as_path(), outcome)
                })
            })
            .collect();
        finish_batch(&mut batch);
        outcomes.append(&mut batch);
        if let Some(report) = progress.as_mut() {
            report(json!({
                "stage": "labels_written",
                "completed_images": outcomes.len(),
                "total_images": targets.len(),
            }));
        }
    }
    outcomes.sort_by_key(|(index, _, _)| *index);

    let mut written_count = 0i64;
    let mut errors = Vec::new();
    let mut failure = None;
    let tx = conn.transaction()?;
    for (index, _, outcome) in outcomes {
        match outcome {
            Ok(SidecarWrite::Unchanged) => {}
            Ok(SidecarWrite::Failed(error)) => errors.push(error),
            Ok(SidecarWrite::Staged { .. }) => unreachable!("finish_batch settles staged files"),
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
    let mut label_files = LabelFiles::new(images.len());

    let tx = conn.transaction()?;
    for image in &images {
        let (path, stat) = label_files.find(&image.path);
        let state = states.get(&image.path);
        let Some(fs_stat) = stat else {
            if has_labels(image) {
                to_write.push(image.path.clone());
            }
            continue;
        };
        if added_labels.is_empty()
            && let Some(st) = state
            && st.mtime_ns == Some(fs_stat.0)
            && st.size == Some(fs_stat.1)
        {
            continue;
        }
        let data = match read_json_bytes(&path) {
            Ok(Some(d)) => d,
            Ok(None) => continue,
            Err(err) => {
                errors.push(json!({
                    "path": path.to_string_lossy(),
                    "message": format!("Không đọc được tệp nhãn: {err}"),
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
                    "message": format!("Tệp nhãn bị hỏng, giữ nhãn đang có: {err}"),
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
                    "message": format!("Tệp nhãn bị hỏng, giữ nhãn đang có: {err}"),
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

        // An image copied together with its JSON brings the IDs of the original along.
        renew_taken_ids(&tx, TAKEN_BOX_ID, &image.path, &mut annotations)?;
        renew_taken_ids(&tx, TAKEN_CANDIDATE_ID, &image.path, &mut candidates)?;
        replace_in_db(&tx, &image.path, &status, &annotations, &candidates)?;
        let refreshed = load_images(&tx, Some(std::slice::from_ref(&image.path)))?;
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
    let project = resolve_project(project_value)?;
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

pub fn write_project(
    project_value: &str,
    image_paths: Option<&[String]>,
    progress: Option<ProgressFn<'_>>,
) -> EngineResult<Value> {
    let mut conn = open_conn(project_value)?;
    write_labels(&mut conn, image_paths, None, progress)
}
