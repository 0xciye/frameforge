use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rayon::prelude::*;
use regex::Regex;
use rusqlite::{Connection, params};
use serde_json::{Value, json};

use crate::error::{EngineError, EngineResult};
use crate::project_schema::{connect, is_frameforge_project, migrate};
use crate::sidecar::{self, JsonStats, json_path_for};
use crate::util::{has_ext, norm_case, resolve_existing, utc_now_iso};

pub const IMAGE_EXTENSIONS: &[&str] = &[".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"];
pub const MAX_IMAGES: usize = 100_000;

fn timestamp_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\d{8})_(\d{6})").unwrap())
}

fn is_image_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            let ext = format!(".{}", e.to_lowercase());
            IMAGE_EXTENSIONS.contains(&ext.as_str())
        })
        .unwrap_or(false)
}

fn png_size(header: &[u8]) -> Option<(u32, u32)> {
    if header.len() >= 24 && &header[..8] == b"\x89PNG\r\n\x1a\n" && &header[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([header[16], header[17], header[18], header[19]]);
        let h = u32::from_be_bytes([header[20], header[21], header[22], header[23]]);
        return Some((w, h));
    }
    None
}

fn jpeg_size(path: &Path) -> Option<(u32, u32)> {
    let mut f = File::open(path).ok()?;
    let mut sig = [0u8; 2];
    f.read_exact(&mut sig).ok()?;
    if sig != [0xFF, 0xD8] {
        return None;
    }
    loop {
        let mut b = [0u8; 1];
        f.read_exact(&mut b).ok()?;
        while b[0] == 0xFF {
            f.read_exact(&mut b).ok()?;
        }
        let marker = b[0];
        if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        let mut len_bytes = [0u8; 2];
        f.read_exact(&mut len_bytes).ok()?;
        let length = u16::from_be_bytes(len_bytes) as i64;
        if length < 2 {
            return None;
        }
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            let mut data = [0u8; 5];
            f.read_exact(&mut data).ok()?;
            let h = u16::from_be_bytes([data[1], data[2]]) as u32;
            let w = u16::from_be_bytes([data[3], data[4]]) as u32;
            return Some((w, h));
        }
        f.seek(SeekFrom::Current(length - 2)).ok()?;
    }
}

pub fn image_size(path: &Path) -> Option<(u32, u32)> {
    let mut header = [0u8; 24];
    if let Ok(mut f) = File::open(path) {
        if let Ok(n) = f.read(&mut header) {
            if n >= 24 {
                if let Some((w, h)) = png_size(&header) {
                    if w > 0 && h > 0 {
                        return Some((w, h));
                    }
                }
            }
            if n >= 2 && header[0] == 0xFF && header[1] == 0xD8 {
                if let Some((w, h)) = jpeg_size(path) {
                    if w > 0 && h > 0 {
                        return Some((w, h));
                    }
                }
            }
        }
    }
    let (w, h) = image::image_dimensions(path).ok()?;
    if w > 0 && h > 0 { Some((w, h)) } else { None }
}

fn group_id(folder: &Path, stem: &str) -> String {
    let posix = folder.to_string_lossy().replace('\\', "/");
    if let Some(caps) = timestamp_re().captures(stem) {
        let date = &caps[1];
        let clock = &caps[2];
        format!("labelme:{posix}:{date}_{}", &clock[..3])
    } else {
        format!("labelme:{posix}:file:{stem}")
    }
}

fn walk_images(folder: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![folder.to_path_buf()];
    while let Some(current) = pending.pop() {
        let Ok(rd) = fs::read_dir(&current) else {
            continue;
        };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        let mut subfolders = Vec::new();
        for entry in entries {
            let Ok(ft) = entry.file_type() else { continue };
            let p = entry.path();
            if ft.is_dir() && !ft.is_symlink() {
                subfolders.push(p);
            } else if ft.is_file() && is_image_ext(&p) {
                found.push(p);
            }
        }
        subfolders.reverse();
        pending.extend(subfolders);
    }
    found
}

fn scan_inputs(path_values: &Value) -> EngineResult<Vec<PathBuf>> {
    let list: Vec<String> = match path_values {
        Value::String(s) => vec![s.clone()],
        Value::Array(arr) => {
            if arr.is_empty() || arr.len() > 10_000 {
                return Err(EngineError::msg("Hãy chọn ảnh hoặc thư mục ảnh để nhập."));
            }
            arr.iter()
                .map(|v| {
                    v.as_str()
                        .map(String::from)
                        .unwrap_or_else(|| v.to_string())
                })
                .collect()
        }
        _ => return Err(EngineError::msg("Hãy chọn ảnh hoặc thư mục ảnh để nhập.")),
    };

    let mut images = Vec::new();
    let mut seen = HashSet::new();
    for val in list {
        let path = resolve_existing(&val)?;
        let candidates = if path.is_dir() {
            walk_images(&path)
        } else if path.is_file() && is_image_ext(&path) {
            vec![path]
        } else {
            Vec::new()
        };
        for cand in candidates {
            let key = norm_case(&cand.to_string_lossy());
            if !seen.insert(key) {
                continue;
            }
            images.push(cand);
            if images.len() > MAX_IMAGES {
                return Err(EngineError::msg(format!(
                    "Có hơn {MAX_IMAGES} ảnh; hãy chia nhỏ trước khi nhập."
                )));
            }
        }
    }
    if images.is_empty() {
        return Err(EngineError::msg(
            "Không tìm thấy ảnh được hỗ trợ trong lựa chọn.",
        ));
    }
    Ok(images)
}

pub fn import_images(
    project_value: &str,
    path_values: &Value,
    mark_reviewed: bool,
    dry_run: bool,
) -> EngineResult<Value> {
    let project = resolve_existing(project_value)?;
    if !has_ext(&project, ".ffproj") || !project.is_file() {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }
    if !is_frameforge_project(&project).unwrap_or(false) {
        return Err(EngineError::msg(
            "Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.",
        ));
    }

    let images = scan_inputs(path_values)?;
    let mut conn = connect(&project)?;
    migrate(&conn)?;

    let existing: HashSet<String> = {
        let mut stmt = conn.prepare("SELECT path FROM images")?;
        stmt.query_map([], |r| r.get(0))?
            .filter_map(Result::ok)
            .collect()
    };
    let new_images: Vec<PathBuf> = images
        .iter()
        .filter(|p| !existing.contains(&p.to_string_lossy().into_owned()))
        .cloned()
        .collect();

    let mut json_stats = JsonStats::new();
    let foreign_json = new_images
        .iter()
        .filter(|p| {
            json_stats
                .get(&json_path_for(&p.to_string_lossy()))
                .is_some()
        })
        .count();

    if dry_run {
        return Ok(json!({
            "found_images": images.len(),
            "new_images": new_images.len(),
            "json_images": foreign_json,
            "skipped_existing": images.len() - new_images.len(),
        }));
    }

    let done = import_new_images(&mut conn, &new_images, mark_reviewed)?;
    let mut errors = done.errors;
    let total_errors = errors.len();
    errors.truncate(50);
    let synced = done.synced;
    let read_images_len = synced
        .get("read_images")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);

    Ok(json!({
        "found_images": images.len(),
        "imported_images": done.imported.len(),
        "json_images": read_images_len,
        "labeled_images": done.labeled_images,
        "unlabeled_images": done.imported.len() - done.labeled_images,
        "reviewed_images": done.reviewed_images,
        "box_count": done.box_count,
        "skipped_existing": images.len() - new_images.len(),
        "unsupported_shapes": synced.get("unsupported_shapes").and_then(Value::as_i64).unwrap_or(0),
        "unknown_labels": synced.get("unknown_labels").and_then(Value::as_i64).unwrap_or(0),
        "clipped_boxes": synced.get("clipped_boxes").and_then(Value::as_i64).unwrap_or(0),
        "degenerate_boxes": synced.get("degenerate_boxes").and_then(Value::as_i64).unwrap_or(0),
        "errors": errors,
        "error_count": total_errors,
    }))
}

#[derive(Default)]
pub(crate) struct ImportedImages {
    pub imported: Vec<String>,
    pub labeled_images: usize,
    pub reviewed_images: usize,
    pub box_count: i64,
    pub synced: Value,
    pub errors: Vec<Value>,
}

/// Adds images that are not in the project yet, in place, together with the labels beside them.
pub(crate) fn import_new_images(
    conn: &mut Connection,
    new_images: &[PathBuf],
    mark_reviewed: bool,
) -> EngineResult<ImportedImages> {
    if new_images.is_empty() {
        return Ok(ImportedImages::default());
    }
    let sized: Vec<(PathBuf, Option<(u32, u32)>)> = new_images
        .par_iter()
        .map(|img| (img.clone(), image_size(img)))
        .collect();
    let mut planned: Vec<(PathBuf, u32, u32)> = Vec::with_capacity(sized.len());
    let mut errors: Vec<Value> = Vec::new();
    for (img, size) in sized {
        match size {
            Some((w, h)) => planned.push((img, w, h)),
            None => errors.push(json!({
                "path": img.to_string_lossy(),
                "message": "Không đọc được kích thước ảnh.",
            })),
        }
    }

    let now = utc_now_iso();
    {
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO images(
                    path, source_path, source_id, frame_index, timestamp_seconds, crop_rect_json,
                    sharpness_score, extraction_settings_json, width, height, status
                ) VALUES(?1, ?2, ?3, NULL, NULL, NULL, NULL, NULL, ?4, ?5, 'ready')",
            )?;
            for (img, w, h) in &planned {
                let pstr = img.to_string_lossy().into_owned();
                let parent = img.parent().unwrap_or_else(|| Path::new(""));
                let stem = img
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let sid = group_id(parent, &stem);
                stmt.execute(params![pstr, pstr, sid, *w as i64, *h as i64])?;
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?1)",
            params![now],
        )?;
        tx.commit()?;
    }

    let imported: Vec<String> = planned
        .iter()
        .map(|(p, _, _)| p.to_string_lossy().into_owned())
        .collect();
    let synced = sidecar::sync_conn(conn, Some(&imported), mark_reviewed, &[])?;

    let imported_set: HashSet<&String> = imported.iter().collect();
    let mut per_image: HashMap<String, i64> = HashMap::new();
    {
        let mut stmt =
            conn.prepare("SELECT image_path, COUNT(*) FROM annotations GROUP BY image_path")?;
        for r in stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })? {
            let (p, c) = r?;
            if imported_set.contains(&p) {
                per_image.insert(p, c);
            }
        }
    }
    let labeled_images = per_image.len();
    let box_count: i64 = per_image.values().sum();
    let reviewed_images: usize = {
        let mut stmt = conn.prepare("SELECT path FROM images WHERE status = 'reviewed'")?;
        stmt.query_map([], |row| row.get::<_, String>(0))?
            .filter_map(Result::ok)
            .filter(|p| imported_set.contains(p))
            .count()
    };

    if let Some(serrs) = synced.get("errors").and_then(Value::as_array) {
        errors.extend(serrs.iter().cloned());
    }
    Ok(ImportedImages {
        imported,
        labeled_images,
        reviewed_images,
        box_count,
        synced,
        errors,
    })
}
