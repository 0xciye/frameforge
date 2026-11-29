use std::collections::HashSet;
use std::path::Path;

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::ProgressFn;
use crate::error::{EngineError, EngineResult};
use crate::media::read_gray_image;
use crate::project_schema::{connect, is_frameforge_project, migrate};
use crate::similarity::{difference_percent, gray_sharpness, gray_signature, similarity_threshold};
use crate::util::{has_ext, resolve_existing};

struct CleanupImage {
    path: String,
    source_id: String,
    frame_index: i64,
    timestamp: f64,
    protected: bool,
}

struct GroupMember {
    path: String,
    sharpness: f64,
    difference: f64,
    protected: bool,
}

fn load_project_images(project: &Path) -> EngineResult<Vec<CleanupImage>> {
    let conn = connect(project)?;
    migrate(&conn)?;
    let labelled: HashSet<String> = {
        let mut stmt = conn.prepare(
            "SELECT DISTINCT image_path FROM annotations WHERE review_status != 'rejected'",
        )?;
        stmt.query_map([], |r| r.get(0))?
            .filter_map(Result::ok)
            .collect()
    };
    let mut stmt =
        conn.prepare("SELECT path, source_id, frame_index, timestamp_seconds, status FROM images")?;
    let mut images: Vec<CleanupImage> = stmt
        .query_map([], |r| {
            let path: String = r.get(0)?;
            let source_id: Option<String> = r.get(1)?;
            let frame_index: Option<i64> = r.get(2)?;
            let timestamp: Option<f64> = r.get(3)?;
            let status: String = r.get(4)?;
            let protected = labelled.contains(&path) || status == "reviewed";
            Ok(CleanupImage {
                path,
                source_id: source_id.unwrap_or_default(),
                frame_index: frame_index.unwrap_or(-1),
                timestamp: timestamp.unwrap_or(0.0),
                protected,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;

    images.sort_by(|a, b| {
        a.source_id
            .cmp(&b.source_id)
            .then_with(|| a.frame_index.cmp(&b.frame_index))
            .then_with(|| a.timestamp.total_cmp(&b.timestamp))
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(images)
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn find_similar_images(
    project_value: &str,
    filter_duplicates_val: Option<&Value>,
    threshold_val: Option<&Value>,
    filter_blurry_val: Option<&Value>,
    blur_threshold_val: Option<&Value>,
    mut progress: Option<ProgressFn<'_>>,
) -> EngineResult<Value> {
    let project = resolve_existing(project_value)?;
    if !has_ext(&project, ".ffproj") || !project.is_file() || !is_frameforge_project(&project)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }
    let threshold = similarity_threshold(threshold_val)?;
    let blur_threshold = match blur_threshold_val {
        None => 60.0,
        Some(v) if v.is_boolean() => return Err(EngineError::msg("Ngưỡng độ nét phải là số.")),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| EngineError::msg("Ngưỡng độ nét phải là số."))?,
    };
    if !blur_threshold.is_finite() || blur_threshold < 0.0 {
        return Err(EngineError::msg("Ngưỡng độ nét không được âm."));
    }
    let filter_duplicates = filter_duplicates_val
        .map(|v| v.as_bool() == Some(true))
        .unwrap_or(true);
    let filter_blurry = filter_blurry_val
        .map(|v| v.as_bool() == Some(true))
        .unwrap_or(true);
    if !filter_duplicates && !filter_blurry {
        return Err(EngineError::msg(
            "Bật ít nhất một bộ lọc: ảnh gần giống hoặc ảnh mờ.",
        ));
    }

    let images = load_project_images(&project)?;
    let total = images.len();

    let mut groups: Vec<Value> = Vec::new();
    let mut blurry: Vec<Value> = Vec::new();
    let mut unreadable: Vec<String> = Vec::new();
    let mut current: Vec<GroupMember> = Vec::new();
    let mut anchor: Option<Vec<f32>> = None;
    let mut anchor_source: Option<String> = None;

    let close_group = |current: &mut Vec<GroupMember>, groups: &mut Vec<Value>| {
        if current.len() < 2 {
            current.clear();
            return;
        }
        let protected_paths: HashSet<String> = current
            .iter()
            .filter(|m| m.protected)
            .map(|m| m.path.clone())
            .collect();
        let keep_paths: HashSet<String> = if !protected_paths.is_empty() {
            protected_paths
        } else {
            let best = current
                .iter()
                .max_by(|a, b| a.sharpness.total_cmp(&b.sharpness))
                .unwrap();
            let mut s = HashSet::new();
            s.insert(best.path.clone());
            s
        };
        let members: Vec<Value> = current
            .iter()
            .map(|m| {
                json!({
                    "path": m.path,
                    "sharpness": round1(m.sharpness),
                    "difference": round2(m.difference),
                    "protected": m.protected,
                    "keep": keep_paths.contains(&m.path),
                })
            })
            .collect();
        groups.push(json!({ "members": members }));
        current.clear();
    };

    // Process in bounded chunks so progress events stream continuously while each chunk runs in parallel.
    const CHUNK_SIZE: usize = 128;
    let mut processed = 0usize;
    if let Some(cb) = progress.as_mut() {
        cb(json!({
            "processed": 0,
            "total": total,
            "groups": 0,
            "blurry": 0,
        }));
    }

    for chunk in images.chunks(CHUNK_SIZE) {
        let measured: Vec<Option<(f64, Option<Vec<f32>>)>> = chunk
            .par_iter()
            .map(|img| {
                let gray = read_gray_image(Path::new(&img.path))?;
                let sharpness = gray_sharpness(&gray);
                let is_blur = filter_blurry && sharpness < blur_threshold && !img.protected;
                let sig = if filter_duplicates && !is_blur {
                    Some(gray_signature(&gray))
                } else {
                    None
                };
                Some((sharpness, sig))
            })
            .collect();

        for (img, meas) in chunk.iter().zip(measured.into_iter()) {
            let Some((sharpness, sig_opt)) = meas else {
                unreadable.push(img.path.clone());
                continue;
            };
            if filter_blurry && sharpness < blur_threshold && !img.protected {
                blurry.push(json!({
                    "path": img.path,
                    "sharpness": round1(sharpness),
                }));
                continue;
            }
            if !filter_duplicates {
                continue;
            }
            let cur_sig = sig_opt.unwrap();
            if let (Some(anc), Some(anc_src)) = (&anchor, &anchor_source) {
                if anc_src == &img.source_id {
                    let diff = difference_percent(anc, &cur_sig);
                    if diff < threshold {
                        current.push(GroupMember {
                            path: img.path.clone(),
                            sharpness,
                            difference: diff,
                            protected: img.protected,
                        });
                        continue;
                    }
                }
            }
            close_group(&mut current, &mut groups);
            current.push(GroupMember {
                path: img.path.clone(),
                sharpness,
                difference: 0.0,
                protected: img.protected,
            });
            anchor = Some(cur_sig);
            anchor_source = Some(img.source_id.clone());
        }

        processed += chunk.len();
        if let Some(cb) = progress.as_mut() {
            cb(json!({
                "processed": processed,
                "total": total,
                "groups": groups.len(),
                "blurry": blurry.len(),
            }));
        }
    }
    close_group(&mut current, &mut groups);

    if let Some(cb) = progress.as_mut() {
        cb(json!({
            "processed": total,
            "total": total,
            "groups": groups.len(),
            "blurry": blurry.len(),
        }));
    }

    let removable: usize = groups
        .iter()
        .filter_map(|g| g.get("members").and_then(Value::as_array))
        .flatten()
        .filter(|m| m.get("keep").and_then(Value::as_bool) == Some(false))
        .count();

    Ok(json!({
        "scanned_images": total - unreadable.len(),
        "unreadable_images": unreadable,
        "groups": groups,
        "duplicate_removable_count": removable,
        "blurry": blurry,
        "blurry_count": blurry.len(),
        "settings": {
            "filter_duplicates": filter_duplicates,
            "similarity_threshold": threshold,
            "filter_blurry": filter_blurry,
            "blur_threshold": blur_threshold,
        },
    }))
}
