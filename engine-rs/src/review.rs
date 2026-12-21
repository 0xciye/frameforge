use std::collections::{HashMap, HashSet};
use std::path::Path;

use rayon::prelude::*;
use rusqlite::{Connection, params};
use serde_json::{Value, json};

use crate::error::{EngineError, EngineResult};
use crate::project_annotations::enforce_one_box_per_object;
use crate::project_schema::{connect, is_frameforge_project, migrate};
use crate::util::{has_ext, resolve_existing, sha256_file, utc_now_iso};

pub const MAX_REVIEW: usize = 1_000_000;

/// Candidates of the empty images being reviewed, grouped by image, and whether each image still
/// holds the bytes every candidate was made from. Hashing happens here, before the write lock.
fn check_empty_candidates(
    conn: &Connection,
    requested: &HashSet<&str>,
) -> EngineResult<(Vec<String>, HashSet<String>)> {
    let mut by_image: HashMap<String, Vec<(Option<String>, String, bool)>> = HashMap::new();
    let mut stmt = conn.prepare(
        "SELECT candidate_id, image_path, image_fingerprint, review_status,
                source_model_id != '' AND length(checkpoint_sha256) = 64
         FROM ai_negative_candidates
         WHERE review_status != 'rejected'
           AND NOT EXISTS (SELECT 1 FROM annotations
                           WHERE annotations.image_path = ai_negative_candidates.image_path
                             AND annotations.review_status != 'rejected')",
    )?;
    let mut rows = stmt.query([])?;
    while let Some(r) = rows.next()? {
        let image_path: String = r.get(1)?;
        if !requested.contains(image_path.as_str()) {
            continue;
        }
        let status: String = r.get(3)?;
        let usable: Option<bool> = r.get(4)?;
        // An already confirmed candidate must still match the file, but is not confirmed again.
        let pending_id = (status == "needs_review").then(|| r.get(0)).transpose()?;
        by_image
            .entry(image_path)
            .or_default()
            .push((pending_id, r.get(2)?, usable == Some(true)));
    }
    let checked: Vec<(String, Vec<String>, bool)> = by_image
        .into_par_iter()
        .map(|(path, cands)| {
            let digest = sha256_file(Path::new(&path)).ok();
            let ok = cands
                .iter()
                .all(|(_, fp, usable)| *usable && digest.as_deref() == Some(fp.as_str()));
            let ids = cands.into_iter().filter_map(|(id, _, _)| id).collect();
            (path, ids, ok)
        })
        .collect();
    let mut confirmable = Vec::new();
    let mut changed = HashSet::new();
    for (path, ids, ok) in checked {
        if ok {
            confirmable.extend(ids);
        } else {
            changed.insert(path);
        }
    }
    Ok((confirmable, changed))
}

pub fn review_images(project_value: &str, image_paths_val: &Value) -> EngineResult<Value> {
    let Some(arr) = image_paths_val.as_array() else {
        return Err(EngineError::msg(format!(
            "Hãy chọn từ 1 đến {MAX_REVIEW} ảnh để duyệt."
        )));
    };
    if arr.is_empty() || arr.len() > MAX_REVIEW {
        return Err(EngineError::msg(format!(
            "Hãy chọn từ 1 đến {MAX_REVIEW} ảnh để duyệt."
        )));
    }
    let mut image_paths = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str().filter(|s| !s.is_empty()) else {
            return Err(EngineError::msg("Đường dẫn ảnh không đúng."));
        };
        image_paths.push(s.to_string());
    }

    let project = resolve_existing(project_value)?;
    if !has_ext(&project, ".ffproj") || !project.is_file() || !is_frameforge_project(&project)? {
        return Err(EngineError::msg(
            "Dữ liệu FrameForge của thư mục không đọc được. Hãy mở lại thư mục.",
        ));
    }

    let mut conn = connect(&project)?;
    migrate(&conn)?;

    let requested: HashSet<&str> = image_paths.iter().map(String::as_str).collect();
    let (confirmable, changed) = check_empty_candidates(&conn, &requested)?;

    let tx = conn.transaction()?;
    tx.execute(
        "CREATE TEMP TABLE review_targets(path TEXT PRIMARY KEY)",
        [],
    )?;
    {
        let mut ins = tx.prepare(
            "INSERT OR IGNORE INTO review_targets(path) SELECT ?1 WHERE EXISTS (SELECT 1 FROM images WHERE path = ?2)",
        )?;
        for p in &image_paths {
            ins.execute(params![p, p])?;
        }
    }
    let mut skipped_changed = 0usize;
    {
        let mut del = tx.prepare("DELETE FROM review_targets WHERE path = ?1")?;
        for p in &changed {
            skipped_changed += del.execute(params![p])?;
        }
    }
    // Not known to be empty: every box the model found was cut by the crop edge, or the user
    // already answered that the image is not empty.
    let skipped_not_empty = tx.execute(
        "DELETE FROM review_targets
         WHERE (path IN (SELECT image_path FROM ai_inference_attempts)
                OR path IN (SELECT image_path FROM ai_negative_candidates WHERE review_status = 'rejected'))
           AND path IN (SELECT path FROM images WHERE status != 'reviewed')
           AND NOT EXISTS (SELECT 1 FROM annotations
                           WHERE image_path = review_targets.path AND review_status != 'rejected')",
        [],
    )?;
    {
        let now = utc_now_iso();
        let mut confirm = tx.prepare(
            "UPDATE ai_negative_candidates SET review_status = 'confirmed_negative', reviewed_at = ?1
             WHERE candidate_id = ?2 AND review_status = 'needs_review'
               AND image_path IN (SELECT path FROM review_targets)
               AND NOT EXISTS (SELECT 1 FROM annotations
                               WHERE annotations.image_path = ai_negative_candidates.image_path
                                 AND annotations.review_status != 'rejected')",
        )?;
        for id in &confirmable {
            confirm.execute(params![now, id])?;
        }
    }
    let skipped_pending_negative = tx.execute(
        "DELETE FROM review_targets WHERE path IN (
            SELECT image_path FROM ai_negative_candidates WHERE review_status = 'needs_review')",
        [],
    )?;
    let accepted = tx.execute(
        "UPDATE annotations SET review_status = 'reviewed'
         WHERE source = 'ai' AND review_status = 'needs_review'
           AND source_model_id IS NOT NULL AND source_model_id != ''
           AND length(checkpoint_sha256) = 64
           AND image_path IN (SELECT path FROM review_targets)",
        [],
    )? as i64;
    let class_names: Vec<String> = tx
        .prepare("SELECT name FROM classes ORDER BY class_id")?
        .query_map([], |r| r.get(0))?
        .collect::<Result<_, _>>()?;
    let crowded: Vec<String> = tx
        .prepare(
            "SELECT image_path FROM annotations
             WHERE review_status != 'rejected' AND image_path IN (SELECT path FROM review_targets)
             GROUP BY image_path HAVING COUNT(*) > 1",
        )?
        .query_map([], |r| r.get(0))?
        .collect::<Result<_, _>>()?;
    for image_path in &crowded {
        enforce_one_box_per_object(&tx, image_path, &class_names)?;
    }
    let empty_marked = tx.execute(
        "UPDATE images SET status = 'reviewed'
         WHERE status != 'reviewed' AND path IN (SELECT path FROM review_targets)
           AND NOT EXISTS (SELECT 1 FROM annotations
                           WHERE annotations.image_path = images.path AND review_status != 'rejected')",
        [],
    )?;
    let boxed_marked = tx.execute(
        "UPDATE images SET status = 'reviewed'
         WHERE status != 'reviewed' AND path IN (SELECT path FROM review_targets)
           AND NOT EXISTS (SELECT 1 FROM annotations
                           WHERE annotations.image_path = images.path AND review_status = 'needs_review')",
        [],
    )?;
    tx.execute("DROP TABLE review_targets", [])?;
    tx.commit()?;

    Ok(json!({
        "requested_count": image_paths.len(),
        "accepted_suggestion_count": accepted,
        "reviewed_image_count": boxed_marked + empty_marked,
        "reviewed_empty_count": empty_marked,
        "skipped_not_empty_count": skipped_not_empty,
        "skipped_changed_count": skipped_changed,
        "skipped_pending_negative_count": skipped_pending_negative,
    }))
}
