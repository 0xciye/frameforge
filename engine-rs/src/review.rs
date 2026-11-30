use std::collections::HashSet;

use rusqlite::params;
use serde_json::{Value, json};

use crate::error::{EngineError, EngineResult};
use crate::project_annotations::enforce_one_box_per_object;
use crate::project_schema::{connect, is_frameforge_project, migrate};
use crate::util::{has_ext, resolve_existing};

pub const MAX_REVIEW: usize = 1_000_000;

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
            return Err(EngineError::msg("Đường dẫn ảnh không hợp lệ."));
        };
        image_paths.push(s.to_string());
    }

    let project = resolve_existing(project_value)?;
    if !has_ext(&project, ".ffproj") || !project.is_file() || !is_frameforge_project(&project)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }

    let mut conn = connect(&project)?;
    migrate(&conn)?;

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
    tx.execute(
        "DELETE FROM review_targets WHERE path IN (
            SELECT image_path FROM ai_negative_candidates WHERE review_status = 'needs_review')",
        [],
    )?;
    let target_count: i64 =
        tx.query_row("SELECT COUNT(*) FROM review_targets", [], |r| r.get(0))?;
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
    let boxed_sql = "SELECT DISTINCT image_path FROM annotations
                     WHERE review_status != 'rejected' AND image_path IN (SELECT path FROM review_targets)";
    let boxed_count: i64 =
        tx.query_row(&format!("SELECT COUNT(*) FROM ({boxed_sql})"), [], |r| {
            r.get(0)
        })?;
    let marked = tx.execute(
        &format!(
            "UPDATE images SET status = 'reviewed'
             WHERE status != 'reviewed' AND path IN ({boxed_sql})
               AND NOT EXISTS (SELECT 1 FROM annotations
                               WHERE annotations.image_path = images.path AND review_status = 'needs_review')"
        ),
        [],
    )? as i64;
    tx.execute("DROP TABLE review_targets", [])?;
    tx.commit()?;

    let unique_requested: HashSet<&String> = image_paths.iter().collect();
    Ok(json!({
        "requested_count": image_paths.len(),
        "accepted_suggestion_count": accepted,
        "reviewed_image_count": marked,
        "skipped_empty_count": target_count - boxed_count,
        "skipped_pending_negative_count": (unique_requested.len() as i64) - target_count,
    }))
}
