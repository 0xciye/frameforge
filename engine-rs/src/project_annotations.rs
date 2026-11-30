use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;

use rusqlite::{Connection, params};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::box_rules::{ObjectBox, redundant_boxes};
use crate::error::{EngineError, EngineResult};
use crate::models::verified_checkpoint_record;
use crate::project_schema::{
    clear_image_labels, connect, inference_attempted, is_frameforge_project, migrate,
    record_inference_attempt,
};
use crate::util::{
    expand_user, has_ext, is_valid_sha256, resolve_existing, sha256_bytes, utc_now_iso,
};

fn is_active(ann: &Value) -> bool {
    ann["review_status"].as_str() != Some("rejected")
}

fn object_box(ann: &Value) -> ObjectBox {
    let coord = |key: &str| ann[key].as_f64().unwrap_or(0.0);
    ObjectBox {
        class_id: ann["class_id"].as_i64().unwrap_or(-1),
        bbox: [
            coord("x_min"),
            coord("y_min"),
            coord("x_max"),
            coord("y_max"),
        ],
        confidence: (ann["source"].as_str() == Some("ai"))
            .then(|| ann["confidence"].as_f64().unwrap_or(0.0)),
    }
}

/// Keeps the most confident box per object: a redundant AI box becomes a `rejected` tombstone, a
/// redundant manual box is removed.
fn drop_redundant_annotations(annotations: &mut Vec<Value>, class_names: &[String]) {
    let active: Vec<usize> = (0..annotations.len())
        .filter(|&i| is_active(&annotations[i]))
        .collect();
    let boxes: Vec<ObjectBox> = active
        .iter()
        .map(|&i| object_box(&annotations[i]))
        .collect();
    let mut removed = vec![false; annotations.len()];
    for (&i, drop) in active.iter().zip(redundant_boxes(&boxes, class_names)) {
        if !drop {
            continue;
        }
        if annotations[i]["source"].as_str() == Some("ai") {
            annotations[i]["review_status"] = json!("rejected");
        } else {
            removed[i] = true;
        }
    }
    let mut index = 0;
    annotations.retain(|_| {
        index += 1;
        !removed[index - 1]
    });
}

/// Applies the one-box-per-object rule to labels already stored for `image_path`.
pub fn enforce_one_box_per_object(
    conn: &Connection,
    image_path: &str,
    class_names: &[String],
) -> EngineResult<()> {
    let mut annotations: Vec<Value> = conn
        .prepare_cached(
            "SELECT annotation_id, class_id, x_min, y_min, x_max, y_max, confidence, source,
                    review_status FROM annotations WHERE image_path = ?1 ORDER BY rowid",
        )?
        .query_map(params![image_path], |r| {
            Ok(json!({
                "id": r.get::<_, String>(0)?,
                "class_id": r.get::<_, i64>(1)?,
                "x_min": r.get::<_, f64>(2)?,
                "y_min": r.get::<_, f64>(3)?,
                "x_max": r.get::<_, f64>(4)?,
                "y_max": r.get::<_, f64>(5)?,
                "confidence": r.get::<_, Option<f64>>(6)?,
                "source": r.get::<_, String>(7)?,
                "review_status": r.get::<_, String>(8)?,
            }))
        })?
        .collect::<Result<_, _>>()?;
    let before: HashMap<String, bool> = annotations
        .iter()
        .map(|a| (a["id"].as_str().unwrap_or("").to_string(), is_active(a)))
        .collect();
    drop_redundant_annotations(&mut annotations, class_names);
    let after: HashMap<&str, bool> = annotations
        .iter()
        .map(|a| (a["id"].as_str().unwrap_or(""), is_active(a)))
        .collect();
    for (id, was_active) in &before {
        match after.get(id.as_str()) {
            None => {
                conn.prepare_cached("DELETE FROM annotations WHERE annotation_id = ?1")?
                    .execute(params![id])?;
            }
            Some(false) if *was_active => {
                conn.prepare_cached(
                    "UPDATE annotations SET review_status = 'rejected' WHERE annotation_id = ?1",
                )?
                .execute(params![id])?;
            }
            Some(_) => {}
        }
    }
    Ok(())
}

struct ExistingAnn {
    class_id: i64,
    x_min: f64,
    y_min: f64,
    x_max: f64,
    y_max: f64,
    confidence: Option<f64>,
    source: String,
    review_status: String,
    source_model_id: Option<String>,
    checkpoint_sha256: Option<String>,
}

pub fn save_annotations(
    path_value: &str,
    image_path: &str,
    annotations_val: &Value,
    image_status: &str,
    image_fingerprint: &str,
) -> EngineResult<Value> {
    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }
    if image_status != "ready" && image_status != "reviewed" {
        return Err(EngineError::msg("Trạng thái ảnh không hợp lệ."));
    }
    let Some(anns) = annotations_val.as_array() else {
        return Err(EngineError::msg(
            "Danh sách nhãn phải là một mảng có tối đa 10000 box.",
        ));
    };
    if anns.len() > 10_000 {
        return Err(EngineError::msg(
            "Danh sách nhãn phải là một mảng có tối đa 10000 box.",
        ));
    }
    let image_file = expand_user(image_path);
    if !image_file.is_file() {
        return Err(EngineError::msg("Không tìm thấy ảnh để lưu nhãn."));
    }
    if !is_valid_sha256(image_fingerprint) {
        return Err(EngineError::msg("Thiếu fingerprint ảnh đã preview."));
    }
    if sha256_bytes(&fs::read(&image_file)?) != image_fingerprint {
        return Err(EngineError::msg(
            "Ảnh đã thay đổi trên đĩa. Hãy tải lại ảnh trước khi lưu nhãn.",
        ));
    }
    if !is_frameforge_project(&path).unwrap_or(false) {
        return Err(EngineError::msg(
            "Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.",
        ));
    }

    let mut conn = connect(&path)?;
    migrate(&conn)?;

    let (width, height): (i64, i64) = conn
        .query_row(
            "SELECT width, height FROM images WHERE path = ?1",
            params![image_path],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .map_err(|_| EngineError::msg("Ảnh không thuộc dự án hiện tại."))?;
    if width <= 0 || height <= 0 {
        return Err(EngineError::msg("Kích thước ảnh trong dự án không hợp lệ."));
    }

    let class_names: Vec<String> = {
        let mut stmt = conn.prepare("SELECT name FROM classes ORDER BY class_id")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<Result<_, _>>()?
    };
    let class_ids: HashSet<i64> = {
        let mut stmt = conn.prepare("SELECT class_id FROM classes")?;
        stmt.query_map([], |r| r.get(0))?
            .filter_map(Result::ok)
            .collect()
    };

    let existing_rows: HashMap<String, ExistingAnn> = {
        let mut stmt = conn.prepare(
            "SELECT annotation_id, class_id, x_min, y_min, x_max, y_max,
                    confidence, source, review_status, source_model_id, checkpoint_sha256
             FROM annotations WHERE image_path = ?1",
        )?;
        stmt.query_map(params![image_path], |r| {
            Ok((
                r.get::<_, String>(0)?,
                ExistingAnn {
                    class_id: r.get(1)?,
                    x_min: r.get(2)?,
                    y_min: r.get(3)?,
                    x_max: r.get(4)?,
                    y_max: r.get(5)?,
                    confidence: r.get(6)?,
                    source: r.get(7)?,
                    review_status: r.get(8)?,
                    source_model_id: r.get(9)?,
                    checkpoint_sha256: r.get(10)?,
                },
            ))
        })?
        .filter_map(Result::ok)
        .collect()
    };

    let mut cleaned: Vec<Value> = Vec::with_capacity(anns.len());
    let mut seen_ids: HashSet<String> = HashSet::with_capacity(anns.len());

    for ann in anns {
        let Some(aobj) = ann.as_object() else {
            return Err(EngineError::msg("Mỗi nhãn phải là một object hợp lệ."));
        };
        let raw_cid = aobj.get("class_id");
        let Some(class_id) = raw_cid.filter(|v| !v.is_boolean()).and_then(Value::as_i64) else {
            return Err(EngineError::msg(
                "Nhãn tham chiếu class ID không tồn tại trong dự án.",
            ));
        };
        if !class_ids.contains(&class_id) {
            return Err(EngineError::msg(
                "Nhãn tham chiếu class ID không tồn tại trong dự án.",
            ));
        }

        let x_min = aobj
            .get("x_min")
            .and_then(Value::as_f64)
            .ok_or_else(|| EngineError::msg("Tọa độ box không hợp lệ."))?;
        let y_min = aobj
            .get("y_min")
            .and_then(Value::as_f64)
            .ok_or_else(|| EngineError::msg("Tọa độ box không hợp lệ."))?;
        let x_max = aobj
            .get("x_max")
            .and_then(Value::as_f64)
            .ok_or_else(|| EngineError::msg("Tọa độ box không hợp lệ."))?;
        let y_max = aobj
            .get("y_max")
            .and_then(Value::as_f64)
            .ok_or_else(|| EngineError::msg("Tọa độ box không hợp lệ."))?;
        if ![x_min, y_min, x_max, y_max].iter().all(|v| v.is_finite()) {
            return Err(EngineError::msg("Tọa độ box phải là số hữu hạn."));
        }
        if !(0.0 <= x_min
            && x_min < x_max
            && x_max <= width as f64
            && 0.0 <= y_min
            && y_min < y_max
            && y_max <= height as f64)
        {
            return Err(EngineError::msg(
                "Box phải có diện tích dương và nằm trong ảnh.",
            ));
        }

        let ann_id = match aobj.get("id") {
            None | Some(Value::Null) => Uuid::new_v4().to_string(),
            Some(Value::String(s)) if !s.is_empty() && s.len() <= 128 => s.clone(),
            _ => return Err(EngineError::msg("Mã nhãn không hợp lệ.")),
        };
        if !seen_ids.insert(ann_id.clone()) {
            return Err(EngineError::msg("Mã nhãn bị trùng lặp."));
        }

        let source = aobj
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("manual");
        let review_status = aobj
            .get("review_status")
            .and_then(Value::as_str)
            .unwrap_or("unreviewed");
        let confidence = match aobj.get("confidence") {
            None | Some(Value::Null) => None,
            Some(v) if v.is_boolean() => {
                return Err(EngineError::msg(
                    "Confidence phải nằm trong khoảng 0 đến 1.",
                ));
            }
            Some(v) => {
                let c = v
                    .as_f64()
                    .ok_or_else(|| EngineError::msg("Confidence phải nằm trong khoảng 0 đến 1."))?;
                if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                    return Err(EngineError::msg(
                        "Confidence phải nằm trong khoảng 0 đến 1.",
                    ));
                }
                Some(c)
            }
        };
        let source_model_id = aobj
            .get("source_model_id")
            .and_then(Value::as_str)
            .map(String::from);
        let checkpoint_sha256 = aobj
            .get("checkpoint_sha256")
            .and_then(Value::as_str)
            .map(String::from);

        if source == "manual" {
            if !matches!(review_status, "unreviewed" | "reviewed")
                || source_model_id.is_some()
                || checkpoint_sha256.is_some()
            {
                return Err(EngineError::msg(
                    "Nguồn hoặc trạng thái review của nhãn thủ công không hợp lệ.",
                ));
            }
            if let Some(prev) = existing_rows.get(&ann_id) {
                if prev.source == "ai" {
                    return Err(EngineError::msg(
                        "Không thể đổi nguồn của nhãn AI thành nhãn thủ công.",
                    ));
                }
            }
        } else if source == "ai" {
            if !matches!(review_status, "needs_review" | "reviewed" | "rejected") {
                return Err(EngineError::msg(
                    "Trạng thái review của gợi ý AI không hợp lệ.",
                ));
            }
            let Some(prev) = existing_rows.get(&ann_id).filter(|p| p.source == "ai") else {
                return Err(EngineError::msg(
                    "Gợi ý AI mới chỉ được ghi qua luồng lưu inference đã xác minh.",
                ));
            };
            if source_model_id != prev.source_model_id
                || checkpoint_sha256 != prev.checkpoint_sha256
            {
                return Err(EngineError::msg(
                    "Không thể thay đổi provenance của gợi ý AI.",
                ));
            }
            if prev.confidence != confidence {
                return Err(EngineError::msg(
                    "Không thể thay đổi confidence gốc của gợi ý AI.",
                ));
            }
        } else {
            return Err(EngineError::msg(
                "Nguồn hoặc trạng thái review của nhãn không hợp lệ.",
            ));
        }

        cleaned.push(json!({
            "id": ann_id,
            "class_id": class_id,
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "confidence": confidence,
            "source": source,
            "review_status": review_status,
            "source_model_id": source_model_id,
            "checkpoint_sha256": checkpoint_sha256,
        }));
    }

    // Preserve existing AI rows not sent by manual autosave
    for (ann_id, prev) in &existing_rows {
        if prev.source == "ai" && !seen_ids.contains(ann_id) {
            cleaned.push(json!({
                "id": ann_id,
                "class_id": prev.class_id,
                "x_min": prev.x_min,
                "y_min": prev.y_min,
                "x_max": prev.x_max,
                "y_max": prev.y_max,
                "confidence": prev.confidence,
                "source": prev.source,
                "review_status": prev.review_status,
                "source_model_id": prev.source_model_id,
                "checkpoint_sha256": prev.checkpoint_sha256,
            }));
        }
    }

    drop_redundant_annotations(&mut cleaned, &class_names);

    if image_status == "reviewed" {
        let has_pending_ai = cleaned.iter().any(|item| {
            item.get("source").and_then(Value::as_str) == Some("ai")
                && item.get("review_status").and_then(Value::as_str) == Some("needs_review")
        });
        let has_pending_neg = conn
            .prepare("SELECT 1 FROM ai_negative_candidates WHERE image_path = ?1 AND review_status = 'needs_review' LIMIT 1")?
            .exists(params![image_path])?;
        if has_pending_ai || has_pending_neg {
            return Err(EngineError::msg(
                "Hãy duyệt hoặc loại toàn bộ candidate AI trước khi đánh dấu ảnh đã review.",
            ));
        }
    }

    let now = utc_now_iso();
    let tx = conn.transaction()?;
    if sha256_bytes(&fs::read(&image_file)?) != image_fingerprint {
        return Err(EngineError::msg(
            "Ảnh đã thay đổi trên đĩa. Hãy tải lại ảnh trước khi lưu nhãn.",
        ));
    }
    tx.execute(
        "DELETE FROM annotations WHERE image_path = ?1",
        params![image_path],
    )?;
    {
        let mut ins = tx.prepare(
            "INSERT INTO annotations(
                annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                confidence, source, review_status, source_model_id, checkpoint_sha256
            ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )?;
        for a in &cleaned {
            ins.execute(params![
                a["id"].as_str().unwrap(),
                image_path,
                a["class_id"].as_i64().unwrap(),
                a["x_min"].as_f64().unwrap(),
                a["y_min"].as_f64().unwrap(),
                a["x_max"].as_f64().unwrap(),
                a["y_max"].as_f64().unwrap(),
                a["confidence"].as_f64(),
                a["source"].as_str().unwrap(),
                a["review_status"].as_str().unwrap(),
                a["source_model_id"].as_str(),
                a["checkpoint_sha256"].as_str(),
            ])?;
        }
    }
    tx.execute(
        "UPDATE images SET status = ?1 WHERE path = ?2",
        params![image_status, image_path],
    )?;
    tx.execute(
        "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?1)",
        params![now],
    )?;
    tx.commit()?;

    Ok(json!({
        "image_path": image_path,
        "annotation_count": cleaned.len(),
        "status": image_status,
        "annotations": cleaned,
    }))
}

fn extract_registry_names(val: Option<&Value>) -> EngineResult<Vec<String>> {
    match val {
        Some(Value::Object(map)) => {
            let mut ordered: BTreeMap<i64, String> = BTreeMap::new();
            for (k, v) in map {
                let id: i64 = k
                    .parse()
                    .map_err(|_| EngineError::msg("Schema class trong registry không hợp lệ."))?;
                let s = v
                    .as_str()
                    .ok_or_else(|| EngineError::msg("Schema class trong registry không hợp lệ."))?;
                ordered.insert(id, s.to_string());
            }
            let expected: Vec<i64> = (0..ordered.len() as i64).collect();
            let actual: Vec<i64> = ordered.keys().copied().collect();
            if actual != expected || ordered.is_empty() {
                return Err(EngineError::msg(
                    "Schema class trong registry không hợp lệ.",
                ));
            }
            let names: Vec<String> = ordered.into_values().collect();
            if names.iter().any(|s| s.trim().is_empty()) {
                return Err(EngineError::msg(
                    "Schema class trong registry không hợp lệ.",
                ));
            }
            Ok(names)
        }
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                return Err(EngineError::msg(
                    "Schema class trong registry không hợp lệ.",
                ));
            }
            let mut names = Vec::with_capacity(arr.len());
            for v in arr {
                let s = v
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| EngineError::msg("Schema class trong registry không hợp lệ."))?;
                names.push(s.to_string());
            }
            Ok(names)
        }
        _ => Err(EngineError::msg(
            "Checkpoint thiếu schema class hợp lệ trong registry.",
        )),
    }
}

pub fn save_ai_suggestions(
    path_value: &str,
    image_path: &str,
    predictions_val: &Value,
    image_fingerprint: &str,
    checkpoint_value: &str,
    skipped_large_objects_val: Option<&Value>,
    replace: bool,
) -> EngineResult<Value> {
    let Some(preds) = predictions_val.as_array() else {
        return Err(EngineError::msg("Danh sách gợi ý phải có tối đa 300 box."));
    };
    if preds.len() > 300 {
        return Err(EngineError::msg("Danh sách gợi ý phải có tối đa 300 box."));
    }
    let skipped_large_objects = match skipped_large_objects_val {
        None => 0i64,
        Some(v) if v.is_boolean() => {
            return Err(EngineError::msg(
                "Số box bị bỏ qua do chạm biên crop không hợp lệ.",
            ));
        }
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                EngineError::msg("Số box bị bỏ qua do chạm biên crop không hợp lệ.")
            })?;
            if !(0..=300).contains(&n) {
                return Err(EngineError::msg(
                    "Số box bị bỏ qua do chạm biên crop không hợp lệ.",
                ));
            }
            n
        }
    };
    if !is_valid_sha256(image_fingerprint) {
        return Err(EngineError::msg("Fingerprint ảnh không hợp lệ."));
    }
    if checkpoint_value.is_empty() {
        return Err(EngineError::msg(
            "Inference chỉ nhận checkpoint YOLO nội bộ đã xác minh.",
        ));
    }
    let checkpoint = resolve_existing(checkpoint_value).map_err(|_| {
        EngineError::msg("Checkpoint không còn được xác minh hoặc checksum đã thay đổi.")
    })?;
    if !checkpoint.is_file() || !has_ext(&checkpoint, ".onnx") {
        return Err(EngineError::msg(
            "Inference chỉ nhận checkpoint YOLO nội bộ đã xác minh.",
        ));
    }
    let record = verified_checkpoint_record(&checkpoint)?.ok_or_else(|| {
        EngineError::msg("Checkpoint không còn được xác minh hoặc checksum đã thay đổi.")
    })?;
    let source_model_id = record
        .get("run_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| EngineError::msg("Registry checkpoint thiếu provenance cần lưu."))?
        .to_string();
    let checkpoint_sha256 = record
        .get("checkpoint_sha256")
        .and_then(Value::as_str)
        .filter(|s| is_valid_sha256(s))
        .ok_or_else(|| EngineError::msg("Registry checkpoint thiếu provenance cần lưu."))?
        .to_string();
    let class_names = extract_registry_names(record.get("class_names"))?;

    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj.",
        ));
    }
    let image_file = expand_user(image_path);
    if !image_file.is_file() {
        return Err(EngineError::msg("Không tìm thấy ảnh để lưu gợi ý."));
    }
    if sha256_bytes(&fs::read(&image_file)?) != image_fingerprint {
        return Err(EngineError::msg(
            "Ảnh đã thay đổi trên đĩa. Hãy tải lại ảnh trước khi lưu gợi ý.",
        ));
    }
    if !is_frameforge_project(&path).unwrap_or(false) {
        return Err(EngineError::msg(
            "Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.",
        ));
    }

    let mut conn = connect(&path)?;
    migrate(&conn)?;
    let (width, height): (i64, i64) = conn
        .query_row(
            "SELECT width, height FROM images WHERE path = ?1",
            params![image_path],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .map_err(|_| EngineError::msg("Ảnh không thuộc dự án hiện tại."))?;
    let project_classes: Vec<String> = {
        let mut stmt = conn.prepare("SELECT name FROM classes ORDER BY class_id")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    if class_names != project_classes {
        return Err(EngineError::msg(
            "Class schema của checkpoint không khớp với dự án.",
        ));
    }
    if !replace {
        let dup_ann = conn
            .prepare(
                "SELECT 1 FROM annotations WHERE image_path = ?1 AND source = 'ai'
                 AND review_status != 'rejected' AND source_model_id = ?2 AND checkpoint_sha256 = ?3 LIMIT 1",
            )?
            .exists(params![image_path, source_model_id, checkpoint_sha256])?;
        if dup_ann {
            return Err(EngineError::msg(
                "Ảnh này đã có gợi ý chưa bị loại từ checkpoint đang chọn.",
            ));
        }
        let dup_cand = conn
            .prepare(
                "SELECT 1 FROM ai_negative_candidates WHERE image_path = ?1
                 AND review_status != 'rejected' AND source_model_id = ?2 AND checkpoint_sha256 = ?3 LIMIT 1",
            )?
            .exists(params![image_path, source_model_id, checkpoint_sha256])?;
        if dup_cand {
            return Err(EngineError::msg(
                "Ảnh này đã có candidate chưa bị loại từ checkpoint đang chọn.",
            ));
        }
        if inference_attempted(&conn, image_path, &checkpoint_sha256, image_fingerprint)? {
            return Err(EngineError::msg(
                "Checkpoint này đã chạy trên ảnh hiện tại và mọi box đều chạm biên crop; hãy gán nhãn thủ công.",
            ));
        }
    }

    let mut cleaned = Vec::with_capacity(preds.len());
    for pred in preds {
        let Some(pobj) = pred.as_object() else {
            return Err(EngineError::msg("Mỗi gợi ý phải là một object hợp lệ."));
        };
        let Some(class_id) = pobj
            .get("class_id")
            .filter(|v| !v.is_boolean())
            .and_then(Value::as_i64)
            .filter(|&c| c >= 0 && (c as usize) < class_names.len())
        else {
            return Err(EngineError::msg("Gợi ý tham chiếu class ID không hợp lệ."));
        };
        let Some(coords) = pobj
            .get("bbox_xyxy")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 4)
        else {
            return Err(EngineError::msg("Bounding box inference không hợp lệ."));
        };
        let conf_val = pobj.get("confidence");
        let nums: Option<Vec<f64>> = coords
            .iter()
            .chain(std::iter::once(conf_val.unwrap_or(&Value::Null)))
            .map(|v| if v.is_boolean() { None } else { v.as_f64() })
            .collect();
        let Some(nums) = nums else {
            return Err(EngineError::msg("Box và confidence inference phải là số."));
        };
        let (x_min, y_min, x_max, y_max, confidence) =
            (nums[0], nums[1], nums[2], nums[3], nums[4]);
        if !nums.iter().all(|v| v.is_finite()) {
            return Err(EngineError::msg(
                "Box và confidence inference phải là số hữu hạn.",
            ));
        }
        if !(0.0 <= x_min
            && x_min < x_max
            && x_max <= width as f64
            && 0.0 <= y_min
            && y_min < y_max
            && y_max <= height as f64)
        {
            return Err(EngineError::msg(
                "Box inference phải nằm trong pixel bounds của ảnh.",
            ));
        }
        if !(0.0..=1.0).contains(&confidence) {
            return Err(EngineError::msg(
                "Confidence inference phải nằm trong khoảng 0 đến 1.",
            ));
        }
        cleaned.push(json!({
            "id": Uuid::new_v4().to_string(),
            "class_id": class_id,
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "confidence": confidence,
            "source": "ai",
            "review_status": "needs_review",
            "source_model_id": source_model_id,
            "checkpoint_sha256": checkpoint_sha256,
        }));
    }
    drop_redundant_annotations(&mut cleaned, &class_names);
    cleaned.retain(is_active);

    let now = utc_now_iso();
    let mut candidate: Option<Value> = None;
    {
        let tx = conn.transaction()?;
        if sha256_bytes(&fs::read(&image_file)?) != image_fingerprint {
            return Err(EngineError::msg(
                "Ảnh đã thay đổi trên đĩa. Hãy tải lại ảnh trước khi lưu gợi ý.",
            ));
        }
        if replace {
            clear_image_labels(&tx, image_path)?;
        }
        if !cleaned.is_empty() {
            let mut ins = tx.prepare(
                "INSERT INTO annotations(
                    annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                    confidence, source, review_status, source_model_id, checkpoint_sha256
                ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            )?;
            for a in &cleaned {
                ins.execute(params![
                    a["id"].as_str().unwrap(),
                    image_path,
                    a["class_id"].as_i64().unwrap(),
                    a["x_min"].as_f64().unwrap(),
                    a["y_min"].as_f64().unwrap(),
                    a["x_max"].as_f64().unwrap(),
                    a["y_max"].as_f64().unwrap(),
                    a["confidence"].as_f64().unwrap(),
                    "ai",
                    "needs_review",
                    source_model_id,
                    checkpoint_sha256,
                ])?;
            }
        } else if skipped_large_objects > 0 {
            record_inference_attempt(
                &tx,
                image_path,
                &source_model_id,
                &checkpoint_sha256,
                image_fingerprint,
                skipped_large_objects,
                &now,
            )?;
        } else {
            let cid = Uuid::new_v4().to_string();
            tx.execute(
                "INSERT INTO ai_negative_candidates(
                    candidate_id, image_path, source_model_id, checkpoint_sha256,
                    image_fingerprint, review_status, created_at, reviewed_at
                ) VALUES(?1, ?2, ?3, ?4, ?5, 'needs_review', ?6, NULL)",
                params![
                    cid,
                    image_path,
                    source_model_id,
                    checkpoint_sha256,
                    image_fingerprint,
                    now
                ],
            )?;
            let has_ann = tx
                .prepare("SELECT 1 FROM annotations WHERE image_path = ?1 AND review_status != 'rejected' LIMIT 1")?
                .exists(params![image_path])?;
            if !has_ann {
                tx.execute(
                    "UPDATE images SET status = 'ready' WHERE path = ?1",
                    params![image_path],
                )?;
            }
            candidate = Some(json!({
                "id": cid,
                "image_path": image_path,
                "source_model_id": source_model_id,
                "checkpoint_sha256": checkpoint_sha256,
                "image_fingerprint": image_fingerprint,
                "review_status": "needs_review",
                "created_at": now,
                "reviewed_at": Value::Null,
            }));
        }
        tx.execute(
            "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?1)",
            params![now],
        )?;
        tx.commit()?;
    }

    let current_status: String = conn.query_row(
        "SELECT status FROM images WHERE path = ?1",
        params![image_path],
        |r| r.get(0),
    )?;
    Ok(json!({
        "image_path": image_path,
        "annotation_count": cleaned.len(),
        "annotations": cleaned,
        "negative_candidate": candidate,
        "status": if candidate.is_some() || replace { json!(current_status) } else { Value::Null },
        "replaced": replace,
        "source_model_id": source_model_id,
        "checkpoint_sha256": checkpoint_sha256,
    }))
}

pub struct BatchItem {
    pub image_path: String,
    pub image_fingerprint: String,
    pub predictions: Vec<Value>,
    pub skipped_large_objects: i64,
}

pub struct BatchSaveResult {
    pub processed_images: usize,
    pub images_with_detections: usize,
    pub candidate_negative_count: usize,
    pub annotation_count: usize,
    pub skipped_large_objects: i64,
    pub skipped_changed: usize,
    pub skipped_duplicate: usize,
}

pub fn save_ai_suggestions_batch(
    path_value: &str,
    items: &[BatchItem],
    source_model_id: &str,
    checkpoint_sha256: &str,
    class_names: &[String],
    replace: bool,
) -> EngineResult<BatchSaveResult> {
    if items.is_empty() || items.len() > 128 {
        return Err(EngineError::msg(
            "Một lô inference phải có từ 1 đến 128 ảnh.",
        ));
    }
    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() || !is_frameforge_project(&path)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj hợp lệ.",
        ));
    }
    let mut conn = connect(&path)?;
    migrate(&conn)?;
    let project_classes: Vec<String> = {
        let mut stmt = conn.prepare("SELECT name FROM classes ORDER BY class_id")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?
    };
    if class_names != project_classes.as_slice() {
        return Err(EngineError::msg(
            "Class schema của checkpoint không khớp với dự án.",
        ));
    }

    struct Prepared {
        image_path: String,
        image_file: std::path::PathBuf,
        fingerprint: String,
        annotations: Vec<(String, i64, f64, f64, f64, f64, f64)>,
        skipped_large_objects: i64,
    }

    let mut prepared = Vec::new();
    let mut seen = HashSet::new();
    let mut skipped_changed = 0usize;
    let mut skipped_duplicate = 0usize;

    for item in items {
        let Ok(image_file) = resolve_existing(&item.image_path) else {
            skipped_changed += 1;
            continue;
        };
        let img_path = image_file.to_string_lossy().into_owned();
        if !seen.insert(img_path.clone()) {
            return Err(EngineError::msg(
                "Một lô inference không được chứa đường dẫn ảnh trùng.",
            ));
        }
        let (width, height): (i64, i64) = conn
            .query_row(
                "SELECT width, height FROM images WHERE path = ?1",
                params![img_path],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .map_err(|_| EngineError::msg(format!("Ảnh không thuộc dự án hiện tại: {img_path}")))?;
        let Ok(bytes) = fs::read(&image_file) else {
            skipped_changed += 1;
            continue;
        };
        if !image_file.is_file() || sha256_bytes(&bytes) != item.image_fingerprint {
            skipped_changed += 1;
            continue;
        }
        if !replace {
            let dup = conn
                .prepare(
                    "SELECT 1 FROM annotations WHERE image_path = ?1 AND source = 'ai'
                     AND review_status != 'rejected' AND source_model_id = ?2 AND checkpoint_sha256 = ?3 LIMIT 1",
                )?
                .exists(params![img_path, source_model_id, checkpoint_sha256])?
                || conn
                    .prepare(
                        "SELECT 1 FROM ai_negative_candidates WHERE image_path = ?1
                         AND review_status != 'rejected' AND source_model_id = ?2 AND checkpoint_sha256 = ?3 LIMIT 1",
                    )?
                    .exists(params![img_path, source_model_id, checkpoint_sha256])?
                || inference_attempted(&conn, &img_path, checkpoint_sha256, &item.image_fingerprint)?;
            if dup {
                skipped_duplicate += 1;
                continue;
            }
        }

        let mut anns = Vec::with_capacity(item.predictions.len());
        for pred in &item.predictions {
            let cid = pred["class_id"].as_i64().unwrap_or(-1);
            if cid < 0 || (cid as usize) >= class_names.len() {
                return Err(EngineError::msg("Gợi ý tham chiếu class ID không hợp lệ."));
            }
            let coords = pred["bbox_xyxy"]
                .as_array()
                .ok_or_else(|| EngineError::msg("Bounding box inference không hợp lệ."))?;
            let x1 = coords[0].as_f64().unwrap_or(f64::NAN);
            let y1 = coords[1].as_f64().unwrap_or(f64::NAN);
            let x2 = coords[2].as_f64().unwrap_or(f64::NAN);
            let y2 = coords[3].as_f64().unwrap_or(f64::NAN);
            let conf = pred["confidence"].as_f64().unwrap_or(f64::NAN);
            if ![x1, y1, x2, y2, conf].iter().all(|v| v.is_finite()) {
                return Err(EngineError::msg(
                    "Box và confidence inference phải là số hữu hạn.",
                ));
            }
            if !(0.0 <= x1
                && x1 < x2
                && x2 <= width as f64
                && 0.0 <= y1
                && y1 < y2
                && y2 <= height as f64)
            {
                return Err(EngineError::msg(
                    "Box inference phải nằm trong pixel bounds của ảnh.",
                ));
            }
            anns.push((Uuid::new_v4().to_string(), cid, x1, y1, x2, y2, conf));
        }
        let boxes: Vec<ObjectBox> = anns
            .iter()
            .map(|&(_, class_id, x1, y1, x2, y2, conf)| ObjectBox {
                class_id,
                bbox: [x1, y1, x2, y2],
                confidence: Some(conf),
            })
            .collect();
        let mut redundant = redundant_boxes(&boxes, class_names).into_iter();
        anns.retain(|_| !redundant.next().unwrap_or(false));

        prepared.push(Prepared {
            image_path: img_path,
            image_file,
            fingerprint: item.image_fingerprint.clone(),
            annotations: anns,
            skipped_large_objects: item.skipped_large_objects,
        });
    }

    let now = utc_now_iso();
    let tx = conn.transaction()?;
    let mut committed = Vec::new();
    for item in prepared {
        let matches = fs::read(&item.image_file)
            .map(|b| sha256_bytes(&b) == item.fingerprint)
            .unwrap_or(false);
        if !matches {
            skipped_changed += 1;
        } else {
            committed.push(item);
        }
    }

    for item in &committed {
        if replace {
            clear_image_labels(&tx, &item.image_path)?;
        }
        if !item.annotations.is_empty() {
            let mut ins = tx.prepare(
                "INSERT INTO annotations(
                    annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                    confidence, source, review_status, source_model_id, checkpoint_sha256
                ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'ai', 'needs_review', ?9, ?10)",
            )?;
            for (id, cid, x1, y1, x2, y2, conf) in &item.annotations {
                ins.execute(params![
                    id,
                    item.image_path,
                    cid,
                    x1,
                    y1,
                    x2,
                    y2,
                    conf,
                    source_model_id,
                    checkpoint_sha256
                ])?;
            }
        } else if item.skipped_large_objects == 0 {
            tx.execute(
                "INSERT INTO ai_negative_candidates(
                    candidate_id, image_path, source_model_id, checkpoint_sha256,
                    image_fingerprint, review_status, created_at, reviewed_at
                ) VALUES(?1, ?2, ?3, ?4, ?5, 'needs_review', ?6, NULL)",
                params![
                    Uuid::new_v4().to_string(),
                    item.image_path,
                    source_model_id,
                    checkpoint_sha256,
                    item.fingerprint,
                    now
                ],
            )?;
            let has_ann = tx
                .prepare("SELECT 1 FROM annotations WHERE image_path = ?1 AND review_status != 'rejected' LIMIT 1")?
                .exists(params![item.image_path])?;
            if !has_ann {
                tx.execute(
                    "UPDATE images SET status = 'ready' WHERE path = ?1",
                    params![item.image_path],
                )?;
            }
        } else {
            record_inference_attempt(
                &tx,
                &item.image_path,
                source_model_id,
                checkpoint_sha256,
                &item.fingerprint,
                item.skipped_large_objects,
                &now,
            )?;
        }
    }
    if !committed.is_empty() {
        tx.execute(
            "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?1)",
            params![now],
        )?;
    }
    tx.commit()?;

    let images_with_detections = committed
        .iter()
        .filter(|i| !i.annotations.is_empty())
        .count();
    let candidate_negative_count = committed
        .iter()
        .filter(|i| i.annotations.is_empty() && i.skipped_large_objects == 0)
        .count();
    let annotation_count: usize = committed.iter().map(|i| i.annotations.len()).sum();
    let skipped_large_objects: i64 = committed.iter().map(|i| i.skipped_large_objects).sum();

    Ok(BatchSaveResult {
        processed_images: committed.len(),
        images_with_detections,
        candidate_negative_count,
        annotation_count,
        skipped_large_objects,
        skipped_changed,
        skipped_duplicate,
    })
}

pub fn review_ai_negative_candidate(
    path_value: &str,
    candidate_id: &str,
    action: &str,
    image_fingerprint: Option<&str>,
) -> EngineResult<Value> {
    if action != "confirmed_negative" && action != "rejected" {
        return Err(EngineError::msg("Thao tác review candidate không hợp lệ."));
    }
    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() || !is_frameforge_project(&path)? {
        return Err(EngineError::msg(
            "Hãy chọn một tệp dự án FrameForge .ffproj hợp lệ.",
        ));
    }
    let mut conn = connect(&path)?;
    migrate(&conn)?;

    let (img_path_str, source_model_id, checkpoint_sha256, cand_fp, cur_status, created_at): (
        String,
        String,
        String,
        String,
        String,
        String,
    ) = conn
        .query_row(
            "SELECT image_path, source_model_id, checkpoint_sha256, image_fingerprint, review_status, created_at
             FROM ai_negative_candidates WHERE candidate_id = ?1",
            params![candidate_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
        )
        .map_err(|_| EngineError::msg("Candidate không còn trong dự án."))?;

    if cur_status != "needs_review" {
        return Err(EngineError::msg("Candidate này đã được review."));
    }
    let image_path = resolve_existing(&img_path_str)?;
    let img_str = image_path.to_string_lossy().into_owned();

    if action == "confirmed_negative" {
        if image_fingerprint != Some(cand_fp.as_str()) {
            return Err(EngineError::msg(
                "Ảnh preview không khớp với candidate; không thể xác nhận ảnh âm tính.",
            ));
        }
        if sha256_bytes(&fs::read(&image_path)?) != cand_fp {
            return Err(EngineError::msg(
                "Ảnh đã thay đổi kể từ inference. Hãy chạy lại inference trên ảnh mới.",
            ));
        }
        let has_ann = conn
            .prepare("SELECT 1 FROM annotations WHERE image_path = ?1 AND review_status != 'rejected' LIMIT 1")?
            .exists(params![img_str])?;
        if has_ann {
            return Err(EngineError::msg(
                "Ảnh đang có box. Không thể xác nhận ảnh này là âm tính.",
            ));
        }
        let has_other = conn
            .prepare("SELECT 1 FROM ai_negative_candidates WHERE image_path = ?1 AND review_status = 'needs_review' AND candidate_id != ?2 LIMIT 1")?
            .exists(params![img_str, candidate_id])?;
        if has_other {
            return Err(EngineError::msg(
                "Hãy review các candidate khác của ảnh trước.",
            ));
        }
    }

    let now = utc_now_iso();
    let tx = conn.transaction()?;
    tx.execute(
        "UPDATE ai_negative_candidates SET review_status = ?1, reviewed_at = ?2 WHERE candidate_id = ?3",
        params![action, now, candidate_id],
    )?;
    if action == "confirmed_negative" {
        tx.execute(
            "UPDATE images SET status = 'reviewed' WHERE path = ?1",
            params![img_str],
        )?;
    } else {
        let has_ann = tx
            .prepare("SELECT 1 FROM annotations WHERE image_path = ?1 AND review_status != 'rejected' LIMIT 1")?
            .exists(params![img_str])?;
        if !has_ann {
            tx.execute(
                "UPDATE images SET status = 'ready' WHERE path = ?1",
                params![img_str],
            )?;
        }
    }
    tx.execute(
        "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?1)",
        params![now],
    )?;
    tx.commit()?;

    Ok(json!({
        "image_path": img_str,
        "status": if action == "confirmed_negative" { "reviewed" } else { "ready" },
        "negative_candidate": {
            "id": candidate_id,
            "source_model_id": source_model_id,
            "checkpoint_sha256": checkpoint_sha256,
            "image_fingerprint": cand_fp,
            "review_status": action,
            "created_at": created_at,
            "reviewed_at": now,
        },
    }))
}
