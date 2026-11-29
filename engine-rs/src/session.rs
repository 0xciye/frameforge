use std::fs;
use std::path::PathBuf;

use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::error::{EngineError, EngineResult};
use crate::project_schema::is_frameforge_project;
use crate::project_store::{load_project, save_project};
use crate::util::{app_data_dir, resolve_existing, sha256_file};

fn session_paths() -> EngineResult<(PathBuf, PathBuf)> {
    let dir = app_data_dir().join("session");
    fs::create_dir_all(&dir)?;
    Ok((
        dir.join("last-session.ffproj"),
        dir.join("last-session.json"),
    ))
}

// Windows-1252 single-byte encoding table for 0x80..=0x9F (standard CP1252).
fn char_to_cp1252(c: char) -> Option<u8> {
    let cp = c as u32;
    if cp <= 0x7F || (0xA0..=0xFF).contains(&cp) {
        return Some(cp as u8);
    }
    match c {
        '\u{20AC}' => Some(0x80),
        '\u{201A}' => Some(0x82),
        '\u{0192}' => Some(0x83),
        '\u{201E}' => Some(0x84),
        '\u{2026}' => Some(0x85),
        '\u{2020}' => Some(0x86),
        '\u{2021}' => Some(0x87),
        '\u{02C6}' => Some(0x88),
        '\u{2030}' => Some(0x89),
        '\u{0160}' => Some(0x8A),
        '\u{2039}' => Some(0x8B),
        '\u{0152}' => Some(0x8C),
        '\u{017D}' => Some(0x8E),
        '\u{2018}' => Some(0x91),
        '\u{2019}' => Some(0x92),
        '\u{201C}' => Some(0x93),
        '\u{201D}' => Some(0x94),
        '\u{2022}' => Some(0x95),
        '\u{2013}' => Some(0x96),
        '\u{2014}' => Some(0x97),
        '\u{02DC}' => Some(0x98),
        '\u{2122}' => Some(0x99),
        '\u{0161}' => Some(0x9A),
        '\u{203A}' => Some(0x9B),
        '\u{0153}' => Some(0x9C),
        '\u{017E}' => Some(0x9E),
        '\u{0178}' => Some(0x9F),
        _ => None,
    }
}

pub fn repair_mojibake(value: &str) -> String {
    let markers = ["Ã", "Â", "Æ", "Å", "â€"];
    if !markers.iter().any(|m| value.contains(m)) {
        return value.to_string();
    }
    let mut cur = value.to_string();
    for _ in 0..3 {
        let bytes: Option<Vec<u8>> = cur.chars().map(char_to_cp1252).collect();
        let Some(bytes) = bytes else { break };
        match String::from_utf8(bytes) {
            Ok(decoded) => cur = decoded,
            Err(_) => break,
        }
    }
    cur
}

pub fn save_session(project: &Value, session: &Value) -> EngineResult<Value> {
    let Some(project_obj) = project.as_object() else {
        return Err(EngineError::msg("Dữ liệu phiên làm việc không hợp lệ."));
    };
    let Some(session_obj) = session.as_object() else {
        return Err(EngineError::msg("Dữ liệu phiên làm việc không hợp lệ."));
    };

    let mut metadata: Map<String, Value> = session_obj.clone();
    metadata.insert("source_project_sha256".into(), Value::Null);
    let project_path_val = session_obj
        .get("project_path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());

    let light = session_obj.get("light").and_then(Value::as_bool) == Some(true)
        && project_path_val.is_some();
    metadata.insert("light".into(), json!(light));

    let project_to_save = if light {
        let mut p = project_obj.clone();
        p.insert("images".into(), json!([]));
        p.insert("sources".into(), json!([]));
        Value::Object(p)
    } else {
        if let Some(pp) = project_path_val {
            if let Ok(src) = resolve_existing(pp) {
                if src.is_file() {
                    if let Ok(sha) = sha256_file(&src) {
                        metadata.insert("source_project_sha256".into(), json!(sha));
                    }
                }
            }
        }
        Value::Object(project_obj.clone())
    };

    let session_json = serde_json::to_string(&Value::Object(metadata))
        .map_err(|_| EngineError::msg("Cài đặt phiên làm việc không phải JSON an toàn."))?;

    let (project_path, metadata_path) = session_paths()?;
    let tmp_proj =
        project_path.with_file_name(format!(".session-{}.ffproj", Uuid::new_v4().simple()));
    let tmp_meta =
        metadata_path.with_file_name(format!(".session-{}.json", Uuid::new_v4().simple()));

    let res = (|| -> EngineResult<()> {
        save_project(&tmp_proj.to_string_lossy(), &project_to_save)?;
        fs::write(&tmp_meta, session_json.as_bytes())?;
        fs::rename(&tmp_proj, &project_path)?;
        fs::rename(&tmp_meta, &metadata_path)?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&tmp_proj);
        let _ = fs::remove_file(&tmp_meta);
        res?;
    }

    Ok(json!({
        "saved": true,
        "project_path": project_path.to_string_lossy(),
    }))
}

pub fn load_session() -> EngineResult<Value> {
    let (project_path, metadata_path) = session_paths()?;
    if !project_path.is_file() || !metadata_path.is_file() {
        return Ok(json!({ "available": false }));
    }

    let meta_text = fs::read_to_string(&metadata_path)
        .map_err(|e| EngineError::msg(format!("Không khôi phục được phiên làm việc: {e}")))?;
    let session: Value = serde_json::from_str(&meta_text)
        .map_err(|e| EngineError::msg(format!("Không khôi phục được phiên làm việc: {e}")))?;
    let Some(session_obj) = session.as_object() else {
        return Err(EngineError::msg("Metadata phiên làm việc bị hỏng."));
    };

    let mut project = load_project(&project_path.to_string_lossy())
        .map_err(|e| EngineError::msg(format!("Không khôi phục được phiên làm việc: {e}")))?;
    if let Some(pobj) = project.as_object_mut() {
        if let Some(name) = pobj.get("name").and_then(Value::as_str) {
            let fixed = repair_mojibake(name);
            pobj.insert("name".into(), json!(fixed));
        }
    }

    let mut original_exists = false;
    let mut original_unchanged = false;
    if let Some(orig) = session_obj
        .get("project_path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if let Ok(candidate) = resolve_existing(orig) {
            if candidate.is_file() && is_frameforge_project(&candidate).unwrap_or(false) {
                original_exists = true;
                if session_obj.get("light").and_then(Value::as_bool) == Some(true) {
                    original_unchanged = true;
                } else if let Some(expected) = session_obj
                    .get("source_project_sha256")
                    .and_then(Value::as_str)
                {
                    if let Ok(actual) = sha256_file(&candidate) {
                        original_unchanged = actual == expected;
                    }
                }
            }
        }
    }

    Ok(json!({
        "available": true,
        "project": project,
        "session": session,
        "original_project_exists": original_exists,
        "original_project_unchanged": original_unchanged,
    }))
}
