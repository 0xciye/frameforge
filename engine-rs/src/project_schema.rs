use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OpenFlags, params};
use serde_json::Value;

use crate::error::{EngineError, EngineResult};
use crate::util::{has_ext, resolve_existing};

pub const SCHEMA_VERSION: i64 = 4;
pub const SETTINGS_VERSION: i64 = 1;

pub fn connect(path: &Path) -> EngineResult<Connection> {
    let conn = Connection::open(path)?;
    conn.execute_batch("PRAGMA foreign_keys = ON;")?;
    Ok(conn)
}

pub fn connect_readonly(path: &Path) -> EngineResult<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.execute_batch("PRAGMA query_only = ON;")?;
    Ok(conn)
}

pub fn ensure_indexes(conn: &Connection) -> EngineResult<()> {
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS annotations_by_image ON annotations(image_path);
         CREATE INDEX IF NOT EXISTS negative_candidates_by_image ON ai_negative_candidates(image_path);",
    )?;
    Ok(())
}

pub fn ensure_inference_attempts(conn: &Connection) -> EngineResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS ai_inference_attempts (
            image_path TEXT NOT NULL,
            source_model_id TEXT NOT NULL,
            checkpoint_sha256 TEXT NOT NULL,
            image_fingerprint TEXT NOT NULL,
            skipped_large_objects INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (image_path, checkpoint_sha256)
        );",
    )?;
    Ok(())
}

pub fn ensure_image_digest_cache(conn: &Connection) -> EngineResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS image_digest_cache (
            path TEXT PRIMARY KEY,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            dhash INTEGER
        );",
    )?;
    Ok(())
}

/// Which split each exported image went to, so that later exports leave it there.
pub fn ensure_export_splits(conn: &Connection) -> EngineResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS export_splits (
            path TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            split TEXT NOT NULL
        );",
    )?;
    Ok(())
}

pub fn record_inference_attempt(
    conn: &Connection,
    image_path: &str,
    source_model_id: &str,
    checkpoint_sha256: &str,
    image_fingerprint: &str,
    skipped_large_objects: i64,
    now: &str,
) -> EngineResult<()> {
    conn.execute(
        "INSERT OR REPLACE INTO ai_inference_attempts(
            image_path, source_model_id, checkpoint_sha256, image_fingerprint, skipped_large_objects, created_at
        ) VALUES(?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            image_path,
            source_model_id,
            checkpoint_sha256,
            image_fingerprint,
            skipped_large_objects,
            now
        ],
    )?;
    Ok(())
}

pub fn inference_attempted(
    conn: &Connection,
    image_path: &str,
    checkpoint_sha256: &str,
    image_fingerprint: &str,
) -> EngineResult<bool> {
    let mut stmt = conn.prepare(
        "SELECT 1 FROM ai_inference_attempts
         WHERE image_path = ?1 AND checkpoint_sha256 = ?2 AND image_fingerprint = ?3 LIMIT 1",
    )?;
    let exists = stmt.exists(params![image_path, checkpoint_sha256, image_fingerprint])?;
    Ok(exists)
}

pub fn validate_class_names(value: &Value) -> EngineResult<Vec<String>> {
    let Some(arr) = value.as_array() else {
        return Err(EngineError::msg("Cần từ 1 đến 1000 lớp."));
    };
    if arr.is_empty() || arr.len() > 1000 {
        return Err(EngineError::msg("Cần từ 1 đến 1000 lớp."));
    }
    let mut normalized = Vec::with_capacity(arr.len());
    let mut seen = HashSet::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(EngineError::msg(
                "Tên lớp không được trống và không quá 200 ký tự.",
            ));
        };
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.chars().count() > 200 {
            return Err(EngineError::msg(
                "Tên lớp không được trống và không quá 200 ký tự.",
            ));
        }
        let lower = trimmed.to_lowercase();
        if !seen.insert(lower) {
            return Err(EngineError::msg("Có hai lớp trùng tên."));
        }
        normalized.push(trimmed.to_string());
    }
    Ok(normalized)
}

pub fn initialize(conn: &Connection) -> EngineResult<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS project_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sources (
            path TEXT PRIMARY KEY,
            position INTEGER NOT NULL,
            kind TEXT NOT NULL,
            metadata_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS project_settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS images (
            path TEXT PRIMARY KEY,
            source_path TEXT,
            source_id TEXT,
            frame_index INTEGER,
            timestamp_seconds REAL,
            crop_rect_json TEXT,
            sharpness_score REAL,
            extraction_settings_json TEXT,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS classes (
            class_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS annotations (
            annotation_id TEXT PRIMARY KEY,
            image_path TEXT NOT NULL REFERENCES images(path) ON DELETE CASCADE,
            class_id INTEGER NOT NULL,
            x_min REAL NOT NULL,
            y_min REAL NOT NULL,
            x_max REAL NOT NULL,
            y_max REAL NOT NULL,
            confidence REAL,
            source TEXT NOT NULL,
            review_status TEXT NOT NULL,
            source_model_id TEXT,
            checkpoint_sha256 TEXT
        );
        CREATE TABLE IF NOT EXISTS ai_negative_candidates (
            candidate_id TEXT PRIMARY KEY,
            image_path TEXT NOT NULL REFERENCES images(path) ON DELETE CASCADE,
            source_model_id TEXT NOT NULL,
            checkpoint_sha256 TEXT NOT NULL,
            image_fingerprint TEXT NOT NULL,
            review_status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            reviewed_at TEXT
        );
        ",
    )?;
    ensure_inference_attempts(conn)?;
    ensure_image_digest_cache(conn)?;
    ensure_indexes(conn)?;
    conn.execute(
        "INSERT OR REPLACE INTO project_meta(key, value) VALUES('schema_version', ?1)",
        params![SCHEMA_VERSION.to_string()],
    )?;
    Ok(())
}

fn table_columns(conn: &Connection, table: &str) -> EngineResult<HashSet<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    let mut set = HashSet::new();
    for col in rows {
        set.insert(col?);
    }
    Ok(set)
}

pub fn migrate(conn: &Connection) -> EngineResult<()> {
    let version_str: Option<String> = conn
        .query_row(
            "SELECT value FROM project_meta WHERE key = 'schema_version'",
            [],
            |row| row.get(0),
        )
        .ok();
    let version: i64 = version_str.and_then(|s| s.parse().ok()).unwrap_or(0);
    if version == SCHEMA_VERSION {
        ensure_inference_attempts(conn)?;
        ensure_indexes(conn)?;
        return Ok(());
    }
    if !(1..=3).contains(&version) {
        return Err(EngineError::msg(
            "Thư mục này được tạo bằng bản FrameForge mới hơn.",
        ));
    }
    if version == 1 {
        let cols = table_columns(conn, "images")?;
        for (name, def) in [
            ("source_id", "TEXT"),
            ("timestamp_seconds", "REAL"),
            ("crop_rect_json", "TEXT"),
            ("sharpness_score", "REAL"),
            ("extraction_settings_json", "TEXT"),
        ] {
            if !cols.contains(name) {
                conn.execute(&format!("ALTER TABLE images ADD COLUMN {name} {def}"), [])?;
            }
        }
        conn.execute(
            "UPDATE project_meta SET value = '2' WHERE key = 'schema_version'",
            [],
        )?;
    }
    let ann_cols = table_columns(conn, "annotations")?;
    for name in ["source_model_id", "checkpoint_sha256"] {
        if !ann_cols.contains(name) {
            conn.execute(
                &format!("ALTER TABLE annotations ADD COLUMN {name} TEXT"),
                [],
            )?;
        }
    }
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS ai_negative_candidates (
            candidate_id TEXT PRIMARY KEY,
            image_path TEXT NOT NULL REFERENCES images(path) ON DELETE CASCADE,
            source_model_id TEXT NOT NULL,
            checkpoint_sha256 TEXT NOT NULL,
            image_fingerprint TEXT NOT NULL,
            review_status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            reviewed_at TEXT
        );",
    )?;
    ensure_inference_attempts(conn)?;
    ensure_image_digest_cache(conn)?;
    ensure_indexes(conn)?;
    conn.execute(
        "INSERT OR REPLACE INTO project_meta(key, value) VALUES('schema_version', ?1)",
        params![SCHEMA_VERSION.to_string()],
    )?;
    Ok(())
}

/// Adds one box; the values follow the column order.
pub const INSERT_ANNOTATION: &str = "INSERT INTO annotations(
        annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
        confidence, source, review_status, source_model_id, checkpoint_sha256
    ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)";

pub fn unreadable_project() -> EngineError {
    EngineError::msg("Dữ liệu FrameForge của thư mục không đọc được. Hãy mở lại thư mục.")
}

/// The full path of an existing FrameForge database.
pub fn resolve_project(path_value: &str) -> EngineResult<PathBuf> {
    let path = resolve_existing(path_value)?;
    if !has_ext(&path, ".ffproj") || !path.is_file() || !is_frameforge_project(&path)? {
        return Err(unreadable_project());
    }
    Ok(path)
}

pub fn is_frameforge_project(path: &Path) -> EngineResult<bool> {
    let conn = connect_readonly(path)?;
    let mut stmt = conn.prepare("SELECT name FROM sqlite_master WHERE type = 'table'")?;
    let tables: HashSet<String> = stmt
        .query_map([], |row| row.get(0))?
        .filter_map(Result::ok)
        .collect();
    for required in [
        "project_meta",
        "sources",
        "project_settings",
        "images",
        "classes",
        "annotations",
    ] {
        if !tables.contains(required) {
            return Ok(false);
        }
    }
    let mut meta_stmt = conn.prepare("SELECT key, value FROM project_meta")?;
    let meta: HashMap<String, String> = meta_stmt
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .filter_map(Result::ok)
        .collect();
    let valid_version = matches!(
        meta.get("schema_version").map(String::as_str),
        Some("1" | "2" | "3" | "4")
    );
    let has_id = meta
        .get("project_id")
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    let has_name = meta.get("name").map(|s| !s.is_empty()).unwrap_or(false);
    let is_ff = meta.get("application").map(String::as_str) == Some("FrameForge");
    Ok(valid_version && has_id && has_name && is_ff)
}

pub fn clear_image_labels(conn: &Connection, image_path: &str) -> EngineResult<()> {
    for table in [
        "annotations",
        "ai_negative_candidates",
        "ai_inference_attempts",
    ] {
        conn.execute(
            &format!("DELETE FROM {table} WHERE image_path = ?1"),
            params![image_path],
        )?;
    }
    conn.execute(
        "UPDATE images SET status = 'ready' WHERE path = ?1",
        params![image_path],
    )?;
    Ok(())
}
