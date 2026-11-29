"""SQLite schema, connection helpers, migrations, and class validation for FrameForge projects."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 4
SETTINGS_VERSION = 1


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _ensure_indexes(connection: sqlite3.Connection) -> None:
    # Per-image lookups (label saves, JSON sync) must not scan every box of a 100 000-image project.
    connection.execute("CREATE INDEX IF NOT EXISTS annotations_by_image ON annotations(image_path)")
    connection.execute("CREATE INDEX IF NOT EXISTS negative_candidates_by_image ON ai_negative_candidates(image_path)")


def _ensure_inference_attempts(connection: sqlite3.Connection) -> None:
    # Records inference runs that produced no saved suggestion because every box touched the crop edge,
    # so batch inference does not re-run the same checkpoint on unchanged bytes.
    connection.execute(
        """CREATE TABLE IF NOT EXISTS ai_inference_attempts (
            image_path TEXT NOT NULL,
            source_model_id TEXT NOT NULL,
            checkpoint_sha256 TEXT NOT NULL,
            image_fingerprint TEXT NOT NULL,
            skipped_large_objects INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (image_path, checkpoint_sha256)
        )"""
    )


def _record_inference_attempt(
    connection: sqlite3.Connection,
    image_path: str,
    source_model_id: str,
    checkpoint_sha256: str,
    image_fingerprint: str,
    skipped_large_objects: int,
    now: str,
) -> None:
    connection.execute(
        """INSERT OR REPLACE INTO ai_inference_attempts(
            image_path, source_model_id, checkpoint_sha256, image_fingerprint, skipped_large_objects, created_at
        ) VALUES(?, ?, ?, ?, ?, ?)""",
        (image_path, source_model_id, checkpoint_sha256, image_fingerprint, skipped_large_objects, now),
    )


def _inference_attempted(
    connection: sqlite3.Connection, image_path: str, checkpoint_sha256: str, image_fingerprint: str
) -> bool:
    return connection.execute(
        """SELECT 1 FROM ai_inference_attempts
           WHERE image_path = ? AND checkpoint_sha256 = ? AND image_fingerprint = ? LIMIT 1""",
        (image_path, checkpoint_sha256, image_fingerprint),
    ).fetchone() is not None


def _validate_class_names(class_names: Any) -> list:
    if not isinstance(class_names, list) or not 1 <= len(class_names) <= 1000:
        raise ValueError("Danh sách class phải có từ 1 đến 1000 tên.")
    if any(not isinstance(name, str) or not name.strip() or len(name.strip()) > 200 for name in class_names):
        raise ValueError("Tên class phải là chuỗi không rỗng, tối đa 200 ký tự.")
    normalized = [name.strip() for name in class_names]
    if len({name.casefold() for name in normalized}) != len(normalized):
        raise ValueError("Tên class bị trùng nhau.")
    return normalized


def _initialize(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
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
        """
    )
    _ensure_inference_attempts(connection)
    _ensure_indexes(connection)
    connection.execute(
        "INSERT OR REPLACE INTO project_meta(key, value) VALUES('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )


def _migrate(connection: sqlite3.Connection) -> None:
    row = connection.execute("SELECT value FROM project_meta WHERE key = 'schema_version'").fetchone()
    version = int(row[0]) if row else 0
    if version == SCHEMA_VERSION:
        _ensure_inference_attempts(connection)
        _ensure_indexes(connection)
        return
    if version not in {1, 2, 3}:
        raise ValueError("Phiên bản cấu trúc dự án không được hỗ trợ.")
    if version == 1:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(images)")}
        for name, definition in (
            ("source_id", "TEXT"),
            ("timestamp_seconds", "REAL"),
            ("crop_rect_json", "TEXT"),
            ("sharpness_score", "REAL"),
            ("extraction_settings_json", "TEXT"),
        ):
            if name not in columns:
                connection.execute("ALTER TABLE images ADD COLUMN {0} {1}".format(name, definition))
        connection.execute("UPDATE project_meta SET value = '2' WHERE key = 'schema_version'")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(annotations)")}
    for name in ("source_model_id", "checkpoint_sha256"):
        if name not in columns:
            connection.execute("ALTER TABLE annotations ADD COLUMN {0} TEXT".format(name))
    connection.execute(
        """CREATE TABLE IF NOT EXISTS ai_negative_candidates (
            candidate_id TEXT PRIMARY KEY,
            image_path TEXT NOT NULL REFERENCES images(path) ON DELETE CASCADE,
            source_model_id TEXT NOT NULL,
            checkpoint_sha256 TEXT NOT NULL,
            image_fingerprint TEXT NOT NULL,
            review_status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            reviewed_at TEXT
        )"""
    )
    _ensure_inference_attempts(connection)
    _ensure_indexes(connection)
    connection.execute(
        "INSERT OR REPLACE INTO project_meta(key, value) VALUES('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )


def _is_frameforge_project(path: Path) -> bool:
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        if not {"project_meta", "sources", "project_settings", "images", "classes", "annotations"}.issubset(tables):
            return False
        meta = {row[0]: row[1] for row in connection.execute("SELECT key, value FROM project_meta")}
        return (
            meta.get("schema_version") in {"1", "2", "3", str(SCHEMA_VERSION)}
            and bool(meta.get("project_id"))
            and bool(meta.get("name"))
            and meta.get("application") == "FrameForge"
        )
    finally:
        connection.close()


def _clear_image_labels(connection: sqlite3.Connection, image_path: str) -> None:
    """Delete every box, negative candidate and inference attempt of one image (before suggesting again)."""
    for table in ("annotations", "ai_negative_candidates", "ai_inference_attempts"):
        connection.execute("DELETE FROM {0} WHERE image_path = ?".format(table), (image_path,))
    connection.execute("UPDATE images SET status = 'ready' WHERE path = ?", (image_path,))
