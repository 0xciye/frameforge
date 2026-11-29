"""Project CRUD, class schema updates, and inference image listing."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from frameforge.project_schema import (
    SCHEMA_VERSION,
    SETTINGS_VERSION,
    _connect,
    _initialize,
    _is_frameforge_project,
    _migrate,
    _validate_class_names,
)


def _save(connection: sqlite3.Connection, project: Dict[str, Any]) -> Dict[str, Any]:
    project_id = str(project.get("id") or uuid.uuid4())
    name = str(project.get("name") or "Dự án mới").strip()[:200]
    now = datetime.now(timezone.utc).isoformat()
    with connection:
        meta = {row["key"]: row["value"] for row in connection.execute("SELECT key, value FROM project_meta")}
        meta.setdefault("project_id", project_id)
        meta.setdefault("created_at", now)
        meta["application"] = "FrameForge"
        meta["name"] = name
        meta["modified_at"] = now
        settings_version = project.get("settings_version", SETTINGS_VERSION)
        if type(settings_version) is not int or settings_version < 0 or settings_version > SETTINGS_VERSION:
            raise ValueError("Phiên bản cài đặt dự án không hợp lệ.")
        meta["settings_version"] = str(settings_version)
        for key, value in meta.items():
            connection.execute("INSERT OR REPLACE INTO project_meta(key, value) VALUES(?, ?)", (key, value))

        connection.execute("DELETE FROM sources")
        for index, source in enumerate(project.get("sources", [])):
            if not isinstance(source, dict) or not source.get("path"):
                continue
            connection.execute(
                "INSERT INTO sources(path, position, kind, metadata_json) VALUES(?, ?, ?, ?)",
                (str(source["path"]), index, str(source.get("kind", "unknown")), json.dumps(source, ensure_ascii=False)),
            )

        connection.execute("DELETE FROM project_settings")
        settings = project.get("settings", {})
        if not isinstance(settings, dict):
            raise ValueError("Cài đặt dự án không hợp lệ.")
        for key, value in settings.items():
            connection.execute(
                "INSERT INTO project_settings(key, value_json) VALUES(?, ?)",
                (str(key), json.dumps(value, ensure_ascii=False)),
            )

        connection.execute("DELETE FROM annotations")
        connection.execute("DELETE FROM ai_negative_candidates")
        connection.execute("DELETE FROM images")
        for image in project.get("images", []):
            if not isinstance(image, dict) or not image.get("path"):
                continue
            connection.execute(
                """INSERT INTO images(
                    path, source_path, source_id, frame_index, timestamp_seconds, crop_rect_json,
                    sharpness_score, extraction_settings_json, width, height, status
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(image["path"]),
                    image.get("source_path"),
                    image.get("source_id"),
                    image.get("frame_index"),
                    image.get("timestamp_seconds"),
                    json.dumps(image["crop_rect"], ensure_ascii=False) if image.get("crop_rect") is not None else None,
                    image.get("sharpness_score"),
                    json.dumps(image["extraction_settings"], ensure_ascii=False) if image.get("extraction_settings") is not None else None,
                    int(image.get("width", 0)),
                    int(image.get("height", 0)),
                    str(image.get("status", "ready")),
                ),
            )
            for annotation in image.get("annotations", []):
                connection.execute(
                    """INSERT INTO annotations(
                        annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                        confidence, source, review_status, source_model_id, checkpoint_sha256
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        str(annotation.get("id") or uuid.uuid4()),
                        str(image["path"]),
                        int(annotation["class_id"]),
                        float(annotation["x_min"]),
                        float(annotation["y_min"]),
                        float(annotation["x_max"]),
                        float(annotation["y_max"]),
                        annotation.get("confidence"),
                        str(annotation.get("source", "manual")),
                        str(annotation.get("review_status", "unreviewed")),
                        annotation.get("source_model_id"),
                        annotation.get("checkpoint_sha256"),
                    ),
                )
            for candidate in image.get("negative_candidates", []):
                if not isinstance(candidate, dict):
                    continue
                connection.execute(
                    """INSERT INTO ai_negative_candidates(
                        candidate_id, image_path, source_model_id, checkpoint_sha256,
                        image_fingerprint, review_status, created_at, reviewed_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        str(candidate.get("id") or uuid.uuid4()), str(image["path"]),
                        str(candidate["source_model_id"]), str(candidate["checkpoint_sha256"]),
                        str(candidate["image_fingerprint"]), str(candidate.get("review_status", "needs_review")),
                        str(candidate.get("created_at") or now), candidate.get("reviewed_at"),
                    ),
                )

        connection.execute("DELETE FROM classes")
        for class_id, class_name in enumerate(project.get("class_names", [])):
            connection.execute("INSERT INTO classes(class_id, name) VALUES(?, ?)", (class_id, str(class_name)))

    return {"id": meta["project_id"], "name": name, "modified_at": now}


def create_project(path_value: str, name: str) -> Dict[str, Any]:
    path = Path(path_value).expanduser().resolve()
    if path.suffix.lower() != ".ffproj":
        raise ValueError("Dự án phải có phần mở rộng .ffproj.")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise FileExistsError("Tệp dự án đã tồn tại; hãy chọn tên khác hoặc mở dự án đó.") from error
    os.close(descriptor)
    connection = None
    try:
        connection = _connect(path)
        _initialize(connection)
        project = {
            "id": str(uuid.uuid4()),
            "name": name,
            "sources": [],
            "settings": {},
            "settings_version": SETTINGS_VERSION,
            "images": [],
            "class_names": [],
        }
        return _save(connection, project)
    except BaseException:
        if connection is not None:
            connection.close()
            connection = None
        path.unlink(missing_ok=True)
        raise
    finally:
        if connection is not None:
            connection.close()


def save_project(path_value: str, project: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(path_value).expanduser().resolve()
    if path.suffix.lower() != ".ffproj":
        raise ValueError("Dự án phải có phần mở rộng .ffproj.")
    if not path.parent.is_dir():
        raise ValueError("Thư mục lưu dự án không tồn tại.")
    created = False
    if path.exists():
        if not path.is_file():
            raise ValueError("Đường dẫn dự án không phải là tệp.")
        try:
            valid_project = _is_frameforge_project(path)
        except sqlite3.DatabaseError as error:
            raise ValueError("Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.") from error
        if not valid_project:
            raise ValueError("Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.")
    else:
        try:
            descriptor = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)
            created = True
        except FileExistsError:
            try:
                valid_project = path.is_file() and _is_frameforge_project(path)
            except sqlite3.DatabaseError as error:
                raise ValueError("Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.") from error
            if not valid_project:
                raise ValueError("Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.")
    connection = None
    try:
        connection = _connect(path)
        if created:
            _initialize(connection)
        else:
            _migrate(connection)
        return _save(connection, project)
    except BaseException:
        if connection is not None:
            connection.close()
            connection = None
        if created:
            path.unlink(missing_ok=True)
        raise
    finally:
        if connection is not None:
            connection.close()


def project_images_for_inference(path_value: str, include_labeled: bool = False) -> Dict[str, Any]:
    """List project images for one batch inference run: unlabeled, unreviewed ones, or every image."""
    path = Path(path_value).expanduser().resolve(strict=True)
    if path.suffix.lower() != ".ffproj" or not path.is_file() or not _is_frameforge_project(path):
        raise ValueError("Hãy chọn một tệp dự án FrameForge .ffproj hợp lệ.")
    connection = _connect(path)
    try:
        _migrate(connection)
        class_names = [row[0] for row in connection.execute("SELECT name FROM classes ORDER BY class_id")]
        rows = connection.execute(
            "SELECT i.path, i.width, i.height FROM images AS i ORDER BY i.rowid"
        ).fetchall() if include_labeled else connection.execute(
            """SELECT i.path, i.width, i.height FROM images AS i
            WHERE i.status != 'reviewed'
              AND NOT EXISTS (
                SELECT 1 FROM annotations AS a
                WHERE a.image_path = i.path AND (a.source = 'manual' OR a.review_status != 'rejected')
              )
              AND NOT EXISTS (
                SELECT 1 FROM ai_negative_candidates AS c
                WHERE c.image_path = i.path AND c.review_status != 'rejected'
              )
            ORDER BY i.rowid"""
        ).fetchall()
        attempts: Dict[str, set] = {}
        for row in connection.execute("SELECT image_path, checkpoint_sha256, image_fingerprint FROM ai_inference_attempts"):
            attempts.setdefault(row["image_path"], set()).add((row["checkpoint_sha256"], row["image_fingerprint"]))
        return {
            "class_names": class_names,
            "images": [
                {
                    "path": row["path"],
                    "width": row["width"],
                    "height": row["height"],
                    "inference_attempts": sorted(attempts.get(row["path"], set())),
                }
                for row in rows
            ],
        }
    finally:
        connection.close()


def load_project(path_value: str) -> Dict[str, Any]:
    path = Path(path_value).expanduser().resolve(strict=True)
    if path.suffix.lower() != ".ffproj" or not path.is_file():
        raise ValueError("Hãy chọn một tệp dự án FrameForge .ffproj.")
    readonly_uri = path.as_uri() + "?mode=ro"
    connection = sqlite3.connect(readonly_uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        check = connection.execute("PRAGMA quick_check").fetchone()[0]
        if check != "ok":
            raise ValueError("Tệp dự án SQLite không hợp lệ.")
        meta = {row["key"]: row["value"] for row in connection.execute("SELECT key, value FROM project_meta")}
        version = int(meta.get("schema_version", 0))
        if version < 1 or version > SCHEMA_VERSION:
            raise ValueError("Phiên bản cấu trúc dự án không được hỗ trợ.")
        settings_version = int(meta.get("settings_version", 0))
        if settings_version < 0 or settings_version > SETTINGS_VERSION:
            raise ValueError("Phiên bản cài đặt dự án không được hỗ trợ.")
        sources = [json.loads(row["metadata_json"]) for row in connection.execute("SELECT metadata_json FROM sources ORDER BY position")]
        settings = {row["key"]: json.loads(row["value_json"]) for row in connection.execute("SELECT key, value_json FROM project_settings")}
        settings_migrated = settings_version < SETTINGS_VERSION and settings.get("duplicate_threshold") == 5
        if settings_migrated:
            settings["duplicate_threshold"] = 1
        annotations = {}
        for row in connection.execute("SELECT * FROM annotations"):
            annotation = {
                "id": row["annotation_id"], "class_id": row["class_id"],
                "x_min": row["x_min"], "y_min": row["y_min"],
                "x_max": row["x_max"], "y_max": row["y_max"],
                "confidence": row["confidence"], "source": row["source"],
                "review_status": row["review_status"],
            }
            keys = row.keys()
            for field in ("source_model_id", "checkpoint_sha256"):
                if field in keys:
                    annotation[field] = row[field]
            if annotation["source"] == "ai" and annotation["review_status"] == "unreviewed":
                annotation["review_status"] = "needs_review"
            annotations.setdefault(row["image_path"], []).append(annotation)
        negative_candidates = {}
        if version >= 4:
            for row in connection.execute("SELECT * FROM ai_negative_candidates"):
                negative_candidates.setdefault(row["image_path"], []).append({
                    "id": row["candidate_id"],
                    "source_model_id": row["source_model_id"],
                    "checkpoint_sha256": row["checkpoint_sha256"],
                    "image_fingerprint": row["image_fingerprint"],
                    "review_status": row["review_status"],
                    "created_at": row["created_at"],
                    "reviewed_at": row["reviewed_at"],
                })
        inference_attempts = {}
        has_attempts = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'ai_inference_attempts'"
        ).fetchone()
        if has_attempts:
            for row in connection.execute("SELECT * FROM ai_inference_attempts"):
                inference_attempts.setdefault(row["image_path"], []).append({
                    "source_model_id": row["source_model_id"],
                    "checkpoint_sha256": row["checkpoint_sha256"],
                    "image_fingerprint": row["image_fingerprint"],
                    "skipped_large_objects": row["skipped_large_objects"],
                    "created_at": row["created_at"],
                })
        images = []
        for row in connection.execute("SELECT * FROM images"):
            keys = row.keys()
            image = {
                "path": row["path"],
                "source_path": row["source_path"],
                "frame_index": row["frame_index"],
                "width": row["width"],
                "height": row["height"],
                "status": row["status"],
            }
            for field, column in (
                ("source_id", "source_id"),
                ("timestamp_seconds", "timestamp_seconds"),
                ("sharpness_score", "sharpness_score"),
            ):
                if column in keys:
                    image[field] = row[column]
            for field, column in (("crop_rect", "crop_rect_json"), ("extraction_settings", "extraction_settings_json")):
                if column in keys and row[column] is not None:
                    image[field] = json.loads(row[column])
            image["annotations"] = annotations.get(image["path"], [])
            image["negative_candidates"] = negative_candidates.get(image["path"], [])
            image["inference_attempts"] = inference_attempts.get(image["path"], [])
            images.append(image)
        class_names = [row["name"] for row in connection.execute("SELECT name FROM classes ORDER BY class_id")]
        return {
            "id": meta["project_id"],
            "name": meta["name"],
            "created_at": meta.get("created_at"),
            "modified_at": meta.get("modified_at"),
            "settings_version": settings_version,
            "settings_migrated": settings_migrated,
            "sources": sources,
            "settings": settings,
            "images": images,
            "class_names": class_names,
        }
    except (sqlite3.DatabaseError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Không đọc được dự án: {0}".format(error)) from error
    finally:
        connection.close()


def set_project_classes(path_value: str, class_names: Any) -> Dict[str, Any]:
    """Replace an empty project's schema or append classes while preserving existing IDs."""
    normalized = _validate_class_names(class_names)
    path = Path(path_value).expanduser().resolve(strict=True)
    if path.suffix.lower() != ".ffproj" or not path.is_file() or not _is_frameforge_project(path):
        raise ValueError("Hãy chọn một tệp dự án FrameForge .ffproj hợp lệ.")
    connection = _connect(path)
    try:
        _migrate(connection)
        now = datetime.now(timezone.utc).isoformat()
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = [row[0] for row in connection.execute("SELECT name FROM classes ORDER BY class_id")]
            if normalized == previous:
                return {"class_names": normalized, "preserved_class_ids": True, "added_class_names": []}
            append_only = normalized[:len(previous)] == previous
            if not append_only:
                if connection.execute("SELECT 1 FROM annotations LIMIT 1").fetchone() or connection.execute(
                    "SELECT 1 FROM ai_negative_candidates LIMIT 1"
                ).fetchone():
                    raise ValueError("Dự án đã có nhãn hoặc candidate AI. Chỉ có thể thêm lớp vào cuối danh sách.")
                connection.execute("DELETE FROM classes")
                connection.execute("DELETE FROM ai_inference_attempts")
                connection.execute("UPDATE images SET status = 'ready' WHERE status = 'reviewed'")
            start = len(previous) if append_only else 0
            connection.executemany(
                "INSERT INTO classes(class_id, name) VALUES(?, ?)", enumerate(normalized[start:], start)
            )
            connection.execute(
                "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?)", (now,)
            )
        old_names = {name.casefold() for name in previous}
        return {
            "class_names": normalized,
            "preserved_class_ids": append_only,
            "added_class_names": [name for name in normalized if name.casefold() not in old_names],
        }
    except sqlite3.DatabaseError as error:
        raise ValueError("Không đổi được class của dự án: {0}".format(error)) from error
    finally:
        connection.close()
