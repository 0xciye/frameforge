"""Tests for SQLite project persistence, migrations, classes, and annotation/AI suggestion rules."""

import hashlib
import sqlite3
from pathlib import Path

import pytest

import frameforge_engine
from frameforge.dataset import validate_dataset
from frameforge.project import (
    create_project,
    load_project,
    review_ai_negative_candidate,
    save_ai_suggestions,
    save_annotations,
    save_project,
    set_project_classes,
)
from helpers import create_annotation_project, register_annotation_checkpoint


def test_sqlite_project_round_trips_settings_images_and_annotations(tmp_path: Path):
    project_path = tmp_path / "demo.ffproj"
    created = create_project(str(project_path), "Dự án thử")
    project = {
        "id": created["id"],
        "name": "Dự án thử",
        "sources": [{"path": "/tmp/source.mp4", "name": "source.mp4", "kind": "video", "width": 640, "height": 360}],
        "settings": {"interval": 5, "crop_mode": "letterbox"},
        "images": [{
            "path": "/tmp/frame.jpg", "source_path": "/tmp/source.mp4", "frame_index": 10,
            "source_id": "source-identity", "timestamp_seconds": 1.25,
            "crop_rect": {"x": 1120, "y": 560, "width": 320, "height": 320},
            "sharpness_score": 82.5, "extraction_settings": {"crop_mode": "center"},
            "width": 320, "height": 320, "status": "ready", "annotations": [{
                "id": "annotation-1", "class_id": 0, "x_min": 10, "y_min": 20,
                "x_max": 100, "y_max": 120, "confidence": 0.9, "source": "ai",
                "review_status": "unreviewed",
            }],
        }],
        "class_names": ["person"],
    }
    save_project(str(project_path), project)

    reopened = load_project(str(project_path))

    assert reopened["id"] == created["id"]
    assert reopened["settings"] == project["settings"]
    assert reopened["sources"][0]["path"] == "/tmp/source.mp4"
    assert reopened["images"][0]["annotations"][0]["class_id"] == 0
    assert reopened["images"][0]["source_id"] == "source-identity"
    assert reopened["images"][0]["timestamp_seconds"] == 1.25
    assert reopened["images"][0]["crop_rect"] == project["images"][0]["crop_rect"]
    assert reopened["images"][0]["sharpness_score"] == 82.5
    assert reopened["images"][0]["extraction_settings"] == {"crop_mode": "center"}
    assert reopened["class_names"] == ["person"]


def test_legacy_dhash_default_migrates_once_and_preserves_later_choice(tmp_path: Path):
    project_path = tmp_path / "legacy-dhash.ffproj"
    save_project(str(project_path), {
        "name": "Legacy dHash",
        "settings_version": 0,
        "sources": [],
        "settings": {"duplicate_threshold": 5},
        "images": [{
            "path": str(tmp_path / "crop.jpg"),
            "width": 320,
            "height": 320,
            "status": "ready",
            "extraction_settings": {"duplicate_threshold": 5},
            "annotations": [],
        }],
        "class_names": ["head", "body"],
    })

    migrated = load_project(str(project_path))

    assert migrated["settings"]["duplicate_threshold"] == 1
    assert migrated["settings_migrated"] is True
    assert migrated["settings_version"] == 0
    assert migrated["images"][0]["extraction_settings"]["duplicate_threshold"] == 5

    migrated["settings"]["duplicate_threshold"] = 5
    migrated["settings_version"] = 1
    save_project(str(project_path), migrated)
    reopened = load_project(str(project_path))

    assert reopened["settings"]["duplicate_threshold"] == 5
    assert reopened["settings_migrated"] is False
    assert reopened["settings_version"] == 1


def test_new_project_starts_without_predefined_classes(tmp_path: Path):
    project_path = tmp_path / "defaults.ffproj"

    create_project(str(project_path), "Defaults")

    assert load_project(str(project_path))["class_names"] == []


def test_save_annotations_command_persists_pixel_boxes_and_review_state(tmp_path: Path):
    project_path, image_path = create_annotation_project(tmp_path)
    request = {
        "id": "save-label-1",
        "command": "save_annotations",
        "arguments": {
            "path": str(project_path),
            "image_path": image_path,
            "annotations": [{
                "id": "head-1",
                "class_id": 0,
                "x_min": 120.5,
                "y_min": 84,
                "x_max": 640,
                "y_max": 420.25,
                "confidence": None,
                "source": "manual",
                "review_status": "reviewed",
            }],
            "status": "reviewed",
            "image_fingerprint": hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
        },
    }

    response = frameforge_engine.handle_request(request)
    reopened = load_project(str(project_path))
    image = reopened["images"][0]

    assert response["ok"] is True
    assert response["data"]["annotation_count"] == 1
    assert image["status"] == "reviewed"
    assert image["annotations"][0]["class_id"] == 0
    assert image["annotations"][0]["x_min"] == 120.5
    assert image["annotations"][0]["y_max"] == 420.25
    assert image["annotations"][0]["review_status"] == "reviewed"


def test_save_annotations_rejects_invalid_boxes_without_replacing_saved_labels(tmp_path: Path):
    project_path, image_path = create_annotation_project(tmp_path)
    saved = [{
        "id": "saved-box",
        "class_id": 0,
        "x_min": 10,
        "y_min": 20,
        "x_max": 100,
        "y_max": 120,
        "source": "manual",
        "review_status": "unreviewed",
    }]
    fingerprint = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    save_annotations(str(project_path), image_path, saved, "ready", fingerprint)

    for invalid in (
        {**saved[0], "x_max": 10},
        {**saved[0], "x_max": 1921},
        {**saved[0], "class_id": 2},
        {**saved[0], "x_min": float("nan")},
    ):
        with pytest.raises(ValueError):
            save_annotations(str(project_path), image_path, [invalid], "ready", fingerprint)
        reopened = load_project(str(project_path))
        assert reopened["images"][0]["annotations"][0]["id"] == "saved-box"


def test_save_annotations_detects_image_changes_after_preview(tmp_path: Path):
    project_path, image_path = create_annotation_project(tmp_path)
    old_fingerprint = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    Path(image_path).write_bytes(b"replacement image bytes")

    with pytest.raises(ValueError, match="đã thay đổi"):
        save_annotations(str(project_path), image_path, [], "ready", old_fingerprint)


def test_ai_suggestions_keep_provenance_and_can_be_retried_after_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    project_path, image_path = create_annotation_project(tmp_path)
    checkpoint = register_annotation_checkpoint(tmp_path)
    fingerprint = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    prediction = {"class_id": 0, "bbox_xyxy": [10, 20, 120, 140], "confidence": 0.8}

    first = save_ai_suggestions(str(project_path), image_path, [prediction], fingerprint, str(checkpoint))
    ai_box = first["annotations"][0]
    assert ai_box["review_status"] == "needs_review"
    assert ai_box["source_model_id"] == "run-annotation-fixture"
    assert ai_box["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    manual_box = {
        "id": "manual-box", "class_id": 1, "x_min": 200, "y_min": 200,
        "x_max": 300, "y_max": 300, "source": "manual", "review_status": "unreviewed",
    }
    saved = save_annotations(str(project_path), image_path, [manual_box], "ready", fingerprint)
    assert {item["source"] for item in saved["annotations"]} == {"manual", "ai"}
    reopened = load_project(str(project_path))["images"][0]["annotations"]
    reopened_ai = next(item for item in reopened if item["source"] == "ai")
    assert reopened_ai["source_model_id"] == "run-annotation-fixture"

    with pytest.raises(ValueError, match="provenance"):
        save_annotations(
            str(project_path), image_path,
            [manual_box, {**reopened_ai, "checkpoint_sha256": "b" * 64}],
            "ready", fingerprint,
        )

    rejected = {**reopened_ai, "review_status": "rejected"}
    save_annotations(str(project_path), image_path, [manual_box, rejected], "ready", fingerprint)
    second = save_ai_suggestions(str(project_path), image_path, [prediction], fingerprint, str(checkpoint))
    assert second["annotation_count"] == 1
    reopened = load_project(str(project_path))["images"][0]["annotations"]
    assert {item["review_status"] for item in reopened if item["source"] == "ai"} == {"rejected", "needs_review"}


def test_empty_inference_candidate_requires_review_before_becoming_negative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    project_path, image_path = create_annotation_project(tmp_path)
    checkpoint = register_annotation_checkpoint(tmp_path)
    fingerprint = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()

    saved = save_ai_suggestions(str(project_path), image_path, [], fingerprint, str(checkpoint))
    candidate = saved["negative_candidate"]
    assert candidate["review_status"] == "needs_review"
    assert load_project(str(project_path))["images"][0]["status"] == "ready"
    with pytest.raises(ValueError, match="preview"):
        review_ai_negative_candidate(str(project_path), candidate["id"], "confirmed_negative", "0" * 64)

    rejected = review_ai_negative_candidate(str(project_path), candidate["id"], "rejected")
    assert rejected["negative_candidate"]["review_status"] == "rejected"
    retry = save_ai_suggestions(str(project_path), image_path, [], fingerprint, str(checkpoint))
    accepted = review_ai_negative_candidate(
        str(project_path), retry["negative_candidate"]["id"], "confirmed_negative", fingerprint,
    )
    reopened = load_project(str(project_path))["images"][0]
    assert accepted["status"] == "reviewed"
    assert reopened["status"] == "reviewed"
    assert reopened["negative_candidates"][-1]["review_status"] == "confirmed_negative"


def test_pending_negative_candidate_cannot_be_marked_reviewed_through_annotation_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    project_path, image_path = create_annotation_project(tmp_path)
    checkpoint = register_annotation_checkpoint(tmp_path)
    fingerprint = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    saved = save_ai_suggestions(str(project_path), image_path, [], fingerprint, str(checkpoint))

    with pytest.raises(ValueError, match="candidate AI"):
        save_annotations(str(project_path), image_path, [], "reviewed", fingerprint)

    assert load_project(str(project_path))["images"][0]["negative_candidates"][0]["id"] == saved["negative_candidate"]["id"]


@pytest.mark.parametrize("prediction", [
    {"class_id": 0, "bbox_xyxy": [True, 20, 120, 140], "confidence": 0.8},
    {"class_id": 0, "bbox_xyxy": [10, 20, 120, 140], "confidence": True},
    {"class_id": 0, "bbox_xyxy": ["10", 20, 120, 140], "confidence": 0.8},
    {"class_id": 0, "bbox_xyxy": [10, 20, 120, 140], "confidence": "0.8"},
])
def test_ai_suggestions_reject_non_numeric_box_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prediction: dict,
):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    project_path, image_path = create_annotation_project(tmp_path)
    checkpoint = register_annotation_checkpoint(tmp_path)
    fingerprint = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="phải là số"):
        save_ai_suggestions(str(project_path), image_path, [prediction], fingerprint, str(checkpoint))

    assert load_project(str(project_path))["images"][0]["annotations"] == []


def test_schema_v1_project_loads_and_migrates_on_save(tmp_path: Path):
    project_path = tmp_path / "legacy.ffproj"
    connection = sqlite3.connect(project_path)
    connection.executescript(
        """
        CREATE TABLE project_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE sources (path TEXT PRIMARY KEY, position INTEGER NOT NULL, kind TEXT NOT NULL, metadata_json TEXT NOT NULL);
        CREATE TABLE project_settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
        CREATE TABLE images (path TEXT PRIMARY KEY, source_path TEXT, frame_index INTEGER, width INTEGER NOT NULL, height INTEGER NOT NULL, status TEXT NOT NULL);
        CREATE TABLE classes (class_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE annotations (
            annotation_id TEXT PRIMARY KEY, image_path TEXT NOT NULL REFERENCES images(path) ON DELETE CASCADE,
            class_id INTEGER NOT NULL, x_min REAL NOT NULL, y_min REAL NOT NULL, x_max REAL NOT NULL, y_max REAL NOT NULL,
            confidence REAL, source TEXT NOT NULL, review_status TEXT NOT NULL
        );
        INSERT INTO project_meta VALUES('schema_version', '1');
        INSERT INTO project_meta VALUES('project_id', 'legacy-project');
        INSERT INTO project_meta VALUES('application', 'FrameForge');
        INSERT INTO project_meta VALUES('name', 'Legacy');
        INSERT INTO sources VALUES('/tmp/source.mp4', 0, 'video', '{"path":"/tmp/source.mp4","name":"source.mp4","kind":"video"}');
        INSERT INTO images VALUES('/tmp/old-frame.jpg', '/tmp/source.mp4', 2, 640, 360, 'ready');
        """
    )
    connection.commit()
    connection.close()

    loaded = load_project(str(project_path))
    loaded["images"][0].update({
        "source_id": "source-identity",
        "timestamp_seconds": 0.2,
        "crop_rect": {"x": 16, "y": 12, "width": 32, "height": 24},
        "extraction_settings": {"crop_mode": "center"},
    })
    save_project(str(project_path), loaded)

    reopened = load_project(str(project_path))
    assert reopened["images"][0]["path"] == "/tmp/old-frame.jpg"
    assert reopened["images"][0]["crop_rect"] == {"x": 16, "y": 12, "width": 32, "height": 24}
    connection = sqlite3.connect(project_path)
    version = connection.execute("SELECT value FROM project_meta WHERE key = 'schema_version'").fetchone()[0]
    connection.close()
    assert version == "4"


def test_save_project_preserves_an_unrelated_existing_file(tmp_path: Path):
    path = tmp_path / "notes.ffproj"
    original = "not a FrameForge project"
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="không phải là dự án FrameForge"):
        save_project(str(path), {"name": "Không ghi đè"})

    assert path.read_text(encoding="utf-8") == original


def test_project_classes_follow_model_only_before_labels_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    project_path, image_path = create_annotation_project(tmp_path)

    with pytest.raises(ValueError, match="trùng"):
        set_project_classes(str(project_path), ["person", "Person"])
    result = set_project_classes(str(project_path), [" person ", "car", "bike"])

    assert result["class_names"] == ["person", "car", "bike"]
    assert load_project(str(project_path))["class_names"] == ["person", "car", "bike"]

    fingerprint = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    save_annotations(str(project_path), image_path, [{
        "class_id": 2, "x_min": 1, "y_min": 1, "x_max": 10, "y_max": 10,
        "source": "manual", "review_status": "unreviewed",
    }], "ready", fingerprint)
    with pytest.raises(ValueError, match="đã có nhãn"):
        set_project_classes(str(project_path), ["head", "body"])
    assert load_project(str(project_path))["class_names"] == ["person", "car", "bike"]


def test_edge_only_suggestion_records_attempt_without_negative_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    project_path, image_path = create_annotation_project(tmp_path)
    checkpoint = register_annotation_checkpoint(tmp_path)
    fingerprint = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()

    saved = save_ai_suggestions(str(project_path), image_path, [], fingerprint, str(checkpoint), 2)

    assert saved["negative_candidate"] is None
    assert saved["annotations"] == []
    image = load_project(str(project_path))["images"][0]
    assert image["negative_candidates"] == []
    assert image["inference_attempts"][0]["image_fingerprint"] == fingerprint
    assert image["inference_attempts"][0]["skipped_large_objects"] == 2
    with pytest.raises(ValueError, match="chạm biên"):
        save_ai_suggestions(str(project_path), image_path, [], fingerprint, str(checkpoint), 2)
    report = validate_dataset(str(project_path), "source", 1.0, 0.0, 0.0, 1)
    assert report["included_image_count"] == 0
