"""Tests for dataset validation, negative sampling, review gates, and YOLO export."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from frameforge.dataset import export_yolo_dataset, validate_dataset
from frameforge.media import _dhash
from frameforge.project import load_project, review_ai_negative_candidate, save_project
from helpers import create_dataset_project


def test_dataset_validation_groups_by_source_and_excludes_unreviewed_negatives(tmp_path: Path):
    project_path, _ = create_dataset_project(tmp_path)

    report = validate_dataset(
        str(project_path), "source", train_ratio=0.5, val_ratio=0.5, test_ratio=0, seed=23, negative_ratio=1.0,
    )

    assert report["valid"] is True
    assert report["image_count"] == 4
    assert report["included_image_count"] == 3
    assert report["positive_image_count"] == 2
    assert report["reviewed_negative_count"] == 1
    assert report["candidate_negative_excluded_count"] == 1
    assert report["annotation_count"] == 2
    assert report["split_counts"]["train"] > 0
    assert report["split_counts"]["val"] > 0
    assert report["split_counts"]["test"] == 0
    assert any("chưa review" in warning for warning in report["warnings"])
    assert report["duplicate_basename_groups"] == 1


def test_dataset_export_includes_manual_boxes_without_review(tmp_path: Path):
    # Boxes a person drew need no review step (user rule); only AI suggestions do.
    project_path, image_paths = create_dataset_project(tmp_path)
    project = load_project(str(project_path))
    unreviewed = next(item for item in project["images"] if item["path"] == str(image_paths["a_positive"]))
    unreviewed["status"] = "ready"
    unreviewed["annotations"][0]["review_status"] = "unreviewed"
    save_project(str(project_path), project)

    report = validate_dataset(str(project_path), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0)

    assert report["valid"] is True
    assert report["included_image_count"] == 3
    assert report["positive_image_count"] == 2
    assert report["unreviewed_annotation_excluded_count"] == 0

    output_root = tmp_path / "review-gated-exports"
    output_root.mkdir()
    result = export_yolo_dataset(str(project_path), str(output_root), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0)
    manifest = json.loads((Path(result["path"]) / "manifest.json").read_text(encoding="utf-8"))
    assert any(item["source_image"] == str(image_paths["a_positive"]) for item in manifest["images"])


def test_dataset_required_classes_keep_only_images_with_every_class(tmp_path: Path):
    project_path, image_paths = create_dataset_project(tmp_path)
    project = load_project(str(project_path))
    both = next(item for item in project["images"] if item["path"] == str(image_paths["a_positive"]))
    both["annotations"].append({
        "id": "a-body", "class_id": 1, "x_min": 30, "y_min": 10, "x_max": 50, "y_max": 40,
        "review_status": "reviewed",
    })
    save_project(str(project_path), project)

    report = validate_dataset(str(project_path), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0, required_class_ids=[0, 1])

    # a_positive has head + body; b_positive has only body; a_negative has no box; all but a_positive drop.
    assert report["valid"] is True
    assert report["included_image_count"] == 1
    assert report["missing_required_excluded_count"] == 2
    assert report["required_class_ids"] == [0, 1]

    output_root = tmp_path / "required-exports"
    output_root.mkdir()
    result = export_yolo_dataset(
        str(project_path), str(output_root), "source", 1.0, 0, 0, 23, negative_ratio=1.0, required_class_ids=[0, 1],
    )
    manifest = json.loads((Path(result["path"]) / "manifest.json").read_text(encoding="utf-8"))
    assert [item["source_image"] for item in manifest["images"]] == [str(image_paths["a_positive"])]
    assert manifest["split"]["required_class_ids"] == [0, 1]

    unfiltered = validate_dataset(str(project_path), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0, required_class_ids=[])
    assert unfiltered["included_image_count"] == 3
    invalid = validate_dataset(str(project_path), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0, required_class_ids=[5])
    assert invalid["valid"] is False


def test_dataset_negative_sampling_respects_ratio_seed_and_visual_diversity(tmp_path: Path):
    image_root = tmp_path / "negative-sampling"
    image_root.mkdir()
    images = []

    def add_image(name: str, frame: np.ndarray, positive: bool) -> None:
        path = image_root / (name + ".png")
        assert cv2.imwrite(str(path), frame)
        images.append({
            "path": str(path), "source_path": str(tmp_path / (name + ".mp4")),
            "source_id": name, "frame_index": 0, "timestamp_seconds": 0.0,
            "width": 64, "height": 48, "status": "reviewed",
            "annotations": [{
                "id": name + "-box", "class_id": 0,
                "x_min": 8, "y_min": 6, "x_max": 32, "y_max": 36,
                "review_status": "reviewed",
            }] if positive else [],
        })

    for index in range(20):
        add_image("positive-{0}".format(index), np.full((48, 64, 3), 30 + index * 7, dtype=np.uint8), True)

    rising = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (48, 1))
    falling = np.tile(np.linspace(255, 0, 64, dtype=np.uint8), (48, 1))
    checker = np.indices((48, 64)).sum(axis=0).astype(np.uint8) % 2 * 255
    for index in range(10):
        add_image("negative-near-{0}".format(index), cv2.cvtColor(rising, cv2.COLOR_GRAY2BGR), False)
    add_image("negative-falling", cv2.cvtColor(falling, cv2.COLOR_GRAY2BGR), False)
    add_image("negative-checker", cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR), False)

    project_path = tmp_path / "negative-sampling.ffproj"
    save_project(str(project_path), {
        "id": "negative-sampling-project", "name": "Negative sampling fixture",
        "sources": [], "settings": {}, "class_names": ["object"], "images": images,
    })
    output_root = tmp_path / "negative-sampling-exports"
    output_root.mkdir()
    arguments = {
        "split_mode": "source", "train_ratio": 1.0, "val_ratio": 0.0, "test_ratio": 0.0,
        "seed": 23, "negative_ratio": 0.1,
    }

    report = validate_dataset(str(project_path), **arguments)

    assert report["valid"] is True
    assert report["positive_image_count"] == 20
    assert report["negative_samples_available_count"] == 12
    assert report["negative_sample_target_count"] == 2
    assert report["reviewed_negative_count"] == 2
    assert report["negative_ratio_actual"] <= 0.1

    first = export_yolo_dataset(str(project_path), str(output_root), **arguments)
    second = export_yolo_dataset(str(project_path), str(output_root), **arguments)
    first_manifest = json.loads((Path(first["path"]) / "manifest.json").read_text(encoding="utf-8"))
    second_manifest = json.loads((Path(second["path"]) / "manifest.json").read_text(encoding="utf-8"))
    first_negatives = sorted(item["sha256"] for item in first_manifest["images"] if item["annotation_count"] == 0)
    second_negatives = sorted(item["sha256"] for item in second_manifest["images"] if item["annotation_count"] == 0)
    assert first_negatives == second_negatives
    assert len(first_negatives) == 2
    selected_hashes = [
        _dhash(cv2.imread(item["source_image"], cv2.IMREAD_COLOR))
        for item in first_manifest["images"] if item["annotation_count"] == 0
    ]
    assert (selected_hashes[0] ^ selected_hashes[1]).bit_count() > 5


def test_dataset_negative_sampling_accepts_zero_and_all_and_rejects_invalid_ratio(tmp_path: Path):
    project_path, _ = create_dataset_project(tmp_path)

    zero = validate_dataset(str(project_path), "source", 1.0, 0.0, 0.0, 23, negative_ratio=0.0)
    all_negatives = validate_dataset(str(project_path), "source", 1.0, 0.0, 0.0, 23, negative_ratio=1.0)

    assert zero["reviewed_negative_count"] == 0
    assert all_negatives["reviewed_negative_count"] == 1
    for value in (True, -0.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match="Tỷ lệ ảnh negative"):
            validate_dataset(str(project_path), "source", 1.0, 0.0, 0.0, 23, negative_ratio=value)


def test_dataset_export_excludes_pending_ai_as_box_and_reviewed_negative(tmp_path: Path):
    project_path, image_paths = create_dataset_project(tmp_path)
    project = load_project(str(project_path))
    positive = next(item for item in project["images"] if item["path"] == str(image_paths["a_positive"]))
    positive["annotations"].append({
        "id": "reviewed-ai", "class_id": 1, "x_min": 32, "y_min": 8,
        "x_max": 55, "y_max": 40, "confidence": 0.95, "source": "ai",
        "review_status": "reviewed", "source_model_id": "run-fixture",
        "checkpoint_sha256": "b" * 64,
    })
    image = next(item for item in project["images"] if item["path"] == str(image_paths["a_negative"]))
    image["annotations"] = [{
        "id": "pending-ai", "class_id": 0, "x_min": 4, "y_min": 4,
        "x_max": 30, "y_max": 30, "confidence": 0.9, "source": "ai",
        "review_status": "needs_review", "source_model_id": "run-fixture",
        "checkpoint_sha256": "a" * 64,
    }]
    save_project(str(project_path), project)

    report = validate_dataset(str(project_path), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0)
    assert report["valid"] is True
    assert report["pending_suggestion_count"] == 1
    assert report["reviewed_negative_count"] == 0
    assert report["candidate_negative_excluded_count"] == 1
    assert report["pending_ai_image_excluded_count"] == 1
    assert report["included_image_count"] == 2
    assert report["annotation_count"] == 3

    output_root = tmp_path / "exports"
    output_root.mkdir()
    result = export_yolo_dataset(str(project_path), str(output_root), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0)
    manifest = json.loads((Path(result["path"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["summary"]["pending_suggestion_count"] == 1
    assert all(item["source_image"] != str(image_paths["a_negative"]) for item in manifest["images"])
    exported_positive = next(item for item in manifest["images"] if item["source_image"] == str(image_paths["a_positive"]))
    ai_provenance = next(item for item in exported_positive["annotation_provenance"] if item["source"] == "ai")
    assert ai_provenance["review_status"] == "reviewed"
    assert ai_provenance["source_model_id"] == "run-fixture"
    assert ai_provenance["checkpoint_sha256"] == "b" * 64


def test_dataset_excludes_image_with_accepted_and_pending_ai_boxes(tmp_path: Path):
    # Exporting only the accepted box would label the pending object as background.
    project_path, image_paths = create_dataset_project(tmp_path)
    project = load_project(str(project_path))
    mixed = next(item for item in project["images"] if item["path"] == str(image_paths["b_positive"]))
    mixed["annotations"].append({
        "id": "pending-head", "class_id": 0, "x_min": 2, "y_min": 2, "x_max": 12, "y_max": 12,
        "confidence": 0.6, "source": "ai", "review_status": "needs_review",
        "source_model_id": "run-fixture", "checkpoint_sha256": "a" * 64,
    })
    save_project(str(project_path), project)

    report = validate_dataset(str(project_path), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0)

    assert report["pending_ai_image_excluded_count"] == 1
    assert report["positive_image_count"] == 1
    assert any("gợi ý AI chờ duyệt" in warning for warning in report["warnings"])


def test_dataset_requires_review_for_ai_candidate_negative_and_records_provenance(tmp_path: Path):
    project_path, image_paths = create_dataset_project(tmp_path)
    project = load_project(str(project_path))
    candidate_image = next(item for item in project["images"] if item["path"] == str(image_paths["a_negative"]))
    fingerprint = hashlib.sha256(image_paths["a_negative"].read_bytes()).hexdigest()
    candidate_image["negative_candidates"] = [{
        "id": "candidate-negative-1",
        "source_model_id": "run-negative-fixture",
        "checkpoint_sha256": "c" * 64,
        "image_fingerprint": fingerprint,
        "review_status": "needs_review",
        "created_at": "2026-10-14T00:00:00Z",
        "reviewed_at": None,
    }]
    candidate_image["status"] = "reviewed"
    save_project(str(project_path), project)

    pending_report = validate_dataset(str(project_path), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0)
    assert pending_report["pending_negative_candidate_count"] == 1
    assert pending_report["included_image_count"] == 2

    review_ai_negative_candidate(
        str(project_path), "candidate-negative-1", "confirmed_negative", fingerprint,
    )
    confirmed_report = validate_dataset(str(project_path), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0)
    assert confirmed_report["reviewed_negative_count"] == 1
    output_root = tmp_path / "negative-exports"
    output_root.mkdir()
    result = export_yolo_dataset(str(project_path), str(output_root), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0)
    manifest = json.loads((Path(result["path"]) / "manifest.json").read_text(encoding="utf-8"))
    exported = next(item for item in manifest["images"] if item["source_image"] == str(image_paths["a_negative"]))
    assert exported["negative_candidate_provenance"][0]["review_status"] == "confirmed_negative"
    assert exported["negative_candidate_provenance"][0]["checkpoint_sha256"] == "c" * 64


def test_yolo_export_writes_normalized_labels_manifest_and_unique_version(tmp_path: Path):
    project_path, image_paths = create_dataset_project(tmp_path)
    output_root = tmp_path / "exports"
    output_root.mkdir()

    result = export_yolo_dataset(
        str(project_path), str(output_root), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0,
    )
    root = Path(result["path"])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data_config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))

    assert result["image_count"] == 3
    assert data_config["train"] == "images/train"
    assert data_config["val"] == "images/val"
    assert data_config["names"] == {0: "head", 1: "body"}
    # A relative "path" would resolve against the trainer's working directory (Ultralytics), not this folder.
    assert "path" not in data_config
    assert len(manifest["images"]) == 3
    assert all(
        item["split"] == "train" for item in manifest["images"]
        if item["source_id"] == "source-a"
    ) or all(
        item["split"] == "val" for item in manifest["images"]
        if item["source_id"] == "source-a"
    )
    assert not any(item["source_image"] == str(image_paths["b_candidate"]) for item in manifest["images"])
    positive = next(item for item in manifest["images"] if item["source_image"] == str(image_paths["a_positive"]))
    label_text = (root / positive["exported_label"]).read_text(encoding="utf-8")
    assert label_text == "0 0.25000000 0.25000000 0.25000000 0.33333333\n"
    negative = next(item for item in manifest["images"] if item["source_image"] == str(image_paths["a_negative"]))
    assert (root / negative["exported_label"]).read_text(encoding="utf-8") == ""
    assert (root / positive["exported_image"]).read_bytes() == image_paths["a_positive"].read_bytes()

    next_version = export_yolo_dataset(
        str(project_path), str(output_root), "source", 0.5, 0.5, 0, 23, negative_ratio=1.0,
    )
    assert next_version["path"] != result["path"]
    assert len(list(output_root.glob("frameforge_dataset_*"))) == 2


def test_dataset_validation_blocks_invalid_class_ids_and_corrupt_images(tmp_path: Path):
    invalid_class_project, _ = create_dataset_project(tmp_path / "invalid-class", invalid_class=True)
    invalid_class_report = validate_dataset(
        str(invalid_class_project), "source", train_ratio=0.5, val_ratio=0.5, test_ratio=0,
    )
    assert invalid_class_report["valid"] is False
    assert any("Class ID" in error for error in invalid_class_report["errors"])

    corrupt_project, corrupt_paths = create_dataset_project(tmp_path / "corrupt")
    corrupt_paths["a_positive"].write_bytes(b"not an image")
    corrupt_report = validate_dataset(
        str(corrupt_project), "source", train_ratio=0.5, val_ratio=0.5, test_ratio=0,
    )
    assert corrupt_report["valid"] is False
    assert any("hỏng hoặc không đọc được" in error for error in corrupt_report["errors"])
