"""Shared fixture builders for FrameForge engine tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from frameforge import models
from frameforge.project import create_project, save_project


def create_video(path: Path, frames: list[np.ndarray], fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    assert writer.isOpened(), "MJPG test fixture codec is unavailable"
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def distinct_frame(index: int) -> np.ndarray:
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    cv2.rectangle(frame, (index * 5, 8), (min(index * 5 + 18, 63), 38), (80 + index * 12, 190, 240), -1)
    cv2.putText(frame, str(index), (2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return frame


def create_dataset_project(tmp_path: Path, invalid_class: bool = False) -> tuple[Path, dict[str, Path]]:
    image_root = tmp_path / "images"
    source_a = image_root / "source-a"
    source_b = image_root / "source-b"
    source_a.mkdir(parents=True)
    source_b.mkdir(parents=True)
    image_paths = {
        "a_positive": source_a / "same.png",
        "a_negative": source_a / "negative.png",
        "b_positive": source_b / "same.png",
        "b_candidate": source_b / "candidate.png",
    }
    for index, path in enumerate(image_paths.values()):
        frame = np.full((48, 64, 3), 40 + index * 35, dtype=np.uint8)
        cv2.imwrite(str(path), frame)

    project_path = tmp_path / "dataset.ffproj"
    project = {
        "id": "dataset-project-id",
        "name": "Fixture dataset",
        "sources": [
            {"path": str(tmp_path / "source-a.mp4"), "kind": "video", "fps": 10.0},
            {"path": str(tmp_path / "source-b.mp4"), "kind": "video", "fps": 10.0},
        ],
        "settings": {"crop_mode": "center", "output_width": 320, "output_height": 320},
        "class_names": ["head", "body"],
        "images": [
            {
                "path": str(image_paths["a_positive"]), "source_path": str(tmp_path / "source-a.mp4"),
                "source_id": "source-a", "frame_index": 10, "timestamp_seconds": 1.0,
                "width": 64, "height": 48, "status": "reviewed",
                "annotations": [{
                    "id": "a-box", "class_id": 99 if invalid_class else 0,
                    "x_min": 8, "y_min": 4, "x_max": 24, "y_max": 20,
                    "review_status": "reviewed",
                }],
            },
            {
                "path": str(image_paths["a_negative"]), "source_path": str(tmp_path / "source-a.mp4"),
                "source_id": "source-a", "frame_index": 20, "timestamp_seconds": 2.0,
                "width": 64, "height": 48, "status": "reviewed", "annotations": [],
            },
            {
                "path": str(image_paths["b_positive"]), "source_path": str(tmp_path / "source-b.mp4"),
                "source_id": "source-b", "frame_index": 10, "timestamp_seconds": 1.0,
                "width": 64, "height": 48, "status": "reviewed",
                "annotations": [{
                    "id": "b-box", "class_id": 1,
                    "x_min": 16, "y_min": 12, "x_max": 48, "y_max": 36,
                    "review_status": "reviewed",
                }],
            },
            {
                "path": str(image_paths["b_candidate"]), "source_path": str(tmp_path / "source-b.mp4"),
                "source_id": "source-b", "frame_index": 20, "timestamp_seconds": 2.0,
                "width": 64, "height": 48, "status": "ready", "annotations": [],
            },
        ],
    }
    save_project(str(project_path), project)
    return project_path, image_paths


def create_annotation_project(tmp_path: Path) -> tuple[Path, str]:
    project_path = tmp_path / "labels.ffproj"
    created = create_project(str(project_path), "Labels")
    image_file = tmp_path / "frame.jpg"
    image_file.write_bytes(b"fixture image bytes")
    image_path = str(image_file)
    save_project(str(project_path), {
        "id": created["id"],
        "name": "Labels",
        "sources": [],
        "settings": {},
        "images": [{
            "path": image_path,
            "width": 1920,
            "height": 1080,
            "status": "ready",
            "annotations": [],
        }],
        "class_names": ["head", "body"],
    })
    return project_path, image_path


def register_annotation_checkpoint(tmp_path: Path) -> Path:
    output_dir = tmp_path / "output" / "imported" / "run"
    weights = output_dir / "weights"
    weights.mkdir(parents=True)
    checkpoint = weights / "model.onnx"
    checkpoint.write_bytes(b"verified model fixture")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    models._persist_run({
        "run_id": "run-annotation-fixture",
        "format": "onnx",
        "source": "frameforge_import",
        "checkpoint_trusted": True,
        "queue_id": "queue-annotation-fixture",
        "status": "completed",
        "model": "YOLO11n",
        "architecture": "yolo11n",
        "task": "detect",
        "class_names": ["head", "body"],
        "output_dir": str(output_dir),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": digest,
        "requested_imgsz": 64,
        "created_at": models._now(),
    })
    return checkpoint
