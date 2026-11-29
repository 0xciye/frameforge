"""Tests for the JSON-lines engine protocol and top-level command dispatch."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import frameforge_engine
from helpers import create_video, distinct_frame

ENGINE_ROOT = Path(__file__).resolve().parents[1]


def test_health_response_contains_engine_capabilities():
    response = frameforge_engine.handle_request({"id": "test-1", "command": "health"})

    assert response["id"] == "test-1"
    assert response["ok"] is True
    assert response["data"]["engine"] == "FrameForge Engine"
    assert "health" in response["data"]["capabilities"]


def test_unknown_command_returns_structured_error():
    response = frameforge_engine.handle_request({"id": 2, "command": "train_model"})

    assert response["ok"] is False
    assert response["error"]["code"] == "unknown_command"


def test_center_crop_preview_command_routes_to_crop_preview(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        frameforge_engine,
        "preview_center_crop",
        lambda path, frame_index, width, height: {"path": path, "frame_index": frame_index, "width": width, "height": height},
    )

    response = frameforge_engine.handle_request({
        "id": "crop-preview-1",
        "command": "preview_center_crop",
        "arguments": {"path": "/media/clip.mp4", "frame_index": 6, "width": 320, "height": 256},
    })

    assert response["ok"] is True
    assert response["data"] == {"path": "/media/clip.mp4", "frame_index": 6, "width": 320, "height": 256}


def test_yolo_inference_command_routes_threshold_and_cancellation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        frameforge_engine,
        "predict_crops",
        lambda checkpoint, images, confidence, iou, classes, cancel_file, progress: {
            "checkpoint": checkpoint,
            "images": images,
            "confidence": confidence,
            "iou": iou,
            "classes": classes,
            "cancel_file": cancel_file,
            "progress_enabled": progress is not None,
        },
    )

    response = frameforge_engine.handle_request({
        "id": "infer-1",
        "command": "predict_crops",
        "arguments": {
            "checkpoint": "/models/best.pt",
            "images": ["/images/crop.jpg"],
            "confidence_threshold": 0.5,
            "iou_threshold": 0.6,
            "class_ids": [1],
            "cancel_file": "/app/inference/cancel/request.cancel",
        },
    }, progress=lambda _event: None)

    assert response["ok"] is True
    assert response["data"] == {
        "checkpoint": "/models/best.pt",
        "images": ["/images/crop.jpg"],
        "confidence": 0.5,
        "iou": 0.6,
        "classes": [1],
        "cancel_file": "/app/inference/cancel/request.cancel",
        "progress_enabled": True,
    }


def test_jsonl_process_returns_one_matching_reply(tmp_path: Path):
    request = {"id": "integration-1", "command": "health"}
    result = subprocess.run(
        [sys.executable, str(ENGINE_ROOT / "frameforge_engine.py")],
        input=json.dumps(request) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )

    replies = [json.loads(line) for line in result.stdout.splitlines()]
    assert replies == [frameforge_engine.handle_request(request)]


def test_jsonl_extraction_streams_progress_before_final_reply(tmp_path: Path):
    video_path = tmp_path / "protocol.avi"
    output_path = tmp_path / "protocol-output"
    create_video(video_path, [distinct_frame(index) for index in range(3)])
    request = {
        "id": "extract-1",
        "command": "extract_frames",
        "arguments": {
            "paths": [str(video_path)],
            "output_dir": str(output_path),
            "options": {
                "interval": 1,
                "interval_unit": "frames",
                "filter_duplicates": False,
                "filter_blurry": False,
                "crop_mode": "letterbox",
                "output_width": 32,
                "output_height": 32,
                "image_format": "jpg",
            },
        },
    }

    result = subprocess.run(
        [sys.executable, str(ENGINE_ROOT / "frameforge_engine.py")],
        input=json.dumps(request) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    replies = [json.loads(line) for line in result.stdout.splitlines()]

    assert replies[0]["id"] == "extract-1"
    assert "event" in replies[0]
    assert replies[-1]["ok"] is True
    assert replies[-1]["data"]["exported_images"] == 3
    assert len(list(output_path.glob("*.jpg"))) == 3
