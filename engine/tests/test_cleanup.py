from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from frameforge.cleanup import find_similar_images
from frameforge.media import extract_frames
from frameforge.project import save_project
from frameforge_engine import handle_request


def scene(shift: int, blur: bool = False) -> np.ndarray:
    """A textured scene; ``shift`` moves one small object a few pixels, a large shift changes the scene."""
    frame = np.zeros((96, 128, 3), dtype=np.uint8)
    frame[:] = np.linspace(40, 200, 128, dtype=np.uint8)[None, :, None]
    if shift >= 20:
        frame = frame[:, ::-1].copy()
        cv2.circle(frame, (90, 60), 25, (20, 220, 60), -1)
    for x in range(0, 128, 16):
        cv2.line(frame, (x, 0), (x, 95), (230, 230, 230), 1)
    cv2.rectangle(frame, (20 + shift % 20, 30), (36 + shift % 20, 46), (255, 255, 255), -1)
    if blur:
        frame = cv2.GaussianBlur(frame, (7, 7), 2)
    return frame


def make_project(tmp_path: Path, frames: list[np.ndarray], labelled: set[int] = frozenset()) -> tuple[Path, list[Path]]:
    paths = []
    images = []
    for index, frame in enumerate(frames):
        path = tmp_path / "frame_{0:03d}.png".format(index)
        assert cv2.imwrite(str(path), frame)
        paths.append(path)
        images.append({
            "path": str(path), "source_path": str(tmp_path / "video.mp4"), "source_id": "video",
            "frame_index": index, "timestamp_seconds": index / 10, "width": 128, "height": 96,
            "status": "reviewed" if index in labelled else "ready",
            "annotations": [{
                "id": "box-{0}".format(index), "class_id": 0,
                "x_min": 1, "y_min": 1, "x_max": 10, "y_max": 10, "review_status": "reviewed",
            }] if index in labelled else [],
        })
    project = tmp_path / "cleanup.ffproj"
    save_project(str(project), {
        "id": "cleanup", "name": "Cleanup", "sources": [], "settings": {},
        "class_names": ["object"], "images": images,
    })
    return project, paths


def test_a_run_of_near_identical_images_keeps_only_the_sharpest(tmp_path: Path):
    frames = [scene(0), scene(1), scene(2), scene(3), scene(40), scene(41)]
    project, paths = make_project(tmp_path, frames)

    result = find_similar_images(str(project), True, 5, False, 0)

    assert len(result["groups"]) == 2
    first, second = result["groups"]
    assert [member["path"] for member in first["members"]] == [str(path) for path in paths[:4]]
    assert sum(member["keep"] for member in first["members"]) == 1
    assert sum(member["keep"] for member in second["members"]) == 1
    assert result["duplicate_removable_count"] == 4


def test_labelled_images_are_never_proposed_for_removal(tmp_path: Path):
    project, paths = make_project(tmp_path, [scene(0), scene(1), scene(2)], labelled={0, 2})

    result = find_similar_images(str(project), True, 5, False, 0)

    members = result["groups"][0]["members"]
    kept = {member["path"] for member in members if member["keep"]}
    assert kept == {str(paths[0]), str(paths[2])}
    assert result["duplicate_removable_count"] == 1


def test_blurry_images_are_listed_separately(tmp_path: Path):
    project, paths = make_project(tmp_path, [scene(0), scene(40, blur=True)])

    result = find_similar_images(str(project), True, 5, True, 200)

    assert [item["path"] for item in result["blurry"]] == [str(paths[1])]
    assert result["groups"] == []


def test_cleanup_needs_at_least_one_filter(tmp_path: Path):
    project, _ = make_project(tmp_path, [scene(0)])
    with pytest.raises(ValueError):
        find_similar_images(str(project), False, 5, False, 60)


def test_engine_reports_cleanup_progress(tmp_path: Path):
    project, _ = make_project(tmp_path, [scene(0), scene(1)])
    events = []
    response = handle_request(
        {"id": "scan", "command": "find_similar_images", "arguments": {"path": str(project), "filter_blurry": False}},
        events.append,
    )
    assert response["ok"] is True
    assert response["data"]["duplicate_removable_count"] == 1
    assert events[-1]["processed"] == 2


def test_extraction_writes_the_sharpest_crop_of_each_similar_run(tmp_path: Path):
    video = tmp_path / "run.avi"
    frames = [scene(0, blur=True), scene(1), scene(2, blur=True), scene(40), scene(41, blur=True)]
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (128, 96))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()

    result = extract_frames([str(video)], str(tmp_path / "out"), {
        "interval": 1, "interval_unit": "frames", "filter_duplicates": True, "similarity_threshold": 8,
        "filter_blurry": False, "crop_mode": "center", "output_width": 128, "output_height": 96,
        "image_format": "png",
    })

    assert result["exported_images"] == 2
    assert result["duplicate_crops"] == 3
    assert [image["frame_index"] for image in result["images"]] == [1, 3]


def test_engine_pipe_reads_utf8_whatever_the_windows_code_page(tmp_path: Path):
    import json
    import os
    import subprocess
    import sys

    engine = Path(__file__).resolve().parents[1] / "frameforge_engine.py"
    project = tmp_path / "dự án.ffproj"
    name = "Dự án lọc ảnh"
    requests = [
        {"id": "1", "command": "create_project", "arguments": {"path": str(project), "name": name}},
        {"id": "2", "command": "load_project", "arguments": {"path": str(project)}},
    ]
    environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONIOENCODING", "PYTHONUTF8"}}
    environment["PYTHONUTF8"] = "0"
    completed = subprocess.run(
        [sys.executable, str(engine)],
        input="".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests).encode("utf-8"),
        capture_output=True, env=environment, timeout=60, check=True,
    )
    responses = [json.loads(line) for line in completed.stdout.decode("utf-8").splitlines()]
    assert responses[1]["ok"] is True, responses
    assert responses[1]["data"]["name"] == name


def test_a_still_image_never_joins_the_group_of_the_next_video(tmp_path: Path):
    still = tmp_path / "a_still.png"
    assert cv2.imwrite(str(still), scene(0))
    video = tmp_path / "b_video.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (128, 96))
    assert writer.isOpened()
    writer.write(scene(0))
    writer.release()

    result = extract_frames([str(still), str(video)], str(tmp_path / "out"), {
        "interval": 1, "interval_unit": "frames", "filter_duplicates": True, "similarity_threshold": 30,
        "filter_blurry": False, "crop_mode": "center", "output_width": 128, "output_height": 96,
        "image_format": "png",
    })

    assert result["exported_images"] == 2
    assert result["duplicate_crops"] == 0
