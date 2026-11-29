"""Tests for media inspection, previews, cropping, thumbnails, and frame extraction."""

import base64
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from frameforge import media
from frameforge.media import (
    _RecentHashes,
    _center_crop,
    _letterbox,
    extract_frames,
    inspect_sources,
    preview_center_crop,
    preview_frame,
    probe_media,
)
from helpers import create_video, distinct_frame


def test_recent_hash_index_matches_threshold_and_evicts_old_values():
    index = _RecentHashes(threshold=2, capacity=2)
    first = 0
    second = 0b11
    third = 1 << 20

    assert index.contains_near(first) is False
    index.add(first)
    assert index.contains_near(second) is True
    index.add(third)
    index.add(1 << 40)

    assert index.contains_near(second) is False
    assert index.contains_near(third) is True
    assert len(index.values) == 2


def test_letterbox_applies_user_selected_rgb_padding_as_bgr():
    source = np.full((48, 64, 3), 80, dtype=np.uint8)

    output = _letterbox(source, 32, 32, (0, 0, 255))

    assert output.shape == (32, 32, 3)
    assert output[0, 0].tolist() == [0, 0, 255]


def test_exact_center_crop_uses_floor_geometry_without_resizing():
    frame = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)

    crop, rect = _center_crop(frame, 5, 3)

    assert rect == {"x": 3, "y": 2, "width": 5, "height": 3}
    assert crop.shape == (3, 5, 3)
    assert np.array_equal(crop, frame[2:5, 3:8])


def test_exact_center_crop_rejects_crop_larger_than_source():
    with pytest.raises(ValueError, match="vượt quá khung nguồn"):
        _center_crop(np.zeros((24, 32, 3), dtype=np.uint8), 33, 24)


def test_exact_center_crop_accepts_one_pixel_custom_dimensions():
    frame = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)

    crop, rect = _center_crop(frame, 1, 1)

    assert rect == {"x": 3, "y": 2, "width": 1, "height": 1}
    assert np.array_equal(crop, frame[2:3, 3:4])


def test_4k_video_keeps_native_crop_pixels_and_rejects_oversized_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class FakeCapture:
        def __init__(self, frame: np.ndarray):
            self.frame = frame

        def isOpened(self) -> bool:
            return True

        def get(self, property_id: int) -> float:
            if property_id == cv2.CAP_PROP_FPS:
                return 30.0
            if property_id == cv2.CAP_PROP_FRAME_COUNT:
                return 1.0
            return 0.0

        def set(self, _property_id: int, _value: float) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return True, self.frame

        def release(self) -> None:
            pass

    video_path = tmp_path / "4k.mp4"
    oversized_path = tmp_path / "oversized.mp4"
    video_path.touch()
    oversized_path.touch()
    current_frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    expected = np.random.default_rng(8).integers(0, 256, (257, 321, 3), dtype=np.uint8)
    x, y = (3840 - 321) // 2, (2160 - 257) // 2
    current_frame[y:y + 257, x:x + 321] = expected
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: FakeCapture(current_frame))

    source = probe_media(str(video_path))
    preview = preview_frame(str(video_path))
    assert (source["width"], source["height"]) == (preview["width"], preview["height"]) == (3840, 2160)
    extraction = extract_frames(
        [str(video_path)], str(tmp_path / "crop"),
        {"crop_mode": "center", "output_width": 321, "output_height": 257, "max_frames": 1},
    )
    assert extraction["exported_images"] == 1
    image = extraction["images"][0]
    assert image["crop_rect"] == {"x": x, "y": y, "width": 321, "height": 257}
    assert Path(image["path"]).suffix == ".png"
    written = cv2.imdecode(np.fromfile(image["path"], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(written, expected)

    # A 4K-width grid tile keeps fine detail and pads only the short axis.
    current_frame = np.broadcast_to(
        ((np.arange(3840) % 2) * 255).astype(np.uint8)[None, :, None], (16, 3840, 3),
    ).copy()
    grid = extract_frames(
        [str(video_path)], str(tmp_path / "grid"),
        {"crop_mode": "grid", "output_width": 3840, "output_height": 32, "max_frames": 1, "filter_blurry": True},
    )
    assert grid["exported_images"] == 1
    written = cv2.imdecode(np.fromfile(grid["images"][0]["path"], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert (written.shape[1], written.shape[0]) == (3840, 32)
    assert np.array_equal(written[8:24], current_frame)
    assert not written[:8].any() and not written[24:].any()

    for height, width in [(2161, 3840), (2160, 3841)]:
        current_frame = np.zeros((height, width, 3), dtype=np.uint8)
        inspection = inspect_sources([str(oversized_path)])
        assert inspection["sources"] == []
        assert "tối đa 4K UHD" in inspection["errors"][0]["message"]

    with pytest.raises(ValueError, match="tối đa 4K UHD"):
        preview_frame(str(oversized_path))
    extraction = extract_frames(
        [str(oversized_path)],
        str(tmp_path / "oversized-output"),
        {"crop_mode": "center", "output_width": 320, "output_height": 320},
    )
    assert extraction["failed_sources"] == 1
    assert "tối đa 4K UHD" in extraction["errors"][0]["message"]


def test_media_inspection_and_preview_read_real_image(tmp_path: Path):
    image_path = tmp_path / "ảnh thử.png"
    image = distinct_frame(2)
    encoded_ok, encoded = cv2.imencode(".png", image)
    assert encoded_ok
    image_path.write_bytes(encoded.tobytes())

    result = inspect_sources([str(image_path)])
    assert result["sources"], result["errors"]
    preview = preview_frame(str(image_path))

    assert result["sources"][0]["name"] == image_path.name
    assert result["sources"][0]["kind"] == "image"
    assert (result["sources"][0]["width"], result["sources"][0]["height"]) == (64, 48)
    assert preview["data_url"].startswith("data:image/jpeg;base64,")
    assert preview["image_fingerprint"] == hashlib.sha256(image_path.read_bytes()).hexdigest()
    assert (preview["width"], preview["height"]) == (64, 48)

    crop_preview = preview_center_crop(str(image_path), 0, 32, 24)
    encoded = crop_preview["data_url"].split(",", 1)[1]
    cropped = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert crop_preview["crop_rect"] == {"x": 16, "y": 12, "width": 32, "height": 24}
    assert (crop_preview["width"], crop_preview["height"]) == (32, 24)
    assert cropped.shape[:2] == (24, 32)


def test_video_sampling_filters_and_output_dimensions(tmp_path: Path):
    video_path = tmp_path / "sample.avi"
    output_path = tmp_path / "output"
    create_video(video_path, [distinct_frame(index) for index in range(8)])

    result = extract_frames(
        [str(video_path)],
        str(output_path),
        {
            "interval": 2,
            "interval_unit": "frames",
            "filter_duplicates": False,
            "filter_blurry": False,
            "crop_mode": "letterbox",
            "output_width": 32,
            "output_height": 32,
            "image_format": "jpg",
            "jpeg_quality": 90,
        },
    )

    assert result["candidate_frames"] == 4
    assert result["exported_images"] == 4
    assert result["files"][0]["thumbnail_data_url"].startswith("data:image/jpeg;base64,")
    assert len(list(output_path.glob("*.jpg"))) == 4
    for file in output_path.glob("*.jpg"):
        image = cv2.imread(str(file))
        assert image.shape[:2] == (32, 32)


def test_exact_center_crop_extraction_records_geometry_and_source_identity(tmp_path: Path):
    video_path = tmp_path / "center.avi"
    output_path = tmp_path / "center-output"
    create_video(video_path, [distinct_frame(2)])

    result = extract_frames(
        [str(video_path)],
        str(output_path),
        {
            "interval": 1,
            "interval_unit": "frames",
            "filter_duplicates": False,
            "filter_blurry": False,
            "crop_mode": "center",
            "output_width": 32,
            "output_height": 24,
            "image_format": "png",
        },
    )

    image = result["files"][0]
    cropped = cv2.imread(image["path"])
    assert cropped.shape[:2] == (24, 32)
    assert image["crop_rect"] == {"x": 16, "y": 12, "width": 32, "height": 24}
    assert len(image["source_id"]) == 64
    assert image["extraction_settings"]["crop_mode"] == "center"
    assert result["candidate_crops"] == result["accepted_crops"] == 1


def test_blur_and_duplicate_filters_measure_extracted_crops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video_path = tmp_path / "filter-crops.avi"
    output_path = tmp_path / "filter-crops-output"
    create_video(video_path, [distinct_frame(index) for index in range(3)])
    measured_shapes = []

    def sharpness(crop: np.ndarray) -> float:
        measured_shapes.append(crop.shape[:2])
        return 1.0

    def scene_signature(crop: np.ndarray) -> np.ndarray:
        measured_shapes.append(crop.shape[:2])
        return np.zeros((32, 32), dtype=np.float32)

    monkeypatch.setattr("frameforge.media._blur_score", sharpness)
    monkeypatch.setattr("frameforge.media.signature", scene_signature)

    result = extract_frames(
        [str(video_path)],
        str(output_path),
        {
            "interval": 1,
            "interval_unit": "frames",
            "filter_duplicates": True,
            "similarity_threshold": 5,
            "filter_blurry": True,
            "blur_threshold": 0,
            "crop_mode": "center",
            "output_width": 32,
            "output_height": 24,
            "image_format": "jpg",
        },
    )

    assert measured_shapes and set(measured_shapes) == {(24, 32)}
    assert result["candidate_frames"] == 3
    assert result["candidate_crops"] == 3
    assert result["duplicate_crops"] == 2
    assert result["exported_images"] == 1


def test_duplicate_and_blur_filters_reject_unusable_frames(tmp_path: Path):
    video_path = tmp_path / "still.avi"
    output_path = tmp_path / "filtered"
    still = np.full((48, 64, 3), 120, dtype=np.uint8)
    create_video(video_path, [still] * 5)

    result = extract_frames(
        [str(video_path)],
        str(output_path),
        {
            "interval": 1,
            "interval_unit": "frames",
            "filter_duplicates": True,
            "similarity_threshold": 5,
            "filter_blurry": True,
            "blur_threshold": 10,
            "crop_mode": "letterbox",
            "output_width": 32,
            "output_height": 32,
            "image_format": "png",
            "jpeg_quality": 90,
        },
    )

    assert result["candidate_frames"] == 5
    assert result["blurry_crops"] == 5
    assert result["exported_images"] == 0


def test_max_frame_count_applies_across_multiple_sources(tmp_path: Path):
    first = tmp_path / "first.avi"
    second = tmp_path / "second.avi"
    output = tmp_path / "limited"
    create_video(first, [distinct_frame(index) for index in range(4)])
    create_video(second, [distinct_frame(index + 4) for index in range(4)])

    result = extract_frames(
        [str(first), str(second)],
        str(output),
        {
            "interval": 1,
            "interval_unit": "frames",
            "max_frames": 3,
            "filter_duplicates": False,
            "filter_blurry": False,
            "crop_mode": "letterbox",
            "output_width": 32,
            "output_height": 32,
            "image_format": "jpg",
        },
    )

    assert result["candidate_frames"] == 3
    assert result["exported_images"] == 3


def test_grid_crop_creates_overlapping_tiles(tmp_path: Path):
    video_path = tmp_path / "grid.avi"
    output_path = tmp_path / "tiles"
    create_video(video_path, [distinct_frame(3)])

    result = extract_frames(
        [str(video_path)],
        str(output_path),
        {
            "interval": 1,
            "interval_unit": "frames",
            "crop_mode": "grid",
            "overlap_x": 0.5,
            "overlap_y": 0.5,
            "output_width": 32,
            "output_height": 32,
            "image_format": "jpg",
            "jpeg_quality": 90,
        },
    )

    assert result["exported_images"] == 6
    assert len(list(output_path.glob("*.jpg"))) == 6


def test_extraction_returns_every_written_image_beyond_gallery_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video_path = tmp_path / "many.avi"
    output_path = tmp_path / "many"
    create_video(video_path, [distinct_frame(index) for index in range(6)])
    monkeypatch.setattr(media, "MAX_GALLERY_FILES", 2)
    options = {
        "interval": 1,
        "interval_unit": "frames",
        "filter_duplicates": False,
        "filter_blurry": False,
        "crop_mode": "center",
        "output_width": 32,
        "output_height": 24,
        "image_format": "png",
        "existing_file_behavior": "overwrite",
    }

    first = extract_frames([str(video_path)], str(output_path), options)
    second = extract_frames([str(video_path)], str(output_path), options)

    assert first["exported_images"] == 6
    assert len(first["files"]) == 2 and first["file_list_truncated"] is True
    assert len(first["images"]) == 6
    assert len({image["path"] for image in first["images"]}) == 6
    assert all("thumbnail_data_url" not in image for image in first["images"])
    assert all(image["overwritten"] is False for image in first["images"])
    assert first["extraction_settings"]["crop_mode"] == "center"
    assert all(image["overwritten"] is True for image in second["images"])


def test_image_thumbnails_returns_small_jpegs_and_none_for_unreadable(tmp_path: Path):
    image_path = tmp_path / "crop.png"
    assert cv2.imwrite(str(image_path), np.full((400, 300, 3), 80, dtype=np.uint8))
    missing = tmp_path / "missing.jpg"

    result = media.image_thumbnails([str(image_path), str(missing)])

    thumbnail = result["thumbnails"][str(image_path)]
    assert thumbnail.startswith("data:image/jpeg;base64,")
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(thumbnail.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) == 180
    assert result["thumbnails"][str(missing)] is None
    with pytest.raises(ValueError):
        media.image_thumbnails([])


def test_extract_frames_progress_reports_frame_range_for_video(tmp_path: Path):
    video = tmp_path / "progress.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    assert writer.isOpened()
    try:
        for index in range(30):
            frame = np.full((120, 160, 3), (index * 7) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    events = []
    media.extract_frames(
        [str(video)],
        str(tmp_path / "out"),
        {
            "interval": 1,
            "interval_unit": "frames",
            "start_seconds": 0.5,
            "end_seconds": 2.5,
            "crop_mode": "center",
            "output_width": 64,
            "output_height": 64,
            "filter_duplicates": False,
            "filter_blurry": False,
        },
        progress=events.append,
    )

    assert len(events) >= 2
    assert events[0]["source_index"] == 1
    assert events[0]["source_total"] == 1
    assert events[0]["frame_start"] == 5
    assert events[0]["frame_end"] == 25
    assert events[0]["frame_index"] == 5
    mid_events = [event for event in events if event["frame_index"] > 5]
    assert mid_events
    assert all(event["frame_start"] == 5 and event["frame_end"] == 25 for event in mid_events)
    assert events[-1]["frame_index"] == -1
