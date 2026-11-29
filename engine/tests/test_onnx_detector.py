import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ENGINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from frameforge import onnx_detector
from frameforge.onnx_detector import OnnxDetector, letterbox
from onnx_fixtures import write_model

NAMES = {0: "head", 1: "body"}


pytestmark = pytest.mark.skipif(not onnx_detector.gpu_available(), reason="cần GPU DirectML")


def image_file(tmp_path: Path, width: int, height: int) -> Path:
    path = tmp_path / "crop.png"
    assert cv2.imwrite(str(path), np.full((height, width, 3), 80, dtype=np.uint8))
    return path


def test_letterbox_matches_ultralytics_padding():
    padded, ratio, left, top = letterbox(np.zeros((24, 32, 3), dtype=np.uint8), 64, 64)
    assert padded.shape == (64, 64, 3)
    assert (ratio, left, top) == (2.0, 0.0, 8.0)
    assert padded[0, 0].tolist() == [114, 114, 114]  # gray padding band on top
    assert padded[8, 0].tolist() == [0, 0, 0]  # image starts right after it


def test_end2end_boxes_map_back_to_source_pixels(tmp_path: Path):
    # 32×24 image -> scale 2, 8 px of padding above: letterboxed [10, 18, 30, 38] is [5, 5, 15, 15] in the crop.
    model = write_model(tmp_path / "m.onnx", [[
        [10, 18, 30, 38, 0.9, 1],
        [2, 10, 12, 20, 0.2, 0],  # below the confidence threshold
    ]], names=NAMES)
    detector = OnnxDetector(model)

    [result] = detector.predict([str(image_file(tmp_path, 32, 24))], conf=0.35, iou=0.7)

    assert result.orig_shape == (24, 32)
    assert np.allclose(result.boxes.xyxy, [[5.0, 5.0, 15.0, 15.0]])
    assert result.boxes.conf.tolist() == pytest.approx([0.9])
    assert result.boxes.cls.tolist() == [1.0]
    assert detector.device == "directml"


def test_end2end_class_filter_and_boxes_clipped_to_the_image(tmp_path: Path):
    model = write_model(tmp_path / "m.onnx", [[
        [10, 18, 30, 38, 0.9, 1],
        [-20, 4, 20, 30, 0.8, 0],  # starts left of the image: clipped to x = 0
        [10, 0, 30, 6, 0.7, 0],  # entirely in the top padding band: dropped
    ]], names=NAMES)
    detector = OnnxDetector(model)
    image = str(image_file(tmp_path, 32, 24))

    [everything] = detector.predict([image], conf=0.35, iou=0.7)
    [heads] = detector.predict([image], conf=0.35, iou=0.7, classes=[0])

    assert np.allclose(everything.boxes.xyxy, [[5, 5, 15, 15], [0, 0, 10, 11]])
    assert heads.boxes.cls.tolist() == [0.0]


def test_raw_output_runs_nms_per_class(tmp_path: Path):
    # Anchors as columns: cx, cy, w, h, score(head), score(body). Two overlapping heads and one body on top.
    anchors = np.array([
        [20, 32, 10, 10, 0.9, 0.0],
        [21, 32, 10, 10, 0.8, 0.0],  # same head, lower score: removed by NMS
        [20, 32, 10, 10, 0.0, 0.6],  # body at the same place: other class, kept
        [50, 32, 10, 10, 0.1, 0.0],  # below threshold
    ], dtype=np.float32).T[None]
    model = write_model(tmp_path / "raw.onnx", anchors.tolist(), names=NAMES, end2end=False,
                        description="Ultralytics YOLO11n model trained on x.yaml")
    detector = OnnxDetector(model)

    [result] = detector.predict([str(image_file(tmp_path, 64, 64))], conf=0.35, iou=0.7)

    assert result.boxes.cls.tolist() == [0.0, 1.0]
    assert result.boxes.conf.tolist() == pytest.approx([0.9, 0.6])
    assert np.allclose(result.boxes.xyxy, [[15, 27, 25, 37], [15, 27, 25, 37]])


def test_detector_runs_only_on_directml(tmp_path: Path):
    model = write_model(tmp_path / "m.onnx", [[[10, 18, 30, 38, 0.9, 1]]], names=NAMES)
    detector = OnnxDetector(model)
    assert detector.device == "directml"
    assert detector.providers[0] == "DmlExecutionProvider"
    assert detector.session.get_session_options().get_session_config_entry("session.disable_cpu_ep_fallback") == "1"


def test_detector_refuses_to_run_without_a_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = write_model(tmp_path / "m.onnx", [[[10, 18, 30, 38, 0.9, 1]]], names=NAMES)
    monkeypatch.setattr(onnx_detector, "available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(ValueError, match="chỉ chạy trên GPU"):
        OnnxDetector(model)


def test_inspect_rejects_dynamic_input_shapes(tmp_path: Path):
    import onnx

    path = write_model(tmp_path / "dyn.onnx", [[[10, 18, 30, 38, 0.9, 0]]], names=NAMES)
    model = onnx.load(str(path))
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_param = "height"
    onnx.save(model, str(path))

    with pytest.raises(ValueError, match="kích thước cố định"):
        onnx_detector.inspect_model(path)


def test_model_needing_cpu_nodes_is_rejected_with_export_advice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = write_model(tmp_path / "m.onnx", [[[10, 18, 30, 38, 0.9, 1]]], names=NAMES)
    ort = onnx_detector._ort()

    def refuse(*_args, **_kwargs):
        # The message onnxruntime gives for YOLO26 end2end exports on DirectML with CPU fallback disabled.
        raise RuntimeError("This session contains graph nodes that are assigned to the default CPU EP, "
                           "but fallback to CPU EP has been explicitly disabled by the user.")

    monkeypatch.setattr(ort, "InferenceSession", refuse)
    with pytest.raises(ValueError, match="end2end"):
        OnnxDetector(model)
