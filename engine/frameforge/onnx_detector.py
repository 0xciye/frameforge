"""Run Ultralytics YOLO detection models exported to ONNX with onnxruntime, without PyTorch.

Supports both export layouts Ultralytics produces for detection:
- end2end (YOLO26, ``end2end: True`` in the metadata): output ``[1, N, 6]`` = x1, y1, x2, y2, score, class,
  already de-duplicated by the model;
- raw (YOLOv8/YOLO11): output ``[1, 4 + classes, anchors]`` = cx, cy, w, h, class scores, which needs NMS.

Pre-processing matches Ultralytics' ``LetterBox`` for fixed-shape exports: keep the aspect ratio, resize with
bilinear filtering, pad evenly with gray 114, RGB, 0–1 float, CHW.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from frameforge.media import _read_image

MAX_INPUT_SIDE = 2048
_DESCRIPTION_MODEL = re.compile(r"^Ultralytics\s+(\S+)\s+model", re.IGNORECASE)


def _ort():
    try:
        import onnxruntime
    except ImportError as error:
        raise RuntimeError("Inference cần onnxruntime trong Python engine.") from error
    return onnxruntime


def available_providers() -> List[str]:
    try:
        return list(_ort().get_available_providers())
    except RuntimeError:
        return []


GPU_PROVIDER = "DmlExecutionProvider"
GPU_DEVICE = "directml"
NO_GPU_MESSAGE = (
    "Auto label chỉ chạy trên GPU qua DirectML (DirectX 12) nhưng không tìm thấy GPU này. "
    "Kiểm tra driver card đồ họa rồi mở lại FrameForge."
)


def gpu_available() -> bool:
    return GPU_PROVIDER in available_providers()


def _literal(value: Optional[str]) -> Any:
    if value is None:
        return None
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return value


def _class_names(value: Any) -> List[str]:
    if isinstance(value, dict):
        try:
            indexed = {int(key): name for key, name in value.items()}
        except (TypeError, ValueError) as error:
            raise ValueError("Tên class trong model phải dùng ID số nguyên liên tục từ 0.") from error
        if sorted(indexed) != list(range(len(indexed))):
            raise ValueError("ID class trong model phải liên tục từ 0.")
        names = [indexed[index] for index in range(len(indexed))]
    elif isinstance(value, (list, tuple)):
        names = list(value)
    else:
        raise ValueError("Model ONNX thiếu metadata names (hãy xuất model bằng Ultralytics).")
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Danh sách names trong model phải có ít nhất một tên class hợp lệ.")
    normalized = [name.strip() for name in names]
    if len({name.casefold() for name in normalized}) != len(normalized):
        raise ValueError("Tên class trong model bị trùng nhau.")
    return normalized


@dataclass
class ModelInfo:
    class_names: List[str]
    input_name: str
    input_height: int
    input_width: int
    input_float16: bool
    end2end: bool
    output_shape: List[Any]
    architecture: str
    model_label: str
    ultralytics_version: Optional[str]

    def as_record(self) -> Dict[str, Any]:
        return {
            "class_names": self.class_names,
            "input_height": self.input_height,
            "input_width": self.input_width,
            "end2end": self.end2end,
            "architecture": self.architecture,
            "model": self.model_label,
            "exporter_version": self.ultralytics_version,
        }


def _session(path: Path):
    """Open the model on the GPU only: DirectML, with onnxruntime's silent CPU fallback switched off."""
    if not gpu_available():
        raise ValueError(NO_GPU_MESSAGE)
    ort = _ort()
    options = ort.SessionOptions()
    options.log_severity_level = 3
    # DirectML needs sequential execution without memory patterns.
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # Fail instead of running any node of the graph on the CPU.
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    try:
        return ort.InferenceSession(str(path), sess_options=options, providers=[GPU_PROVIDER])
    except Exception as error:
        if "fallback to CPU EP has been explicitly disabled" in str(error):
            # Typically YOLO26 exported with end2end=True: its built-in post-processing has nodes DirectML lacks.
            raise ValueError(
                "Model có phần không chạy được trên GPU (DirectML) và FrameForge không chạy model bằng CPU. "
                "Hãy xuất lại ONNX không dùng end2end (Ultralytics `end2end=False`), ví dụ `best_320.onnx` "
                "thay cho `best_320_end2end.onnx`."
            ) from error
        raise ValueError("GPU (DirectML) không chạy được model ONNX này: {0}".format(error)) from error


def inspect_model(path: Path, session: Any = None) -> ModelInfo:
    """Validate an Ultralytics detection export and read its classes, input size and output layout."""
    if session is None:
        try:
            session = _session(path)
        except ValueError:
            raise
        except Exception as error:
            raise ValueError("Không nạp được model ONNX: {0}".format(error)) from error
    metadata = dict(session.get_modelmeta().custom_metadata_map or {})
    task = _literal(metadata.get("task"))
    if task != "detect":
        raise ValueError("Chỉ hỗ trợ model ONNX object detection xuất từ Ultralytics (task = detect).")
    names = _class_names(_literal(metadata.get("names")))

    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError("Model ONNX phải có đúng một đầu vào ảnh.")
    shape = list(inputs[0].shape)
    if len(shape) != 4 or not all(isinstance(value, int) for value in shape[1:]):
        raise ValueError("Đầu vào model phải có kích thước cố định [1, 3, H, W]; xuất lại với dynamic=False.")
    if isinstance(shape[0], int) and shape[0] != 1:
        raise ValueError("Model ONNX phải nhận batch 1.")
    _, channels, height, width = shape
    if channels != 3 or not (32 <= height <= MAX_INPUT_SIDE and 32 <= width <= MAX_INPUT_SIDE):
        raise ValueError("Đầu vào model phải là ảnh 3 kênh, cạnh 32–2048 px.")
    if inputs[0].type not in ("tensor(float)", "tensor(float16)"):
        raise ValueError("Đầu vào model phải là float32 hoặc float16.")

    outputs = session.get_outputs()
    if not outputs:
        raise ValueError("Model ONNX không có đầu ra.")
    output_shape = list(outputs[0].shape)
    end2end = _literal(metadata.get("end2end")) is True
    if len(output_shape) != 3:
        raise ValueError("Đầu ra model không phải dạng detection của Ultralytics.")
    if end2end:
        if output_shape[2] != 6:
            raise ValueError("Đầu ra end2end phải có dạng [1, N, 6].")
    elif isinstance(output_shape[1], int) and output_shape[1] != 4 + len(names):
        raise ValueError("Đầu ra model có {0} kênh, không khớp 4 + {1} class.".format(output_shape[1], len(names)))

    match = _DESCRIPTION_MODEL.match(str(metadata.get("description", "")))
    architecture = (match.group(1) if match else "onnx").casefold()
    if architecture.startswith("yolov"):
        label = "YOLOv" + architecture[5:]
    elif architecture.startswith("yolo"):
        label = "YOLO" + architecture[4:]
    else:
        label = architecture.upper()
    return ModelInfo(
        class_names=names,
        input_name=inputs[0].name,
        input_height=height,
        input_width=width,
        input_float16=inputs[0].type == "tensor(float16)",
        end2end=end2end,
        output_shape=output_shape,
        architecture=architecture,
        model_label=label,
        ultralytics_version=metadata.get("version"),
    )


def letterbox(image: np.ndarray, height: int, width: int) -> tuple[np.ndarray, float, float, float]:
    """Return the padded network input (HWC, BGR) plus the scale and left/top padding used."""
    source_height, source_width = image.shape[:2]
    ratio = min(height / source_height, width / source_width)
    resized_width, resized_height = int(round(source_width * ratio)), int(round(source_height * ratio))
    pad_x, pad_y = (width - resized_width) / 2, (height - resized_height) / 2
    if (resized_width, resized_height) != (source_width, source_height):
        image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
    padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, ratio, float(left), float(top)


def _nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, confidence: float, iou: float, max_det: int) -> np.ndarray:
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    xywh = np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], axis=1)
    keep = cv2.dnn.NMSBoxesBatched(
        xywh.astype(np.float32).tolist(), scores.astype(np.float32).tolist(), classes.astype(np.int32).tolist(),
        float(confidence), float(iou),
    )
    keep = np.asarray(keep, dtype=np.int64).reshape(-1)
    return keep[np.argsort(-scores[keep], kind="stable")][:max_det]


class OnnxDetector:
    """A loaded model. ``predict`` mirrors the parts of Ultralytics' API FrameForge uses."""

    def __init__(self, path: Path):
        self.session = _session(path)
        self.providers = list(self.session.get_providers())
        self.device = GPU_DEVICE
        self.info = inspect_model(path, self.session)
        self.names = {index: name for index, name in enumerate(self.info.class_names)}
        self.output_name = self.session.get_outputs()[0].name

    def _infer(self, image: np.ndarray) -> np.ndarray:
        padded, _, _, _ = letterbox(image, self.info.input_height, self.info.input_width)
        tensor = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(tensor, dtype=np.float16 if self.info.input_float16 else np.float32) / 255.0
        output = self.session.run([self.output_name], {self.info.input_name: tensor.astype(tensor.dtype, copy=False)})[0]
        return np.asarray(output, dtype=np.float32)

    def detect(self, image: np.ndarray, confidence: float, iou: float, classes: Optional[Sequence[int]], max_det: int):
        """Return pixel-space ``xyxy``, ``scores`` and ``classes`` for one BGR image."""
        output = self._infer(image)[0]
        if self.info.end2end:
            boxes, scores, class_ids = output[:, :4], output[:, 4], output[:, 5]
            keep = scores >= confidence
            boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
            order = np.argsort(-scores, kind="stable")[:max_det]
            boxes, scores, class_ids = boxes[order], scores[order], class_ids[order]
        else:
            predictions = output.T  # anchors × (4 + classes)
            class_scores = predictions[:, 4:]
            class_ids = class_scores.argmax(axis=1)
            scores = class_scores[np.arange(len(class_scores)), class_ids]
            keep = scores >= confidence
            predictions, scores, class_ids = predictions[keep], scores[keep], class_ids[keep]
            centre, size = predictions[:, :2], predictions[:, 2:4]
            boxes = np.concatenate([centre - size / 2, centre + size / 2], axis=1)
            if classes is not None:
                selected = np.isin(class_ids, list(classes))
                boxes, scores, class_ids = boxes[selected], scores[selected], class_ids[selected]
            keep_index = _nms(boxes, scores, class_ids, confidence, iou, max_det)
            boxes, scores, class_ids = boxes[keep_index], scores[keep_index], class_ids[keep_index]
        if classes is not None and len(class_ids):
            selected = np.isin(class_ids.astype(np.int64), list(classes))
            boxes, scores, class_ids = boxes[selected], scores[selected], class_ids[selected]

        source_height, source_width = image.shape[:2]
        ratio = min(self.info.input_height / source_height, self.info.input_width / source_width)
        left, top = self._padding(source_height, source_width)
        boxes = boxes.astype(np.float64).copy()
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / ratio).clip(0, source_width)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / ratio).clip(0, source_height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        return boxes[valid], scores[valid].astype(np.float64), class_ids[valid].astype(np.float64)

    def _padding(self, source_height: int, source_width: int) -> tuple[float, float]:
        ratio = min(self.info.input_height / source_height, self.info.input_width / source_width)
        resized_width, resized_height = int(round(source_width * ratio)), int(round(source_height * ratio))
        pad_x = (self.info.input_width - resized_width) / 2
        pad_y = (self.info.input_height - resized_height) / 2
        return float(int(round(pad_x - 0.1))), float(int(round(pad_y - 0.1)))

    def predict(self, source: Sequence[str], conf: float, iou: float, classes: Optional[Sequence[int]] = None,
                max_det: int = 300, **_ignored: Any) -> List[SimpleNamespace]:
        results = []
        for value in source:
            image = _read_image(Path(value), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Không đọc được ảnh inference: {0}".format(Path(value).name))
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            xyxy, scores, class_ids = self.detect(image, conf, iou, classes, max_det)
            results.append(SimpleNamespace(
                orig_shape=image.shape[:2],
                boxes=SimpleNamespace(xyxy=xyxy, conf=scores, cls=class_ids),
            ))
        return results
