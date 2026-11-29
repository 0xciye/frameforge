"""Tiny Ultralytics-style ONNX detection models with fixed outputs, for testing without real weights."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def write_model(
    path: Path,
    output: Sequence[Sequence[Sequence[float]]],
    *,
    input_size: int = 64,
    names: Optional[Dict[int, str]] = None,
    task: Optional[str] = "detect",
    end2end: bool = True,
    description: str = "Ultralytics yolo26n model trained on fixture.yaml",
) -> Path:
    """Write a model whose output is the constant ``output`` whatever image it receives.

    ``output`` is ``[1, N, 6]`` (x1, y1, x2, y2, score, class in letterboxed input pixels) for an end2end
    export, or ``[1, 4 + classes, anchors]`` (cx, cy, w, h, scores) for a raw export.
    """
    values = np.asarray(output, dtype=np.float32)
    image = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, input_size, input_size])
    result = helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(values.shape))
    # Multiply the input mean by zero and add it, so the output depends on the input like a real graph.
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=0),
        helper.make_node("Mul", ["mean", "zero"], ["nothing"]),
        helper.make_node("Add", ["constant", "nothing"], ["output0"]),
    ]
    initializers = [
        numpy_helper.from_array(values, "constant"),
        numpy_helper.from_array(np.zeros((1,), dtype=np.float32), "zero"),
    ]
    graph = helper.make_graph(nodes, "fixture", [image], [result], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    metadata = {
        "description": description,
        "author": "Ultralytics",
        "version": "8.4.9",
        "stride": "32",
        "batch": "1",
        "imgsz": str([input_size, input_size]),
        "end2end": str(end2end),
    }
    if task is not None:
        metadata["task"] = task
    if names is not None:
        metadata["names"] = str(names)
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path
