"""Build and smoke-test the self-contained FrameForge Python engine (Windows, onnxruntime, no PyTorch)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PyInstaller.__main__ import run


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
DIST = ENGINE / "dist"
BUILD = ENGINE / "build" / "pyinstaller"
APP_NAME = "frameforge-engine"

# The engine needs OpenCV, numpy, Pillow, PyYAML and onnxruntime. Keep anything else out even if a
# developer's .venv still has it installed (PyTorch and Ultralytics from older builds, test-only onnx).
EXCLUDED_MODULES = (
    "torch",
    "torchvision",
    "ultralytics",
    "onnx",
    "matplotlib",
    "polars",
    "pandas",
    "scipy",
    "sympy",
    "tkinter",
    "_tkinter",
    "IPython",
    "pytest",
)

# Inside `_internal/`: unused by FrameForge at run time.
PRUNED_DIRECTORIES = (
    "cv2/data",  # Haar cascades
    # onnxruntime's Python tooling (model conversion, quantization, ONNX backend API); an
    # InferenceSession never imports it.
    "onnxruntime/transformers",
    "onnxruntime/quantization",
    "onnxruntime/tools",
    "onnxruntime/datasets",
    "onnxruntime/backend",
)
PRUNED_FILE_PATTERNS = ("*.lib", "*.pdb")  # import libraries and debug symbols


def smoke_request(binary: Path, command: str, app_data: Path, arguments: dict | None = None) -> dict:
    request = {"id": command, "command": command, "arguments": arguments or {}}
    result = subprocess.run(
        [str(binary)],
        input=json.dumps(request, ensure_ascii=False) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=600,
        env={**os.environ, "FRAMEFORGE_APP_DATA": str(app_data)},
    )
    if result.returncode != 0:
        raise RuntimeError(f"Engine smoke test {command} failed: {result.stderr[-4000:]}")
    responses = []
    for line in result.stdout.splitlines():
        try:
            responses.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    # Progress events share the request id; the final response is the one without an "event".
    response = next((item for item in responses if item.get("id") == command and "event" not in item), None)
    if not response or response.get("ok") is not True:
        raise RuntimeError(f"Engine smoke test {command} returned no valid response: {result.stdout[-4000:]}\n{result.stderr[-4000:]}")
    return response["data"]


def build_engine() -> Path:
    output = DIST / APP_NAME
    if output.exists():
        shutil.rmtree(output)
    BUILD.mkdir(parents=True, exist_ok=True)

    run([
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name", APP_NAME,
        "--paths", str(ENGINE),
        "--distpath", str(DIST),
        "--workpath", str(BUILD),
        "--specpath", str(BUILD),
        "--collect-all", "cv2",
        "--collect-all", "onnxruntime",
        *[argument for module in EXCLUDED_MODULES for argument in ("--exclude-module", module)],
        str(ENGINE / "frameforge_engine.py"),
    ])

    binary = (output / APP_NAME).with_suffix(".exe")
    if not binary.is_file():
        raise RuntimeError(f"PyInstaller did not produce the engine executable: {binary}")

    prune_runtime(output)
    return binary


def _size_mb(path: Path) -> float:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) / 2**20


def prune_runtime(output: Path) -> None:
    """Delete files the engine never loads at run time."""
    before = _size_mb(output)
    internal = output / "_internal"
    for relative in PRUNED_DIRECTORIES:
        target = internal / relative
        if target.is_dir():
            shutil.rmtree(target)
    for pattern in PRUNED_FILE_PATTERNS:
        for item in internal.rglob(pattern):
            if item.is_file():
                item.unlink()
    print(f"Packaged engine: {before:.0f} MB -> {_size_mb(output):.0f} MB after pruning")


def smoke_engine(binary: Path, allow_no_gpu: bool = False) -> None:
    if not binary.is_file():
        raise RuntimeError(f"Packaged engine executable is missing: {binary}")
    with tempfile.TemporaryDirectory(prefix="frameforge-engine-smoke-") as temporary:
        app_data = Path(temporary) / "app-data"
        health = smoke_request(binary, "health", app_data)
        if health.get("status") != "ok":
            raise RuntimeError("Packaged engine health check did not return status=ok.")
        capabilities = smoke_request(binary, "inference_capabilities", app_data)
        providers = capabilities.get("providers", [])
        if allow_no_gpu and providers and "DmlExecutionProvider" not in providers:
            # CI runners have no GPU; auto label is GPU-only, so only the runtime itself can be checked there.
            print(f"Packaged engine passed health; no DirectML GPU on this machine, inference not run: {binary}")
            return
        if capabilities.get("available") is not True:
            raise RuntimeError(
                f"Packaged GPU inference runtime is unavailable: {capabilities.get('gpu_error') or capabilities.get('missing_packages')}"
            )
        device = smoke_inference(binary, Path(temporary), app_data)
        if device != "directml":
            raise RuntimeError(f"Packaged engine ran inference on {device}, not on the DirectML GPU.")
        print(f"Packaged engine passed health, import and inference checks: {binary}")
        print(
            f"onnxruntime {capabilities.get('onnxruntime_version')}, providers {capabilities.get('providers')}, "
            f"smoke inference ran on {device}."
        )


def smoke_inference(binary: Path, workdir: Path, app_data: Path) -> str:
    """Import a fixed-output detection model and check one prediction through the packaged engine.

    The model always returns one box at [10, 18, 30, 38] in its 64×64 input, which is [5, 5, 15, 15] in a
    32×24 image: a wrong letterbox, layout or class mapping in the bundle fails the check."""
    import cv2
    import numpy as np

    sys.path.insert(0, str(ENGINE / "tests"))
    from onnx_fixtures import write_model

    model = write_model(workdir / "smoke.onnx", [[[10, 18, 30, 38, 0.9, 1]]], names={0: "head", 1: "body"})
    image = workdir / "smoke.png"
    if not cv2.imwrite(str(image), np.full((24, 32, 3), 80, dtype=np.uint8)):
        raise RuntimeError("Could not write the inference smoke image.")
    imported = smoke_request(binary, "import_yolo_checkpoint", app_data, {"path": str(model), "trust_source": True})
    registered = imported.get("checkpoint_path")
    if not registered:
        raise RuntimeError(f"Packaged engine did not register the smoke model: {imported}")
    predicted = smoke_request(binary, "predict_crops", app_data, {"checkpoint": registered, "images": [str(image)]})
    boxes = [item["bbox_xyxy"] for item in predicted["results"][0]["predictions"]]
    if len(boxes) != 1 or any(abs(value - expected) > 1e-3 for value, expected in zip(boxes[0], [5, 5, 15, 15])):
        raise RuntimeError(f"Packaged engine returned unexpected boxes: {predicted}")
    return str(predicted.get("device_actual"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only", type=Path)
    parser.add_argument("--allow-no-gpu", action="store_true", help="CI without a GPU: check the runtime, skip inference")
    args = parser.parse_args()
    # CI sets FRAMEFORGE_ALLOW_NO_GPU because `pnpm build:portable` builds the engine without passing flags.
    allow_no_gpu = args.allow_no_gpu or os.environ.get("FRAMEFORGE_ALLOW_NO_GPU") == "1"
    if args.smoke_only:
        smoke_engine(args.smoke_only, allow_no_gpu)
        return 0
    smoke_engine(build_engine(), allow_no_gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
