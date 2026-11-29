"""Trusted import and registry of Ultralytics YOLO detection models exported to ONNX."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MAX_IMPORTED_CHECKPOINT_BYTES = 2 * 1024 * 1024 * 1024
MODEL_SUFFIX = ".onnx"
MODEL_FORMAT = "onnx"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_app_data_dir() -> Path:
    configured = os.environ.get("FRAMEFORGE_APP_DATA")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "com.frameforge.desktop"


def _model_root() -> Path:
    # Kept at the historical "training" location so previously imported models stay registered.
    root = _default_app_data_dir() / "training"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _registry_connection() -> sqlite3.Connection:
    path = _model_root() / "registry.sqlite3"
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT NOT NULL,
            image_size INTEGER NOT NULL,
            checkpoint_path TEXT,
            checkpoint_sha256 TEXT,
            record_json TEXT NOT NULL
        )
        """
    )
    return connection


def _persist_run(record: Dict[str, Any]) -> None:
    connection = _registry_connection()
    try:
        now = _now()
        connection.execute(
            """
            INSERT INTO training_runs (
                run_id, created_at, updated_at, status, image_size,
                checkpoint_path, checkpoint_sha256, record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                updated_at=excluded.updated_at,
                status=excluded.status,
                checkpoint_path=excluded.checkpoint_path,
                checkpoint_sha256=excluded.checkpoint_sha256,
                record_json=excluded.record_json
            """,
            (
                record["run_id"], record["created_at"], now, record["status"],
                record["requested_imgsz"], record.get("checkpoint_path"),
                record.get("checkpoint_sha256"),
                json.dumps(record, ensure_ascii=False, allow_nan=False),
            ),
        )
        connection.commit()
    finally:
        connection.close()


def _sha256_file(path: Path, max_bytes: Optional[int] = None) -> str:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            if max_bytes is not None and size > max_bytes:
                raise ValueError("Tệp vượt giới hạn kích thước cho phép.")
            digest.update(block)
    return digest.hexdigest()


def _is_trusted_model_record(record: Dict[str, Any], checkpoint: Path) -> bool:
    """Accept only managed ONNX detection models imported through the trust flow."""
    if record.get("source") == "external_discovery" or record.get("checkpoint_trusted") is False:
        return False
    if record.get("format") != MODEL_FORMAT or record.get("task") != "detect":
        return False
    if checkpoint.suffix.casefold() != MODEL_SUFFIX:
        return False
    if not record.get("queue_id") or record.get("status") not in {"completed", "cancelled"}:
        return False
    output_dir_value = record.get("output_dir")
    if not isinstance(output_dir_value, str) or not output_dir_value:
        return False
    try:
        output_dir = Path(output_dir_value).expanduser().resolve(strict=True)
        checkpoint.relative_to(output_dir)
    except (OSError, ValueError):
        return False
    return output_dir.is_dir()


def verified_checkpoint_record(checkpoint: Path) -> Optional[Dict[str, Any]]:
    """Return trusted registry metadata only when the registered file hash matches."""
    connection = _registry_connection()
    try:
        rows = connection.execute(
            "SELECT run_id, status, checkpoint_path, checkpoint_sha256, record_json FROM training_runs"
        ).fetchall()
    finally:
        connection.close()

    for row in rows:
        path_value = row["checkpoint_path"]
        if not isinstance(path_value, str):
            continue
        try:
            registered_path = Path(path_value).expanduser().resolve(strict=True)
        except (OSError, ValueError):
            continue
        if registered_path != checkpoint:
            continue
        try:
            record = json.loads(row["record_json"])
        except (json.JSONDecodeError, TypeError):
            continue
        if (
            not isinstance(record, dict)
            or row["status"] not in {"completed", "cancelled"}
            or record.get("status") != row["status"]
            or record.get("run_id") != row["run_id"]
        ):
            continue
        record_path_value = record.get("checkpoint_path")
        try:
            record_path = Path(record_path_value).expanduser().resolve(strict=True)
        except (OSError, TypeError, ValueError):
            continue
        if record_path != registered_path:
            continue
        if not _is_trusted_model_record(record, registered_path):
            continue
        record_digest = record.get("checkpoint_sha256")
        registry_digest = row["checkpoint_sha256"]
        if not isinstance(record_digest, str) or not isinstance(registry_digest, str):
            continue
        if record_digest != registry_digest:
            continue
        try:
            if _sha256_file(registered_path) != record_digest:
                continue
        except OSError:
            continue
        return record
    return None


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def inference_capabilities() -> Dict[str, Any]:
    """Report whether GPU inference is possible. Auto label runs only on the GPU (DirectML), never on the CPU."""
    from frameforge.onnx_detector import GPU_DEVICE, GPU_PROVIDER, NO_GPU_MESSAGE, available_providers

    providers = available_providers()
    gpu = GPU_PROVIDER in providers
    result: Dict[str, Any] = {
        "available": gpu,
        "missing_packages": [] if providers else ["onnxruntime-directml"],
        "install_command": 'python -m pip install -e "engine[inference]"',
        "python_version": platform.python_version(),
        "onnxruntime_version": _package_version("onnxruntime-directml"),
        "providers": providers,
        "devices": {GPU_DEVICE: gpu},
        "preferred_device": GPU_DEVICE if gpu else None,
    }
    if providers and not gpu:
        result["gpu_error"] = NO_GPU_MESSAGE
    return result


def import_yolo_checkpoint(path_value: str, trust_source: Any) -> Dict[str, Any]:
    """Validate and copy a user-trusted Ultralytics YOLO detection model (`.onnx`) into FrameForge."""
    from frameforge.onnx_detector import inspect_model

    if trust_source is not True:
        raise ValueError("Hãy xác nhận bạn tin cậy nguồn model trước khi nạp tệp `.onnx`.")
    if not isinstance(path_value, str) or not path_value:
        raise ValueError("Chọn tệp model YOLO `.onnx`.")
    try:
        source = Path(path_value).expanduser().resolve(strict=True)
    except (OSError, ValueError) as error:
        raise ValueError("Không tìm thấy model đã chọn.") from error
    if not source.is_file() or source.suffix.casefold() != MODEL_SUFFIX:
        raise ValueError("Chỉ nhận model YOLO detection dạng `.onnx` (xuất từ Ultralytics).")
    source_size = source.stat().st_size
    if source_size <= 0 or source_size > MAX_IMPORTED_CHECKPOINT_BYTES:
        raise ValueError("Model phải có kích thước lớn hơn 0 và không vượt quá 2 GiB.")
    source_sha256 = _sha256_file(source, MAX_IMPORTED_CHECKPOINT_BYTES)
    run_id = str(uuid.uuid4())
    display_name = "".join(character for character in source.name if character.isprintable()).strip()[:120]
    import_root = _model_root() / "imported"
    import_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    run_dir = import_root / run_id
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, mode=0o700)
    temporary = weights_dir / (".model-{0}.partial.onnx".format(uuid.uuid4().hex))
    checkpoint = weights_dir / "model.onnx"
    try:
        with source.open("rb") as input_stream, temporary.open("xb") as output_stream:
            copied_digest = hashlib.sha256()
            copied_size = 0
            for block in iter(lambda: input_stream.read(1024 * 1024), b""):
                copied_size += len(block)
                if copied_size > MAX_IMPORTED_CHECKPOINT_BYTES:
                    raise ValueError("Model vượt quá giới hạn 2 GiB trong khi sao chép.")
                copied_digest.update(block)
                output_stream.write(block)
        os.chmod(temporary, 0o600)
        if (
            copied_size != source_size
            or copied_digest.hexdigest() != source_sha256
            or _sha256_file(source, MAX_IMPORTED_CHECKPOINT_BYTES) != source_sha256
        ):
            raise ValueError("Checksum nguồn hoặc bản sao model không khớp.")

        info = inspect_model(temporary)

        if _sha256_file(temporary, MAX_IMPORTED_CHECKPOINT_BYTES) != source_sha256:
            raise ValueError("Bản sao model thay đổi trong khi xác minh; hãy nhập lại tệp.")
        os.replace(temporary, checkpoint)
        imgsz = max(info.input_height, info.input_width)
        now = _now()
        record = {
            "run_id": run_id,
            "source": "frameforge_import",
            "checkpoint_trusted": True,
            "queue_id": "import-{0}".format(run_id),
            "created_at": now,
            "imported_at": now,
            "completed_at": now,
            "status": "completed",
            "format": MODEL_FORMAT,
            "model": info.model_label,
            "architecture": info.architecture,
            "task": "detect",
            "display_name": display_name or info.model_label,
            "requested_imgsz": imgsz,
            "effective_imgsz": imgsz,
            "input_height": info.input_height,
            "input_width": info.input_width,
            "end2end": info.end2end,
            "imgsz_source": "onnx_input_shape",
            "exporter_version": info.ultralytics_version,
            "base_model": "external model",
            "parent_model_id": None,
            "class_names": info.class_names,
            "output_dir": str(run_dir),
            "checkpoint_path": str(checkpoint),
            "best_checkpoint": str(checkpoint),
            "last_checkpoint": None,
            "checkpoint_sha256": source_sha256,
            "origin_path": str(source),
            "origin_sha256": source_sha256,
            "settings": {},
            "metrics": {},
            "error": None,
        }
        _persist_run(record)
    except Exception:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    return {
        "run_id": run_id,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": source_sha256,
        "class_names": info.class_names,
        "architecture": info.architecture,
        "model": info.model_label,
        "display_name": display_name or info.model_label,
        "requested_imgsz": imgsz,
        "imgsz_source": "onnx_input_shape",
    }


def list_models() -> Dict[str, Any]:
    """List registered checkpoints with their current existence, checksum, and trust state."""
    connection = _registry_connection()
    try:
        rows = connection.execute(
            "SELECT status, checkpoint_sha256, record_json FROM training_runs ORDER BY created_at DESC LIMIT 250"
        ).fetchall()
    finally:
        connection.close()
    runs = []
    for row in rows:
        try:
            record = json.loads(row["record_json"])
        except json.JSONDecodeError:
            continue
        if record.get("format") != MODEL_FORMAT:
            continue  # records of the removed PyTorch `.pt` import are not shown
        path_value = record.get("checkpoint_path")
        checkpoint = Path(path_value) if isinstance(path_value, str) else None
        exists = bool(checkpoint and checkpoint.is_file())
        checksum_matches: Optional[bool] = None
        if exists and record.get("checkpoint_sha256"):
            try:
                checksum_matches = _sha256_file(checkpoint) == record["checkpoint_sha256"]
            except OSError:
                checksum_matches = False
        if checksum_matches is True and row["checkpoint_sha256"] != record.get("checkpoint_sha256"):
            checksum_matches = False
        record["checkpoint_exists"] = exists
        record["checkpoint_checksum_matches"] = checksum_matches
        trusted = bool(
            exists
            and row["status"] == record.get("status")
            and checkpoint is not None
            and _is_trusted_model_record(record, checkpoint.resolve())
        )
        record["checkpoint_trusted"] = trusted
        record["checkpoint_usable"] = exists and checksum_matches is True and trusted
        runs.append(record)
    return {"runs": runs, "available_count": sum(bool(run["checkpoint_usable"]) for run in runs)}


def delete_model(run_id: Any) -> Dict[str, Any]:
    """Remove an imported checkpoint from the registry and delete FrameForge's copy of it.

    Only FrameForge's own copy under the model folder is deleted; the user's original file is untouched.
    Boxes suggested by the model keep their provenance (run id and checksum) and stay valid for export.
    """
    if not isinstance(run_id, str) or not run_id or len(run_id) > 128:
        raise ValueError("Mã model không hợp lệ.")
    connection = _registry_connection()
    try:
        row = connection.execute("SELECT record_json FROM training_runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise ValueError("Model không còn trong danh sách.")
        record = json.loads(row["record_json"])
        imported_root = (_model_root() / "imported").resolve()
        output_dir = record.get("output_dir")
        if isinstance(output_dir, str) and output_dir:
            folder = Path(output_dir).expanduser().resolve()
            if folder != imported_root and imported_root in folder.parents and folder.is_dir():
                shutil.rmtree(folder)
        connection.execute("DELETE FROM training_runs WHERE run_id = ?", (run_id,))
        connection.commit()
    finally:
        connection.close()
    return {"run_id": run_id, "deleted": True}
