#!/usr/bin/env python3
"""FrameForge's local JSON-lines engine entry point."""

from __future__ import annotations

import json
import platform
import sys
from typing import Any, Callable, Dict, Optional

from frameforge.cleanup import find_similar_images
from frameforge.dataset import export_yolo_dataset, validate_dataset
from frameforge.deletion import delete_images
from frameforge.inference import DEFAULT_CONFIDENCE_THRESHOLD, auto_label_project, predict_crops
from frameforge.labelme import import_images, import_labelme_folder
from frameforge.media import extract_frames, image_thumbnails, inspect_sources, preview_center_crop, preview_frame
from frameforge.relocate import relocate_images
from frameforge.review import review_images
from frameforge.models import delete_model, import_yolo_checkpoint, inference_capabilities, list_models
from frameforge.project import (
    create_project,
    load_project,
    review_ai_negative_candidate,
    save_ai_suggestions,
    save_annotations,
    save_project,
    set_project_classes,
)
from frameforge.session import load_session, save_session
from frameforge.sidecar import sync_project as sync_sidecars, write_project as write_sidecars


READS_SIDECARS = {"find_similar_images", "load_project", "validate_dataset", "export_yolo_dataset", "auto_label_project", "review_images", "set_project_classes"}
WRITES_ONE_SIDECAR = {"save_annotations", "save_ai_suggestions", "review_ai_negative_candidate"}
WRITES_ALL_SIDECARS = {"save_project", "review_images"}

Handler = Callable[[Dict[str, Any], Optional[Callable[[Dict[str, Any]], None]]], Any]


def _handle_health(_arguments: Dict[str, Any], _progress: Optional[Callable[[Dict[str, Any]], None]]) -> Dict[str, Any]:
    return {
        "status": "ok",
        "engine": "FrameForge Engine",
        "python_version": platform.python_version(),
        "capabilities": [
            "health",
            "inspect_sources",
            "preview_frame",
            "preview_center_crop",
            "image_thumbnails",
            "extract_frames",
            "find_similar_images",
            "save_annotations",
            "ai_annotation_review",
            "dataset_validation",
            "yolo_export",
            "project_persistence",
            "project_class_schema",
            "inference_capabilities",
            "yolo11n_inference",
            "project_batch_inference",
            "candidate_negative_review",
            "model_registry",
            "trusted_model_import",
            "session_recovery",
        ],
    }


def _handle_set_project_classes(arguments: Dict[str, Any], _progress: Optional[Callable[[Dict[str, Any]], None]]) -> Dict[str, Any]:
    result = set_project_classes(arguments["path"], arguments["class_names"])
    added = result.pop("added_class_names")
    if added:
        synced = sync_sidecars(arguments["path"], added_class_names=added)
        if synced["read_images"]:
            result["images"] = load_project(arguments["path"])["images"]
    return result


def _handle_auto_label_project(arguments: Dict[str, Any], progress: Optional[Callable[[Dict[str, Any]], None]]) -> Dict[str, Any]:
    try:
        return auto_label_project(
            arguments["path"],
            arguments["checkpoint"],
            arguments.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD),
            arguments.get("iou_threshold", 0.7),
            arguments.get("cancel_file"),
            progress,
            arguments.get("replace") is True,
        )
    finally:
        # Chunks saved before a cancel or failure still belong in the JSON files.
        write_sidecars(arguments["path"])


COMMAND_HANDLERS: Dict[str, Handler] = {
    "health": _handle_health,
    "inspect_sources": lambda arguments, _progress: inspect_sources(arguments.get("paths", [])),
    "preview_frame": lambda arguments, _progress: preview_frame(
        arguments["path"], arguments.get("frame_index", 0), lossless=arguments.get("lossless") is True
    ),
    "preview_center_crop": lambda arguments, _progress: preview_center_crop(
        arguments["path"], arguments.get("frame_index", 0), arguments["width"], arguments["height"]
    ),
    "image_thumbnails": lambda arguments, _progress: image_thumbnails(arguments.get("paths")),
    "extract_frames": lambda arguments, progress: extract_frames(
        arguments.get("paths", []), arguments["output_dir"], arguments.get("options", {}), progress
    ),
    "find_similar_images": lambda arguments, progress: find_similar_images(
        arguments["path"],
        arguments.get("filter_duplicates", True),
        arguments.get("similarity_threshold", 5),
        arguments.get("filter_blurry", True),
        arguments.get("blur_threshold", 60),
        progress,
    ),
    "create_project": lambda arguments, _progress: create_project(arguments["path"], arguments.get("name", "Dự án mới")),
    "save_project": lambda arguments, _progress: save_project(arguments["path"], arguments["project"]),
    "save_annotations": lambda arguments, _progress: save_annotations(
        arguments["path"], arguments["image_path"], arguments["annotations"], arguments["status"], arguments["image_fingerprint"]
    ),
    "save_ai_suggestions": lambda arguments, _progress: save_ai_suggestions(
        arguments["path"],
        arguments["image_path"],
        arguments["predictions"],
        arguments["image_fingerprint"],
        arguments["checkpoint"],
        arguments.get("skipped_large_objects", 0),
        arguments.get("replace") is True,
    ),
    "set_project_classes": _handle_set_project_classes,
    "delete_images": lambda arguments, _progress: delete_images(arguments["path"], arguments["image_paths"]),
    "relocate_images": lambda arguments, _progress: relocate_images(arguments["path"], arguments.get("root")),
    "review_images": lambda arguments, _progress: review_images(arguments["path"], arguments["image_paths"]),
    "import_images": lambda arguments, _progress: import_images(
        arguments["path"], arguments["paths"], arguments.get("mark_reviewed", False), arguments.get("dry_run", False)
    ),
    "import_labelme_folder": lambda arguments, _progress: import_labelme_folder(
        arguments["path"], arguments["folder"], arguments.get("mark_reviewed", False)
    ),
    "review_ai_negative_candidate": lambda arguments, _progress: review_ai_negative_candidate(
        arguments["path"], arguments["candidate_id"], arguments["action"], arguments.get("image_fingerprint")
    ),
    "load_project": lambda arguments, _progress: load_project(arguments["path"]),
    "save_session": lambda arguments, _progress: save_session(arguments["project"], arguments["session"]),
    "load_session": lambda _arguments, _progress: load_session(),
    "inference_capabilities": lambda _arguments, _progress: inference_capabilities(),
    "list_models": lambda _arguments, _progress: list_models(),
    "delete_model": lambda arguments, _progress: delete_model(arguments.get("run_id")),
    "import_yolo_checkpoint": lambda arguments, _progress: import_yolo_checkpoint(
        arguments.get("path"), arguments.get("trust_source")
    ),
    "predict_crops": lambda arguments, progress: predict_crops(
        arguments["checkpoint"],
        arguments["images"],
        arguments.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD),
        arguments.get("iou_threshold", 0.7),
        arguments.get("class_ids"),
        arguments.get("cancel_file"),
        progress,
    ),
    "auto_label_project": _handle_auto_label_project,
    "validate_dataset": lambda arguments, _progress: validate_dataset(
        arguments["path"],
        arguments.get("split_mode", "source"),
        arguments.get("train_ratio", 0.8),
        arguments.get("val_ratio", 0.1),
        arguments.get("test_ratio", 0.1),
        arguments.get("seed", 42),
        arguments.get("segment_seconds", 30),
        arguments.get("negative_ratio", 0.1),
        arguments.get("required_class_ids"),
    ),
    "export_yolo_dataset": lambda arguments, _progress: export_yolo_dataset(
        arguments["path"],
        arguments["output_dir"],
        arguments.get("split_mode", "source"),
        arguments.get("train_ratio", 0.8),
        arguments.get("val_ratio", 0.1),
        arguments.get("test_ratio", 0.1),
        arguments.get("seed", 42),
        arguments.get("segment_seconds", 30),
        arguments.get("negative_ratio", 0.1),
        arguments.get("required_class_ids"),
    ),
}


def handle_request(request: Any, progress: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """Return one protocol response for a decoded JSON request."""
    if not isinstance(request, dict):
        return {
            "id": None,
            "ok": False,
            "error": {"code": "invalid_request", "message": "Request must be a JSON object."},
        }

    request_id = request.get("id")
    command = request.get("command")
    if command == "health":
        return {"id": request_id, "ok": True, "data": _handle_health({}, progress)}

    arguments = request.get("arguments", {})
    if not isinstance(arguments, dict):
        return {
            "id": request_id,
            "ok": False,
            "error": {"code": "invalid_arguments", "message": "Arguments must be a JSON object."},
        }

    handler = COMMAND_HANDLERS.get(command) if isinstance(command, str) else None
    if handler is None:
        return {
            "id": request_id,
            "ok": False,
            "error": {
                "code": "unknown_command",
                "message": "Supported commands: {0}.".format(", ".join(COMMAND_HANDLERS)),
            },
        }

    try:
        # Labels live in the JSON beside each image: read files changed outside FrameForge first.
        if command in READS_SIDECARS:
            sync_sidecars(arguments["path"])
        result = handler(arguments, progress)
        if command in WRITES_ONE_SIDECAR:
            written = write_sidecars(arguments["path"], [result.get("image_path") or arguments["image_path"]])
        elif command in WRITES_ALL_SIDECARS or (command == "set_project_classes" and not result["preserved_class_ids"]):
            written = write_sidecars(arguments["path"])
        else:
            written = None
        if written and written["errors"] and isinstance(result, dict):
            result["json_errors"] = written["errors"]
    except (KeyError, OSError, ValueError, TypeError) as error:
        return {
            "id": request_id,
            "ok": False,
            "error": {"code": "processing_error", "message": str(error)},
        }
    return {"id": request_id, "ok": True, "data": result}


def serve() -> int:
    """Read requests from stdin and write one JSON response per line."""
    # The protocol is UTF-8 JSON lines; on Windows the pipes otherwise use the ANSI code page (cp1252),
    # which turns Vietnamese names and paths sent by the app into mojibake or lone surrogates.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict" if stream is sys.stdin else "backslashreplace")
    protocol_stdout = sys.stdout
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            request_id = request.get("id") if isinstance(request, dict) else None

            def emit_progress(event: Dict[str, Any]) -> None:
                protocol_stdout.write(json.dumps({"id": request_id, "ok": True, "event": event}, separators=(",", ":")) + "\n")
                protocol_stdout.flush()

            response = handle_request(request, emit_progress)
        except json.JSONDecodeError as error:
            response = {
                "id": None,
                "ok": False,
                "error": {"code": "invalid_json", "message": "Request is not valid JSON."},
            }
            print("Invalid JSON request: {0}".format(error), file=sys.stderr)
        except Exception as error:
            request_id = request.get("id") if isinstance(request, dict) else None
            response = {
                "id": request_id,
                "ok": False,
                "error": {"code": "internal_error", "message": str(error)},
            }
            print("Engine request failed: {0}".format(error), file=sys.stderr)
        sys.stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve())
