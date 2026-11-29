"""SQLite-backed FrameForge project persistence facade."""

from __future__ import annotations

from frameforge.project_annotations import (
    _save_ai_suggestions_batch,
    review_ai_negative_candidate,
    save_ai_suggestions,
    save_annotations,
)
from frameforge.project_schema import (
    SCHEMA_VERSION,
    SETTINGS_VERSION,
    _clear_image_labels,
    _connect,
    _ensure_indexes,
    _ensure_inference_attempts,
    _inference_attempted,
    _initialize,
    _is_frameforge_project,
    _migrate,
    _record_inference_attempt,
    _validate_class_names,
)
from frameforge.project_store import (
    _save,
    create_project,
    load_project,
    project_images_for_inference,
    save_project,
    set_project_classes,
)

__all__ = [
    "SCHEMA_VERSION",
    "SETTINGS_VERSION",
    "_clear_image_labels",
    "_connect",
    "_ensure_indexes",
    "_ensure_inference_attempts",
    "_inference_attempted",
    "_initialize",
    "_is_frameforge_project",
    "_migrate",
    "_record_inference_attempt",
    "_save",
    "_save_ai_suggestions_batch",
    "_validate_class_names",
    "create_project",
    "load_project",
    "project_images_for_inference",
    "review_ai_negative_candidate",
    "save_ai_suggestions",
    "save_annotations",
    "save_project",
    "set_project_classes",
]
