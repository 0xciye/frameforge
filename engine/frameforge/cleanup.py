"""Find near-identical runs and blurry images among a project's images, to keep a varied dataset.

Nothing is deleted here: the result lists what could be removed and the app moves the images the user
confirms to the trash through ``delete_images``."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2

from frameforge.media import _read_image
from frameforge.project import _connect, _is_frameforge_project, _migrate
from frameforge.similarity import (
    DEFAULT_SIMILARITY_THRESHOLD,
    difference_percent,
    gray_sharpness,
    gray_signature,
    similarity_threshold,
)


def _project_images(project: Path) -> List[Dict[str, Any]]:
    connection = _connect(project)
    try:
        _migrate(connection)
        labelled = {
            row["image_path"] for row in connection.execute(
                "SELECT DISTINCT image_path FROM annotations WHERE review_status != 'rejected'"
            )
        }
        rows = connection.execute(
            "SELECT path, source_id, frame_index, timestamp_seconds, status FROM images"
        ).fetchall()
    except sqlite3.DatabaseError as error:
        raise ValueError("Không đọc được dự án: {0}".format(error)) from error
    finally:
        connection.close()
    images = [
        {
            "path": row["path"],
            "source_id": row["source_id"] or "",
            "frame_index": row["frame_index"] if row["frame_index"] is not None else -1,
            "timestamp": row["timestamp_seconds"] or 0.0,
            # Labelled or reviewed images are the user's work: never proposed for removal.
            "protected": row["path"] in labelled or row["status"] == "reviewed",
        }
        for row in rows
    ]
    # Images of one source in capture order, so a group is a run of consecutive frames.
    images.sort(key=lambda image: (image["source_id"], image["frame_index"], image["timestamp"], image["path"]))
    return images


def find_similar_images(
    project_value: str,
    filter_duplicates: Any = True,
    threshold_value: Any = DEFAULT_SIMILARITY_THRESHOLD,
    filter_blurry: Any = True,
    blur_threshold_value: Any = 60,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Group consecutive images of a source that differ less than the threshold and keep the sharpest one."""
    project = Path(project_value).expanduser().resolve(strict=True)
    if project.suffix.lower() != ".ffproj" or not project.is_file() or not _is_frameforge_project(project):
        raise ValueError("Hãy chọn một tệp dự án FrameForge .ffproj.")
    threshold = similarity_threshold(threshold_value)
    try:
        blur_threshold = float(blur_threshold_value)
    except (TypeError, ValueError) as error:
        raise ValueError("Ngưỡng độ nét phải là số.") from error
    if blur_threshold < 0:
        raise ValueError("Ngưỡng độ nét không được âm.")
    filter_duplicates = filter_duplicates is True
    filter_blurry = filter_blurry is True
    if not filter_duplicates and not filter_blurry:
        raise ValueError("Bật ít nhất một bộ lọc: ảnh gần giống hoặc ảnh mờ.")

    images = _project_images(project)
    total = len(images)
    emit = progress or (lambda _event: None)
    groups: List[Dict[str, Any]] = []
    blurry: List[Dict[str, Any]] = []
    unreadable: List[str] = []
    current: List[Dict[str, Any]] = []
    anchor = None
    anchor_source = None

    def close_group() -> None:
        if len(current) < 2:
            return
        protected = [member for member in current if member["protected"]]
        keep = protected or [max(current, key=lambda member: member["sharpness"])]
        keep_paths = {member["path"] for member in keep}
        groups.append({
            "members": [
                {
                    "path": member["path"],
                    "sharpness": round(member["sharpness"], 1),
                    "difference": round(member["difference"], 2),
                    "protected": member["protected"],
                    "keep": member["path"] in keep_paths,
                }
                for member in current
            ],
        })

    for index, image in enumerate(images):
        if index % 50 == 0:
            emit({"processed": index, "total": total, "groups": len(groups), "blurry": len(blurry)})
        gray = _read_image(Path(image["path"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            unreadable.append(image["path"])
            continue
        sharpness = gray_sharpness(gray)
        member = {**image, "sharpness": sharpness, "difference": 0.0}
        if filter_blurry and sharpness < blur_threshold and not image["protected"]:
            # A blurry image is proposed on its own and does not anchor or join a group.
            blurry.append({"path": image["path"], "sharpness": round(sharpness, 1)})
            continue
        if not filter_duplicates:
            continue
        current_signature = gray_signature(gray)
        if anchor is not None and anchor_source == image["source_id"]:
            member["difference"] = difference_percent(anchor, current_signature)
            if member["difference"] < threshold:
                current.append(member)
                continue
        close_group()
        current = [member]
        anchor = current_signature
        anchor_source = image["source_id"]
    close_group()
    emit({"processed": total, "total": total, "groups": len(groups), "blurry": len(blurry)})

    removable = sum(1 for group in groups for member in group["members"] if not member["keep"])
    return {
        "scanned_images": total - len(unreadable),
        "unreadable_images": unreadable,
        "groups": groups,
        "duplicate_removable_count": removable,
        "blurry": blurry,
        "blurry_count": len(blurry),
        "settings": {
            "filter_duplicates": filter_duplicates,
            "similarity_threshold": threshold,
            "filter_blurry": filter_blurry,
            "blur_threshold": blur_threshold,
        },
    }
