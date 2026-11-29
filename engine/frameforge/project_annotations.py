"""Annotation, AI suggestion, and negative candidate persistence for FrameForge projects."""

from __future__ import annotations

import hashlib
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from frameforge.project_schema import (
    _clear_image_labels,
    _connect,
    _inference_attempted,
    _is_frameforge_project,
    _migrate,
    _record_inference_attempt,
)


def save_annotations(
    path_value: str,
    image_path: str,
    annotations: Any,
    image_status: str,
    image_fingerprint: str,
) -> Dict[str, Any]:
    path = Path(path_value).expanduser().resolve(strict=True)
    if path.suffix.lower() != ".ffproj" or not path.is_file():
        raise ValueError("Hãy chọn một tệp dự án FrameForge .ffproj.")
    if image_status not in {"ready", "reviewed"}:
        raise ValueError("Trạng thái ảnh không hợp lệ.")
    if not isinstance(annotations, list) or len(annotations) > 10000:
        raise ValueError("Danh sách nhãn phải là một mảng có tối đa 10000 box.")
    image_file = Path(image_path).expanduser()
    if not image_file.is_file():
        raise ValueError("Không tìm thấy ảnh để lưu nhãn.")
    if not isinstance(image_fingerprint, str) or len(image_fingerprint) != 64 or any(
        character not in "0123456789abcdef" for character in image_fingerprint.casefold()
    ):
        raise ValueError("Thiếu fingerprint ảnh đã preview.")
    if hashlib.sha256(image_file.read_bytes()).hexdigest() != image_fingerprint:
        raise ValueError("Ảnh đã thay đổi trên đĩa. Hãy tải lại ảnh trước khi lưu nhãn.")
    try:
        valid_project = _is_frameforge_project(path)
    except sqlite3.DatabaseError as error:
        raise ValueError("Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.") from error
    if not valid_project:
        raise ValueError("Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.")

    connection = _connect(path)
    try:
        _migrate(connection)
        image = connection.execute(
            "SELECT width, height FROM images WHERE path = ?", (image_path,)
        ).fetchone()
        if image is None:
            raise ValueError("Ảnh không thuộc dự án hiện tại.")
        width, height = int(image["width"]), int(image["height"])
        if width <= 0 or height <= 0:
            raise ValueError("Kích thước ảnh trong dự án không hợp lệ.")
        class_ids = {row["class_id"] for row in connection.execute("SELECT class_id FROM classes")}
        existing_rows = {
            row["annotation_id"]: row
            for row in connection.execute("SELECT * FROM annotations WHERE image_path = ?", (image_path,))
        }

        cleaned = []
        annotation_ids = set()
        for annotation in annotations:
            if not isinstance(annotation, dict):
                raise ValueError("Mỗi nhãn phải là một object hợp lệ.")
            raw_class_id = annotation.get("class_id")
            if isinstance(raw_class_id, bool) or not isinstance(raw_class_id, int) or raw_class_id not in class_ids:
                raise ValueError("Nhãn tham chiếu class ID không tồn tại trong dự án.")
            try:
                x_min, y_min, x_max, y_max = (
                    float(annotation[key]) for key in ("x_min", "y_min", "x_max", "y_max")
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Tọa độ box không hợp lệ.") from error
            if not all(math.isfinite(value) for value in (x_min, y_min, x_max, y_max)):
                raise ValueError("Tọa độ box phải là số hữu hạn.")
            if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
                raise ValueError("Box phải có diện tích dương và nằm trong ảnh.")

            annotation_id = annotation.get("id")
            if annotation_id is None:
                annotation_id = str(uuid.uuid4())
            if not isinstance(annotation_id, str) or not annotation_id or len(annotation_id) > 128:
                raise ValueError("Mã nhãn không hợp lệ.")
            if annotation_id in annotation_ids:
                raise ValueError("Mã nhãn bị trùng lặp.")
            annotation_ids.add(annotation_id)

            source = annotation.get("source", "manual")
            review_status = annotation.get("review_status", "unreviewed")
            confidence = annotation.get("confidence")
            if confidence is not None:
                try:
                    confidence = float(confidence)
                except (TypeError, ValueError) as error:
                    raise ValueError("Confidence phải nằm trong khoảng 0 đến 1.") from error
                if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    raise ValueError("Confidence phải nằm trong khoảng 0 đến 1.")
            source_model_id = annotation.get("source_model_id")
            checkpoint_sha256 = annotation.get("checkpoint_sha256")
            if source == "manual":
                if review_status not in {"unreviewed", "reviewed"} or source_model_id is not None or checkpoint_sha256 is not None:
                    raise ValueError("Nguồn hoặc trạng thái review của nhãn thủ công không hợp lệ.")
                previous = existing_rows.get(annotation_id)
                if previous is not None and previous["source"] == "ai":
                    raise ValueError("Không thể đổi nguồn của nhãn AI thành nhãn thủ công.")
            elif source == "ai":
                if review_status not in {"needs_review", "reviewed", "rejected"}:
                    raise ValueError("Trạng thái review của gợi ý AI không hợp lệ.")
                previous = existing_rows.get(annotation_id)
                if previous is None or previous["source"] != "ai":
                    raise ValueError("Gợi ý AI mới chỉ được ghi qua luồng lưu inference đã xác minh.")
                if (
                    source_model_id != previous["source_model_id"]
                    or checkpoint_sha256 != previous["checkpoint_sha256"]
                ):
                    raise ValueError("Không thể thay đổi provenance của gợi ý AI.")
                old_confidence = previous["confidence"]
                if (old_confidence is None) != (confidence is None) or (
                    old_confidence is not None and float(old_confidence) != confidence
                ):
                    raise ValueError("Không thể thay đổi confidence gốc của gợi ý AI.")
            else:
                raise ValueError("Nguồn hoặc trạng thái review của nhãn không hợp lệ.")
            cleaned.append({
                "id": annotation_id,
                "class_id": raw_class_id,
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "confidence": confidence,
                "source": source,
                "review_status": review_status,
                "source_model_id": source_model_id,
                "checkpoint_sha256": checkpoint_sha256,
            })

        for annotation_id, row in existing_rows.items():
            if row["source"] == "ai" and annotation_id not in annotation_ids:
                cleaned.append({
                    "id": annotation_id,
                    "class_id": row["class_id"],
                    "x_min": row["x_min"],
                    "y_min": row["y_min"],
                    "x_max": row["x_max"],
                    "y_max": row["y_max"],
                    "confidence": row["confidence"],
                    "source": row["source"],
                    "review_status": row["review_status"],
                    "source_model_id": row["source_model_id"],
                    "checkpoint_sha256": row["checkpoint_sha256"],
                })

        if image_status == "reviewed" and (
            any(item["source"] == "ai" and item["review_status"] == "needs_review" for item in cleaned)
            or connection.execute(
                "SELECT 1 FROM ai_negative_candidates WHERE image_path = ? AND review_status = 'needs_review' LIMIT 1",
                (image_path,),
            ).fetchone()
        ):
            raise ValueError("Hãy duyệt hoặc loại toàn bộ candidate AI trước khi đánh dấu ảnh đã review.")

        now = datetime.now(timezone.utc).isoformat()
        with connection:
            if hashlib.sha256(image_file.read_bytes()).hexdigest() != image_fingerprint:
                raise ValueError("Ảnh đã thay đổi trên đĩa. Hãy tải lại ảnh trước khi lưu nhãn.")
            connection.execute("DELETE FROM annotations WHERE image_path = ?", (image_path,))
            connection.executemany(
                """INSERT INTO annotations(
                    annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                    confidence, source, review_status, source_model_id, checkpoint_sha256
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [(
                    annotation["id"], image_path, annotation["class_id"], annotation["x_min"],
                    annotation["y_min"], annotation["x_max"], annotation["y_max"],
                    annotation["confidence"], annotation["source"], annotation["review_status"],
                    annotation["source_model_id"], annotation["checkpoint_sha256"],
                ) for annotation in cleaned],
            )
            connection.execute("UPDATE images SET status = ? WHERE path = ?", (image_status, image_path))
            connection.execute(
                "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?)", (now,)
            )
        return {
            "image_path": image_path,
            "annotation_count": len(cleaned),
            "status": image_status,
            "annotations": cleaned,
        }
    except sqlite3.DatabaseError as error:
        raise ValueError("Không lưu được nhãn vào dự án: {0}".format(error)) from error
    finally:
        connection.close()


def save_ai_suggestions(
    path_value: str,
    image_path: str,
    predictions: Any,
    image_fingerprint: str,
    checkpoint_value: str,
    skipped_large_objects: Any = 0,
    replace: bool = False,
) -> Dict[str, Any]:
    """Persist detections from a currently verified internal checkpoint as reviewable suggestions.

    ``replace`` (suggest again): the image's existing boxes, candidates and attempts are deleted first.
    """
    if not isinstance(predictions, list) or len(predictions) > 300:
        raise ValueError("Danh sách gợi ý phải có tối đa 300 box.")
    if (
        isinstance(skipped_large_objects, bool)
        or not isinstance(skipped_large_objects, int)
        or not 0 <= skipped_large_objects <= 300
    ):
        raise ValueError("Số box bị bỏ qua do chạm biên crop không hợp lệ.")
    if not isinstance(image_fingerprint, str) or len(image_fingerprint) != 64 or any(
        character not in "0123456789abcdef" for character in image_fingerprint.casefold()
    ):
        raise ValueError("Fingerprint ảnh không hợp lệ.")
    if not isinstance(checkpoint_value, str) or not checkpoint_value:
        raise ValueError("Inference chỉ nhận checkpoint YOLO nội bộ đã xác minh.")
    try:
        checkpoint = Path(checkpoint_value).expanduser().resolve(strict=True)
    except (OSError, ValueError) as error:
        raise ValueError("Checkpoint không còn được xác minh hoặc checksum đã thay đổi.") from error
    if not checkpoint.is_file() or checkpoint.suffix.casefold() != ".onnx":
        raise ValueError("Inference chỉ nhận checkpoint YOLO nội bộ đã xác minh.")
    from frameforge.models import verified_checkpoint_record

    record = verified_checkpoint_record(checkpoint)
    if record is None:
        raise ValueError("Checkpoint không còn được xác minh hoặc checksum đã thay đổi.")
    source_model_id = record.get("run_id")
    checkpoint_sha256 = record.get("checkpoint_sha256")
    if (
        not isinstance(source_model_id, str)
        or not source_model_id
        or not isinstance(checkpoint_sha256, str)
        or len(checkpoint_sha256) != 64
        or any(character not in "0123456789abcdef" for character in checkpoint_sha256.casefold())
    ):
        raise ValueError("Registry checkpoint thiếu provenance cần lưu.")

    raw_names = record.get("class_names")
    if isinstance(raw_names, dict):
        try:
            ordered_names = sorted(raw_names.items(), key=lambda item: int(item[0]))
            if [int(key) for key, _ in ordered_names] != list(range(len(ordered_names))):
                raise ValueError("Schema class trong registry không hợp lệ.")
            class_names = [name for _, name in ordered_names]
        except (TypeError, ValueError):
            raise ValueError("Schema class trong registry không hợp lệ.")
    elif isinstance(raw_names, (list, tuple)):
        class_names = list(raw_names)
    else:
        raise ValueError("Checkpoint thiếu schema class hợp lệ trong registry.")
    if not class_names or any(not isinstance(name, str) or not name.strip() for name in class_names):
        raise ValueError("Schema class trong registry không hợp lệ.")

    path = Path(path_value).expanduser().resolve(strict=True)
    if path.suffix.lower() != ".ffproj" or not path.is_file():
        raise ValueError("Hãy chọn một tệp dự án FrameForge .ffproj.")
    image_file = Path(image_path).expanduser()
    if not image_file.is_file():
        raise ValueError("Không tìm thấy ảnh để lưu gợi ý.")
    if hashlib.sha256(image_file.read_bytes()).hexdigest() != image_fingerprint:
        raise ValueError("Ảnh đã thay đổi trên đĩa. Hãy tải lại ảnh trước khi lưu gợi ý.")
    try:
        valid_project = _is_frameforge_project(path)
    except sqlite3.DatabaseError as error:
        raise ValueError("Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.") from error
    if not valid_project:
        raise ValueError("Tệp đã tồn tại nhưng không phải là dự án FrameForge hợp lệ.")

    connection = _connect(path)
    try:
        _migrate(connection)
        image = connection.execute("SELECT width, height FROM images WHERE path = ?", (image_path,)).fetchone()
        if image is None:
            raise ValueError("Ảnh không thuộc dự án hiện tại.")
        project_class_names = [row[0] for row in connection.execute("SELECT name FROM classes ORDER BY class_id")]
        if class_names != project_class_names:
            raise ValueError("Class schema của checkpoint không khớp với dự án.")
        if not replace and connection.execute(
            "SELECT 1 FROM annotations WHERE image_path = ? AND source = 'ai' AND review_status != 'rejected' AND source_model_id = ? AND checkpoint_sha256 = ? LIMIT 1",
            (image_path, source_model_id, checkpoint_sha256),
        ).fetchone():
            raise ValueError("Ảnh này đã có gợi ý chưa bị loại từ checkpoint đang chọn.")
        if not replace and connection.execute(
            "SELECT 1 FROM ai_negative_candidates WHERE image_path = ? AND review_status != 'rejected' AND source_model_id = ? AND checkpoint_sha256 = ? LIMIT 1",
            (image_path, source_model_id, checkpoint_sha256),
        ).fetchone():
            raise ValueError("Ảnh này đã có candidate chưa bị loại từ checkpoint đang chọn.")
        if not replace and _inference_attempted(connection, image_path, checkpoint_sha256, image_fingerprint):
            raise ValueError("Checkpoint này đã chạy trên ảnh hiện tại và mọi box đều chạm biên crop; hãy gán nhãn thủ công.")
        width, height = int(image["width"]), int(image["height"])
        cleaned = []
        for prediction in predictions:
            if not isinstance(prediction, dict):
                raise ValueError("Mỗi gợi ý phải là một object hợp lệ.")
            class_id = prediction.get("class_id")
            if isinstance(class_id, bool) or not isinstance(class_id, int) or not 0 <= class_id < len(class_names):
                raise ValueError("Gợi ý tham chiếu class ID không hợp lệ.")
            coordinates = prediction.get("bbox_xyxy")
            if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 4:
                raise ValueError("Bounding box inference không hợp lệ.")
            confidence_value = prediction.get("confidence")
            numeric_values = [*coordinates, confidence_value]
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in numeric_values
            ):
                raise ValueError("Box và confidence inference phải là số.")
            try:
                x_min, y_min, x_max, y_max = (float(value) for value in coordinates)
                confidence = float(confidence_value)
            except (TypeError, ValueError) as error:
                raise ValueError("Box hoặc confidence inference không hợp lệ.") from error
            if not all(math.isfinite(value) for value in (x_min, y_min, x_max, y_max, confidence)):
                raise ValueError("Box và confidence inference phải là số hữu hạn.")
            if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
                raise ValueError("Box inference phải nằm trong pixel bounds của ảnh.")
            if not 0 <= confidence <= 1:
                raise ValueError("Confidence inference phải nằm trong khoảng 0 đến 1.")
            cleaned.append({
                "id": str(uuid.uuid4()),
                "class_id": class_id,
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "confidence": confidence,
                "source": "ai",
                "review_status": "needs_review",
                "source_model_id": source_model_id,
                "checkpoint_sha256": checkpoint_sha256,
            })

        now = datetime.now(timezone.utc).isoformat()
        candidate = None
        with connection:
            if hashlib.sha256(image_file.read_bytes()).hexdigest() != image_fingerprint:
                raise ValueError("Ảnh đã thay đổi trên đĩa. Hãy tải lại ảnh trước khi lưu gợi ý.")
            if replace:
                _clear_image_labels(connection, image_path)
            if cleaned:
                connection.executemany(
                    """INSERT INTO annotations(
                        annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                        confidence, source, review_status, source_model_id, checkpoint_sha256
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [(
                        annotation["id"], image_path, annotation["class_id"], annotation["x_min"],
                        annotation["y_min"], annotation["x_max"], annotation["y_max"],
                        annotation["confidence"], annotation["source"], annotation["review_status"],
                        annotation["source_model_id"], annotation["checkpoint_sha256"],
                    ) for annotation in cleaned],
                )
            elif skipped_large_objects > 0:
                _record_inference_attempt(
                    connection, image_path, source_model_id, checkpoint_sha256,
                    image_fingerprint, skipped_large_objects, now,
                )
            else:
                candidate = {
                    "id": str(uuid.uuid4()),
                    "image_path": image_path,
                    "source_model_id": source_model_id,
                    "checkpoint_sha256": checkpoint_sha256,
                    "image_fingerprint": image_fingerprint,
                    "review_status": "needs_review",
                    "created_at": now,
                    "reviewed_at": None,
                }
                connection.execute(
                    """INSERT INTO ai_negative_candidates(
                        candidate_id, image_path, source_model_id, checkpoint_sha256,
                        image_fingerprint, review_status, created_at, reviewed_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        candidate["id"], image_path, source_model_id, checkpoint_sha256,
                        image_fingerprint, "needs_review", now, None,
                    ),
                )
                if not connection.execute(
                    "SELECT 1 FROM annotations WHERE image_path = ? AND review_status != 'rejected' LIMIT 1",
                    (image_path,),
                ).fetchone():
                    connection.execute("UPDATE images SET status = 'ready' WHERE path = ?", (image_path,))
            connection.execute(
                "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?)", (now,)
            )
        current_status = connection.execute("SELECT status FROM images WHERE path = ?", (image_path,)).fetchone()[0]
        return {
            "image_path": image_path,
            "annotation_count": len(cleaned),
            "annotations": cleaned,
            "negative_candidate": candidate,
            "status": current_status if candidate or replace else None,
            "replaced": bool(replace),
            "source_model_id": source_model_id,
            "checkpoint_sha256": checkpoint_sha256,
        }
    except sqlite3.DatabaseError as error:
        raise ValueError("Không lưu được gợi ý AI vào dự án: {0}".format(error)) from error
    finally:
        connection.close()


def _save_ai_suggestions_batch(
    path_value: str,
    items: Any,
    source_model_id: str,
    checkpoint_sha256: str,
    class_names: Any,
    replace: bool = False,
) -> Dict[str, int]:
    """Persist one bounded inference chunk in a single SQLite transaction."""
    if not isinstance(items, list) or not 1 <= len(items) <= 128:
        raise ValueError("Một lô inference phải có từ 1 đến 128 ảnh.")
    if not isinstance(source_model_id, str) or not source_model_id:
        raise ValueError("Thiếu mã model cho provenance inference.")
    if not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in checkpoint_sha256.casefold()
    ):
        raise ValueError("Checksum checkpoint inference không hợp lệ.")
    if not isinstance(class_names, (list, tuple)) or not class_names or any(
        not isinstance(name, str) or not name.strip() for name in class_names
    ):
        raise ValueError("Schema class trong checkpoint không hợp lệ.")
    path = Path(path_value).expanduser().resolve(strict=True)
    if path.suffix.lower() != ".ffproj" or not path.is_file() or not _is_frameforge_project(path):
        raise ValueError("Hãy chọn một tệp dự án FrameForge .ffproj hợp lệ.")

    connection = _connect(path)
    try:
        _migrate(connection)
        project_classes = [row[0] for row in connection.execute("SELECT name FROM classes ORDER BY class_id")]
        if list(class_names) != project_classes:
            raise ValueError("Class schema của checkpoint không khớp với dự án.")

        prepared = []
        seen_paths = set()
        skipped_changed = 0
        skipped_duplicate = 0
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Bản ghi ảnh inference không hợp lệ.")
            image_path = item.get("image_path")
            fingerprint = item.get("image_fingerprint")
            predictions = item.get("predictions")
            skipped_large_objects = item.get("skipped_large_objects", 0)
            if not isinstance(image_path, str) or not image_path:
                raise ValueError("Thiếu đường dẫn ảnh inference.")
            if not isinstance(fingerprint, str) or len(fingerprint) != 64 or any(
                character not in "0123456789abcdef" for character in fingerprint.casefold()
            ):
                raise ValueError("Fingerprint ảnh inference không hợp lệ.")
            if not isinstance(predictions, list) or len(predictions) > 300:
                raise ValueError("Danh sách gợi ý phải có tối đa 300 box mỗi ảnh.")
            if (
                isinstance(skipped_large_objects, bool)
                or not isinstance(skipped_large_objects, int)
                or not 0 <= skipped_large_objects <= 300
            ):
                raise ValueError("Số box bị bỏ qua do vượt khung không hợp lệ.")
            try:
                image_file = Path(image_path).expanduser().resolve(strict=True)
            except (OSError, ValueError):
                skipped_changed += 1
                continue
            image_path = str(image_file)
            if image_path in seen_paths:
                raise ValueError("Một lô inference không được chứa đường dẫn ảnh trùng.")
            seen_paths.add(image_path)
            image = connection.execute("SELECT width, height FROM images WHERE path = ?", (image_path,)).fetchone()
            if image is None:
                raise ValueError("Ảnh không thuộc dự án hiện tại: {0}".format(image_path))
            if not image_file.is_file() or hashlib.sha256(image_file.read_bytes()).hexdigest() != fingerprint:
                skipped_changed += 1
                continue
            if not replace and (connection.execute(
                """SELECT 1 FROM annotations WHERE image_path = ? AND source = 'ai'
                   AND review_status != 'rejected' AND source_model_id = ? AND checkpoint_sha256 = ? LIMIT 1""",
                (image_path, source_model_id, checkpoint_sha256),
            ).fetchone() or connection.execute(
                """SELECT 1 FROM ai_negative_candidates WHERE image_path = ?
                   AND review_status != 'rejected' AND source_model_id = ? AND checkpoint_sha256 = ? LIMIT 1""",
                (image_path, source_model_id, checkpoint_sha256),
            ).fetchone() or _inference_attempted(connection, image_path, checkpoint_sha256, fingerprint)):
                skipped_duplicate += 1
                continue

            width, height = int(image["width"]), int(image["height"])
            annotations = []
            for prediction in predictions:
                if not isinstance(prediction, dict):
                    raise ValueError("Mỗi gợi ý phải là một object hợp lệ.")
                class_id = prediction.get("class_id")
                coordinates = prediction.get("bbox_xyxy")
                confidence_value = prediction.get("confidence")
                if isinstance(class_id, bool) or not isinstance(class_id, int) or not 0 <= class_id < len(class_names):
                    raise ValueError("Gợi ý tham chiếu class ID không hợp lệ.")
                if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 4:
                    raise ValueError("Bounding box inference không hợp lệ.")
                values = [*coordinates, confidence_value]
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
                    raise ValueError("Box và confidence inference phải là số.")
                x_min, y_min, x_max, y_max, confidence = (float(value) for value in values)
                if not all(math.isfinite(value) for value in (x_min, y_min, x_max, y_max, confidence)):
                    raise ValueError("Box và confidence inference phải là số hữu hạn.")
                if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
                    raise ValueError("Box inference phải nằm trong pixel bounds của ảnh.")
                if not 0 <= confidence <= 1:
                    raise ValueError("Confidence inference phải nằm trong khoảng 0 đến 1.")
                annotations.append({
                    "id": str(uuid.uuid4()), "class_id": class_id,
                    "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max,
                    "confidence": confidence, "source": "ai", "review_status": "needs_review",
                    "source_model_id": source_model_id, "checkpoint_sha256": checkpoint_sha256,
                })
            prepared.append({
                "image_path": image_path, "image_file": image_file, "fingerprint": fingerprint,
                "predictions": annotations, "skipped_large_objects": skipped_large_objects,
            })

        now = datetime.now(timezone.utc).isoformat()
        with connection:
            # Recheck bytes at the commit boundary so changed inputs never receive stale boxes.
            committed = []
            for item in prepared:
                if hashlib.sha256(item["image_file"].read_bytes()).hexdigest() != item["fingerprint"]:
                    skipped_changed += 1
                else:
                    committed.append(item)
            for item in committed:
                image_path = item["image_path"]
                annotations = item["predictions"]
                if replace:
                    _clear_image_labels(connection, image_path)
                if annotations:
                    connection.executemany(
                        """INSERT INTO annotations(
                            annotation_id, image_path, class_id, x_min, y_min, x_max, y_max,
                            confidence, source, review_status, source_model_id, checkpoint_sha256
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        [(
                            annotation["id"], image_path, annotation["class_id"], annotation["x_min"],
                            annotation["y_min"], annotation["x_max"], annotation["y_max"],
                            annotation["confidence"], "ai", "needs_review", source_model_id, checkpoint_sha256,
                        ) for annotation in annotations],
                    )
                elif item["skipped_large_objects"] == 0:
                    connection.execute(
                        """INSERT INTO ai_negative_candidates(
                            candidate_id, image_path, source_model_id, checkpoint_sha256,
                            image_fingerprint, review_status, created_at, reviewed_at
                        ) VALUES(?, ?, ?, ?, ?, 'needs_review', ?, NULL)""",
                        (str(uuid.uuid4()), image_path, source_model_id, checkpoint_sha256, item["fingerprint"], now),
                    )
                    if not connection.execute(
                        "SELECT 1 FROM annotations WHERE image_path = ? AND review_status != 'rejected' LIMIT 1",
                        (image_path,),
                    ).fetchone():
                        connection.execute("UPDATE images SET status = 'ready' WHERE path = ?", (image_path,))
                else:
                    _record_inference_attempt(
                        connection, image_path, source_model_id, checkpoint_sha256,
                        item["fingerprint"], item["skipped_large_objects"], now,
                    )
            if committed:
                connection.execute(
                    "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?)", (now,)
                )
        return {
            "processed_images": len(committed),
            "images_with_detections": sum(bool(item["predictions"]) for item in committed),
            "candidate_negative_count": sum(
                not item["predictions"] and item["skipped_large_objects"] == 0 for item in committed
            ),
            "annotation_count": sum(len(item["predictions"]) for item in committed),
            "skipped_large_objects": sum(item["skipped_large_objects"] for item in committed),
            "skipped_changed": skipped_changed,
            "skipped_duplicate": skipped_duplicate,
        }
    except sqlite3.DatabaseError as error:
        raise ValueError("Không lưu được gợi ý inference theo lô: {0}".format(error)) from error
    finally:
        connection.close()


def review_ai_negative_candidate(
    path_value: str,
    candidate_id: str,
    action: str,
    image_fingerprint: str | None = None,
) -> Dict[str, Any]:
    if action not in {"confirmed_negative", "rejected"}:
        raise ValueError("Thao tác review candidate không hợp lệ.")
    path = Path(path_value).expanduser().resolve(strict=True)
    if path.suffix.lower() != ".ffproj" or not path.is_file() or not _is_frameforge_project(path):
        raise ValueError("Hãy chọn một tệp dự án FrameForge .ffproj hợp lệ.")
    connection = _connect(path)
    try:
        _migrate(connection)
        candidate = connection.execute(
            "SELECT * FROM ai_negative_candidates WHERE candidate_id = ?", (candidate_id,)
        ).fetchone()
        if candidate is None:
            raise ValueError("Candidate không còn trong dự án.")
        if candidate["review_status"] != "needs_review":
            raise ValueError("Candidate này đã được review.")
        image_path = Path(candidate["image_path"]).expanduser().resolve(strict=True)
        if action == "confirmed_negative":
            if image_fingerprint != candidate["image_fingerprint"]:
                raise ValueError("Ảnh preview không khớp với candidate; không thể xác nhận ảnh âm tính.")
            if hashlib.sha256(image_path.read_bytes()).hexdigest() != candidate["image_fingerprint"]:
                raise ValueError("Ảnh đã thay đổi kể từ inference. Hãy chạy lại inference trên ảnh mới.")
            if connection.execute(
                "SELECT 1 FROM annotations WHERE image_path = ? AND review_status != 'rejected' LIMIT 1",
                (str(image_path),),
            ).fetchone():
                raise ValueError("Ảnh đang có box. Không thể xác nhận ảnh này là âm tính.")
            if connection.execute(
                "SELECT 1 FROM ai_negative_candidates WHERE image_path = ? AND review_status = 'needs_review' AND candidate_id != ? LIMIT 1",
                (str(image_path), candidate_id),
            ).fetchone():
                raise ValueError("Hãy review các candidate khác của ảnh trước.")
        now = datetime.now(timezone.utc).isoformat()
        with connection:
            connection.execute(
                "UPDATE ai_negative_candidates SET review_status = ?, reviewed_at = ? WHERE candidate_id = ?",
                (action, now, candidate_id),
            )
            if action == "confirmed_negative":
                connection.execute("UPDATE images SET status = 'reviewed' WHERE path = ?", (str(image_path),))
            elif not connection.execute(
                "SELECT 1 FROM annotations WHERE image_path = ? AND review_status != 'rejected' LIMIT 1",
                (str(image_path),),
            ).fetchone():
                connection.execute("UPDATE images SET status = 'ready' WHERE path = ?", (str(image_path),))
            connection.execute(
                "INSERT OR REPLACE INTO project_meta(key, value) VALUES('modified_at', ?)", (now,)
            )
        updated = dict(candidate)
        updated["review_status"] = action
        updated["reviewed_at"] = now
        return {
            "image_path": str(image_path),
            "status": "reviewed" if action == "confirmed_negative" else "ready",
            "negative_candidate": {
                "id": updated["candidate_id"],
                "source_model_id": updated["source_model_id"],
                "checkpoint_sha256": updated["checkpoint_sha256"],
                "image_fingerprint": updated["image_fingerprint"],
                "review_status": updated["review_status"],
                "created_at": updated["created_at"],
                "reviewed_at": updated["reviewed_at"],
            },
        }
    except sqlite3.DatabaseError as error:
        raise ValueError("Không lưu được trạng thái review candidate: {0}".format(error)) from error
    finally:
        connection.close()
