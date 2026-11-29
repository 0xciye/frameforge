import sys
from pathlib import Path

import pytest

ENGINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from frameforge import models
from onnx_fixtures import write_model

HEAD_BODY = {0: "head", 1: "body"}
ONE_BOX = [[[10, 18, 30, 38, 0.9, 0]]]


def test_import_onnx_model_requires_explicit_trust_and_registers_verified_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    source = write_model(tmp_path / "best.onnx", ONE_BOX, input_size=320, names=HEAD_BODY)

    with pytest.raises(ValueError, match="xác nhận bạn tin cậy"):
        models.import_yolo_checkpoint(str(source), False)
    assert models.list_models()["runs"] == []

    imported = models.import_yolo_checkpoint(str(source), True)

    managed = Path(imported["checkpoint_path"])
    assert managed != source
    assert managed.suffix == ".onnx"
    assert managed.parent.parent.name == imported["run_id"]
    assert managed.read_bytes() == source.read_bytes()
    assert imported["display_name"] == source.name
    assert imported["model"] == "YOLO26n"
    assert imported["architecture"] == "yolo26n"
    record = models.verified_checkpoint_record(managed)
    assert record is not None
    assert record["format"] == "onnx"
    assert record["class_names"] == ["head", "body"]
    assert record["requested_imgsz"] == record["effective_imgsz"] == imported["requested_imgsz"] == 320
    assert record["imgsz_source"] == "onnx_input_shape"
    assert record["end2end"] is True
    assert record["origin_sha256"] == imported["checkpoint_sha256"]
    listed = models.list_models()["runs"]
    assert listed[0]["checkpoint_usable"] is True
    assert listed[0]["checkpoint_checksum_matches"] is True


@pytest.mark.parametrize(
    ("description", "architecture", "label"),
    [
        ("Ultralytics YOLO11n model trained on x.yaml", "yolo11n", "YOLO11n"),
        ("Ultralytics YOLOv8s model trained on x.yaml", "yolov8s", "YOLOv8s"),
        ("Ultralytics yc model trained on heavy-dataset/data.yaml", "yc", "YC"),
        ("", "onnx", "ONNX"),
    ],
)
def test_import_names_the_architecture_from_the_export_description(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, description, architecture, label,
):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    source = write_model(tmp_path / "m.onnx", ONE_BOX, names=HEAD_BODY, description=description)

    imported = models.import_yolo_checkpoint(str(source), True)

    assert (imported["architecture"], imported["model"]) == (architecture, label)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"task": "segment"}, "task = detect"),
        ({"task": None}, "task = detect"),
        ({"names": None}, "metadata names"),
        ({"names": {0: "head", 2: "body"}}, "liên tục từ 0"),
        ({"names": {0: "head", 1: "Head"}}, "bị trùng"),
        ({"end2end": False}, "4 \\+ 2 class"),
    ],
)
def test_import_rejects_models_that_are_not_ultralytics_detection_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kwargs, message,
):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    options = {"names": HEAD_BODY, **kwargs}
    source = write_model(tmp_path / "bad.onnx", ONE_BOX, **options)

    with pytest.raises(ValueError, match=message):
        models.import_yolo_checkpoint(str(source), True)

    assert models.list_models()["runs"] == []
    assert not any((models._model_root() / "imported").iterdir())


def test_import_rejects_other_file_types_and_oversized_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"pytorch checkpoint")
    with pytest.raises(ValueError, match=r"\.onnx"):
        models.import_yolo_checkpoint(str(checkpoint), True)

    oversized = tmp_path / "oversized.onnx"
    with oversized.open("wb") as stream:
        stream.truncate(models.MAX_IMPORTED_CHECKPOINT_BYTES + 1)
    with pytest.raises(ValueError, match="không vượt quá 2 GiB"):
        models.import_yolo_checkpoint(str(oversized), True)


def test_import_rejects_managed_copy_changed_during_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from frameforge import onnx_detector

    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    source = write_model(tmp_path / "changing.onnx", ONE_BOX, names=HEAD_BODY)
    original = source.read_bytes()
    real_inspect = onnx_detector.inspect_model

    def mutating_inspect(path, session=None):
        info = real_inspect(path, session)
        Path(path).write_bytes(b"changed during validation")
        return info

    monkeypatch.setattr(onnx_detector, "inspect_model", mutating_inspect)

    with pytest.raises(ValueError, match="Bản sao model thay đổi"):
        models.import_yolo_checkpoint(str(source), True)

    assert source.read_bytes() == original
    assert models.list_models()["runs"] == []


def test_inference_capabilities_reports_missing_onnxruntime(monkeypatch: pytest.MonkeyPatch):
    from frameforge import onnx_detector

    monkeypatch.setattr(onnx_detector, "available_providers", lambda: [])

    result = models.inference_capabilities()

    assert result["available"] is False
    assert result["missing_packages"] == ["onnxruntime-directml"]
    assert result["preferred_device"] is None


def test_inference_capabilities_refuses_cpu_only_runtime(monkeypatch: pytest.MonkeyPatch):
    from frameforge import onnx_detector

    monkeypatch.setattr(onnx_detector, "available_providers", lambda: ["CPUExecutionProvider"])

    result = models.inference_capabilities()

    assert result["available"] is False
    assert result["preferred_device"] is None
    assert "GPU" in result["gpu_error"]


def test_untrusted_and_legacy_pt_records_are_not_usable_for_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FRAMEFORGE_APP_DATA", str(tmp_path / "app-data"))
    run_dir = tmp_path / "external-run"
    external = write_model(run_dir / "weights" / "model.onnx", ONE_BOX, names=HEAD_BODY)
    legacy = run_dir / "weights" / "best.pt"
    legacy.write_bytes(b"legacy pytorch checkpoint")
    base = {
        "queue_id": "q", "status": "completed", "task": "detect", "requested_imgsz": 64,
        "output_dir": str(run_dir), "class_names": ["head", "body"], "created_at": models._now(),
    }
    models._persist_run({
        **base, "run_id": "external", "source": "external_discovery", "checkpoint_trusted": False, "format": "onnx",
        "checkpoint_path": str(external), "checkpoint_sha256": models._sha256_file(external),
    })
    models._persist_run({
        **base, "run_id": "legacy", "source": "frameforge_import", "checkpoint_trusted": True,
        "architecture": "yolo11n", "checkpoint_path": str(legacy), "checkpoint_sha256": models._sha256_file(legacy),
    })

    assert models.verified_checkpoint_record(external.resolve()) is None
    assert models.verified_checkpoint_record(legacy.resolve()) is None
    # The removed PyTorch import is hidden entirely; the untrusted ONNX record is listed but unusable.
    assert [(run["run_id"], run["checkpoint_usable"]) for run in models.list_models()["runs"]] == [("external", False)]
