"""Tests for the opt-in YOLO26n-P2 CrowdHuman dense-crowd detection mode."""

import asyncio
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("torch")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

import download_models
from backend import main
from backend.model_checkpoints import (
    CROWDHUMAN_REPO,
    CROWDHUMAN_REVISION,
    CROWDHUMAN_SHA256,
    CROWDHUMAN_SOURCE_FILENAME,
    CROWDHUMAN_WEIGHTS,
    DEFAULT_YOLO_SHA256,
    crowd_worker_options,
    get_crowd_model_spec,
)
from backend.vision import models
from backend.vision.pipeline import VisionPipeline
from scripts import check_edge, export_vision


def test_crowd_model_specs_and_worker_options(tmp_path):
    default_spec = get_crowd_model_spec("default", weights_dir=tmp_path)
    assert default_spec["path"] == tmp_path / "yolov8n.pt"
    assert default_spec["non_commercial"] is False
    assert crowd_worker_options("default") == {}

    crowdhuman_spec = get_crowd_model_spec("crowdhuman", weights_dir=tmp_path)
    assert crowdhuman_spec["path"] == tmp_path / CROWDHUMAN_WEIGHTS.name
    assert crowdhuman_spec["non_commercial"] is True
    assert crowdhuman_spec["image_size"] == 640
    assert crowdhuman_spec["iou"] == 0.7
    assert crowdhuman_spec["max_det"] == 700
    assert crowd_worker_options("crowdhuman") == {"image_size": 640, "iou": 0.7, "max_det": 700}
    assert crowd_worker_options(tmp_path / CROWDHUMAN_WEIGHTS.name) == {"image_size": 640, "iou": 0.7, "max_det": 700}
    assert crowd_worker_options(tmp_path / "custom.pt") == {}

    with pytest.raises(ValueError, match="Unsupported crowd model mode"):
        get_crowd_model_spec("unknown")


def test_download_crowdhuman_fetches_pinned_revision_and_verifies(tmp_path, monkeypatch):
    payload = b"crowdhuman fixture weights"
    digest = sha256(payload).hexdigest()
    source = tmp_path / "hf_cache" / CROWDHUMAN_SOURCE_FILENAME
    source.parent.mkdir()
    source.write_bytes(payload)
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    calls = []

    def fake_hf_download(*, repo_id, filename, revision):
        calls.append((repo_id, filename, revision))
        return str(source)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=fake_hf_download))
    monkeypatch.setattr(download_models, "CROWDHUMAN_SHA256", digest)

    published = download_models.download_crowdhuman(weights_dir)
    assert published == weights_dir / CROWDHUMAN_WEIGHTS.name
    assert published.read_bytes() == payload
    assert calls == [(CROWDHUMAN_REPO, CROWDHUMAN_SOURCE_FILENAME, CROWDHUMAN_REVISION)]

    # Cached valid checkpoint is reused without touching Hugging Face again.
    download_models.download_crowdhuman(weights_dir)
    assert len(calls) == 1

    # Corrupt checkpoint is rejected cleanly.
    published.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="published SHA-256"):
        download_models.download_crowdhuman(weights_dir)


def test_download_crowdhuman_rejects_bad_download_before_publishing(tmp_path, monkeypatch):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"unexpected bytes")
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(hf_hub_download=lambda **_: str(bad)),
    )
    with pytest.raises(ValueError, match="published SHA-256"):
        download_models.download_crowdhuman(weights_dir)
    assert list(weights_dir.iterdir()) == []


def test_download_models_cli_supports_with_crowdhuman(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(download_models, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(download_models, "download_checkpoint", lambda path, digest: calls.append(("yolo", path.name)))
    monkeypatch.setattr(download_models, "download_crowdhuman", lambda dir_path: calls.append(("crowdhuman", dir_path)))
    monkeypatch.setattr(sys, "argv", ["download_models.py", "--with-crowdhuman"])

    download_models.main()
    assert calls == [
        ("yolo", "yolov8n.pt"),
        ("yolo", "yolov8s.pt"),
        ("crowdhuman", tmp_path),
    ]


def test_yolo_worker_verifies_crowdhuman_checksum_and_forwards_inference_options(tmp_path, monkeypatch):
    payload = b"verified crowdhuman"
    digest = sha256(payload).hexdigest()
    monkeypatch.setattr(models, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(models, "model_manager", SimpleNamespace(
        device="cpu",
        register=lambda *a, **kw: None,
        load_model=lambda name, loader, *, model_bytes: loader(),
        unload_model=lambda name, fn: fn(),
        record_inference=lambda *a: None,
    ))
    monkeypatch.setattr(models, "expected_yolo_sha256", lambda name: digest if name == CROWDHUMAN_WEIGHTS.name else None)
    monkeypatch.setitem(sys.modules, "lap", SimpleNamespace())

    path = tmp_path / CROWDHUMAN_WEIGHTS.name
    path.write_bytes(b"wrong")
    worker = models.YOLOWorker(str(path), "crowd", classes=[0], track=True, image_size=640, iou=0.7, max_det=700)
    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=lambda *_: pytest.fail("Loaded unverified CrowdHuman weights")),
    )
    assert worker.load() is False
    assert CROWDHUMAN_WEIGHTS.name in worker.load_error

    recorded = {}

    class StubYOLO:
        names = {0: "person"}

        def to(self, device):
            recorded["device"] = device

        def track(self, frame, **kwargs):
            recorded["track_kwargs"] = kwargs
            return []

    path.write_bytes(payload)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda p: StubYOLO()))
    assert worker.load() is True
    assert worker.predict(np.zeros((32, 32, 3), dtype=np.uint8)) == []
    assert recorded["track_kwargs"]["imgsz"] == 640
    assert recorded["track_kwargs"]["iou"] == 0.7
    assert recorded["track_kwargs"]["max_det"] == 700
    assert recorded["track_kwargs"]["tracker"] == "bytetrack.yaml"

    worker.unload()
    assert worker.loaded is False and worker.model is None


def test_pipeline_switches_crowd_model_and_enforces_guards(tmp_path, monkeypatch):
    from backend.vision import pipeline as vision_module

    default_bytes = b"default-yolo"
    crowdhuman_bytes = b"crowdhuman-yolo"
    (tmp_path / "yolov8n.pt").write_bytes(default_bytes)
    ch_path = tmp_path / CROWDHUMAN_WEIGHTS.name
    ch_path.write_bytes(crowdhuman_bytes)

    monkeypatch.setattr(vision_module, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(
        "backend.model_checkpoints.DEFAULT_YOLO_SHA256",
        {"yolov8n.pt": sha256(default_bytes).hexdigest(), "yolov8s.pt": DEFAULT_YOLO_SHA256["yolov8s.pt"]},
    )
    monkeypatch.setattr("backend.model_checkpoints.CROWDHUMAN_SHA256", sha256(crowdhuman_bytes).hexdigest())
    monkeypatch.setattr(
        "backend.model_checkpoints.CROWD_MODEL_SPECS",
        {
            "default": {
                **get_crowd_model_spec("default", weights_dir=tmp_path),
                "sha256": sha256(default_bytes).hexdigest(),
            },
            "crowdhuman": {
                **get_crowd_model_spec("crowdhuman", weights_dir=tmp_path),
                "sha256": sha256(crowdhuman_bytes).hexdigest(),
            },
        },
    )

    pipeline = VisionPipeline(
        calibration_path=tmp_path / "calibration.json",
        include_traffic=False,
        include_scene_descriptions=False,
    )
    try:
        assert pipeline.crowd_model == "default"
        assert pipeline.workers["crowd"].image_size is None

        unloaded = []
        pipeline.workers["crowd"].unload = lambda: unloaded.append("default")
        status = pipeline.set_crowd_model("crowdhuman")
        assert unloaded == ["default"]
        assert status["mode"] == "crowdhuman"
        assert pipeline.workers["crowd"].image_size == 640
        assert pipeline.workers["crowd"].iou == 0.7
        assert pipeline.workers["crowd"].max_det == 700

        pipeline.running = True
        with pytest.raises(RuntimeError, match="Stop local capture or replay"):
            pipeline.set_crowd_model("default")
        pipeline.running = False

        ch_path.unlink()
        missing = pipeline.crowd_model_status()
        ch_entry = next(m for m in missing["modes"] if m["mode"] == "crowdhuman")
        assert ch_entry["available"] is False and ch_entry["verified"] is False
        assert "download_models.py --with-crowdhuman" in ch_entry["error"]

        with pytest.raises(ValueError, match="download_models.py --with-crowdhuman"):
            pipeline.set_crowd_model("crowdhuman")

        back = pipeline.set_crowd_model("default")
        assert back["mode"] == "default"
    finally:
        pipeline.executor.shutdown()


def test_api_crowd_model_endpoints_and_capture_lock(tmp_path, monkeypatch):
    from backend.vision import pipeline as vision_module

    default_bytes = b"default-yolo"
    crowdhuman_bytes = b"crowdhuman-yolo"
    (tmp_path / "yolov8n.pt").write_bytes(default_bytes)
    (tmp_path / CROWDHUMAN_WEIGHTS.name).write_bytes(crowdhuman_bytes)

    monkeypatch.setattr(vision_module, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(
        "backend.model_checkpoints.CROWD_MODEL_SPECS",
        {
            "default": {
                **get_crowd_model_spec("default", weights_dir=tmp_path),
                "sha256": sha256(default_bytes).hexdigest(),
            },
            "crowdhuman": {
                **get_crowd_model_spec("crowdhuman", weights_dir=tmp_path),
                "sha256": sha256(crowdhuman_bytes).hexdigest(),
            },
        },
    )

    pipeline = VisionPipeline(
        calibration_path=tmp_path / "calibration.json",
        include_traffic=False,
        include_scene_descriptions=False,
    )
    monkeypatch.setattr(main, "vision_pipeline", pipeline)
    monkeypatch.setattr(main, "vision_task", None)
    monkeypatch.setattr(main, "vision_lock", asyncio.Lock())
    monkeypatch.setattr(main, "camera_registry", None)
    monkeypatch.setattr(main, "ENABLE_VISION", True)

    client = TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 5000))
    try:
        current = client.get("/api/vision/crowd-model").json()
        assert current["mode"] == "default"
        assert {m["mode"] for m in current["modes"]} == {"default", "crowdhuman"}

        selected = client.post("/api/vision/crowd-model", json={"mode": "crowdhuman"})
        assert selected.status_code == 200
        assert selected.json()["status"] == "selected"
        assert selected.json()["mode"] == "crowdhuman"

        status = client.get("/api/vision/status").json()
        assert status["crowd_model"]["mode"] == "crowdhuman"

        assert client.post("/api/vision/crowd-model", json={"mode": "invalid"}).status_code == 422

        monkeypatch.setattr(main, "vision_task", SimpleNamespace(done=lambda: False))
        assert client.post("/api/vision/crowd-model", json={"mode": "default"}).status_code == 409
        monkeypatch.setattr(main, "vision_task", None)

        monkeypatch.setattr(main, "ENABLE_VISION", False)
        assert client.get("/api/vision/crowd-model").json() == main.DISABLED_VISION_MSG
        assert client.post("/api/vision/crowd-model", json={"mode": "default"}).json() == main.DISABLED_VISION_MSG
    finally:
        pipeline.executor.shutdown()


def test_cli_tools_support_crowdhuman_mode(tmp_path, monkeypatch, capsys):
    captured = {}

    def fake_collect(weights, inference, frames, *, device, require_cuda, image, video):
        captured["check_edge_weights"] = weights
        return {"inference": {"status": "ok"}, "pytorch": {"cuda": {"status": "ok"}}}

    monkeypatch.setattr(check_edge, "ROOT", tmp_path)
    monkeypatch.setattr(check_edge, "collect_report", fake_collect)
    assert check_edge.main(["--crowd-model", "crowdhuman"]) == 0
    assert captured["check_edge_weights"] == (tmp_path / "weights" / CROWDHUMAN_WEIGHTS.name).resolve()
    capsys.readouterr()

    # export_mot forwards CrowdHuman inference settings when using crowdhuman weights
    img = tmp_path / "000001.jpg"
    cv2.imwrite(str(img), np.zeros((16, 16, 3), dtype=np.uint8))
    worker_calls = {}

    class FakeWorker:
        def __init__(self, path, task, **kwargs):
            worker_calls["path"] = path
            worker_calls["kwargs"] = kwargs
            self.load_error = None

        def load(self):
            return True

        def predict(self, _frame):
            return []

    monkeypatch.setattr(export_vision, "YOLOWorker", FakeWorker)
    out = tmp_path / "tracks.txt"
    with out.open("w", encoding="utf-8") as stream:
        export_vision.export_mot(tmp_path, tmp_path / CROWDHUMAN_WEIGHTS.name, stream)
    assert Path(worker_calls["path"]).name == CROWDHUMAN_WEIGHTS.name
    assert worker_calls["kwargs"] == {
        "classes": [0],
        "track": True,
        "image_size": 640,
        "iou": 0.7,
        "max_det": 700,
    }
