import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_edge


def test_yolo_uses_visible_cuda_by_default_and_accepts_overrides(monkeypatch):
    from backend.vision.model_manager import resolve_device, torch

    monkeypatch.delenv("CROWD_VISION_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device() == "cuda:0"
    assert resolve_device("cuda:1") == "cuda:1"
    monkeypatch.setenv("CROWD_VISION_DEVICE", "cpu")
    assert resolve_device() == "cpu"
    monkeypatch.delenv("CROWD_VISION_DEVICE")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device() == "cpu"


def test_checkpoint_hashes_local_bytes(tmp_path):
    path = tmp_path / "detector.pt"
    assert check_edge.inspect_checkpoint(path)["status"] == "missing"
    path.write_bytes(b"abc")
    assert check_edge.inspect_checkpoint(path) == {
        "path": str(path),
        "status": "ok",
        "size_bytes": 3,
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    }


def test_missing_lap_keeps_tracker_unavailable(monkeypatch):
    def load(name):
        assert name == "lap"
        raise ModuleNotFoundError("missing lap")

    monkeypatch.setattr(check_edge, "import_module", load)
    assert check_edge.inspect_bytetrack() == {"status": "unavailable", "error": "missing lap"}


def test_cuda_probe_distinguishes_cpu_only_and_failed_kernel():
    class Tensor(SimpleNamespace):
        def __mul__(self, scalar):
            return Tensor(values=[value * scalar for value in self.values])

        def tolist(self):
            return self.values

    def tensor(values, *, device):
        if device.startswith("cuda"):
            raise RuntimeError("kernel failed")
        return Tensor(values=values)

    torch = SimpleNamespace(
        __version__="2.11.0+cpu",
        version=SimpleNamespace(cuda=None),
        tensor=tensor,
        cuda=SimpleNamespace(
            is_available=lambda: False, device_count=lambda: 1,
            get_device_properties=lambda _: SimpleNamespace(
                name="test GPU", major=8, minor=9, total_memory=8 * 1024 ** 3,
            ),
        ),
    )
    result = check_edge.inspect_torch(torch)
    assert result["cpu"]["status"] == "ok"
    assert result["cuda"] == {
        "status": "unavailable", "index": 0, "devices": [], "reason": "CPU-only PyTorch build",
    }
    torch.version.cuda = "12.8"
    torch.cuda.is_available = lambda: True
    cuda = check_edge.inspect_torch(torch)["cuda"]
    assert cuda == {
        "device": "test GPU", "status": "failed", "index": 0, "error": "kernel failed",
        "devices": [{"index": 0, "name": "test GPU", "compute_capability": [8, 9], "memory_mib": 8192}],
    }


def test_cuda_probe_uses_requested_visible_index():
    calls = []

    class Tensor:
        def __mul__(self, scalar):
            assert scalar == 2
            return self

        def cpu(self):
            return self

        def tolist(self):
            return [2.0, 4.0]

    def tensor(values, *, device):
        calls.append(device)
        return Tensor()

    torch = SimpleNamespace(
        __version__="2.11.0+cu128", version=SimpleNamespace(cuda="12.8"), tensor=tensor,
        cuda=SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 2, synchronize=calls.append,
            get_device_properties=lambda index: SimpleNamespace(
                name=f"GPU {index}", major=8, minor=9, total_memory=8 * 1024 ** 3,
            ),
        ),
    )

    cuda = check_edge.inspect_torch(torch, 1)["cuda"]
    assert cuda["status"] == "ok" and cuda["device"] == "GPU 1"
    assert [gpu["name"] for gpu in cuda["devices"]] == ["GPU 0", "GPU 1"]
    assert calls == ["cpu", "cuda:1", "cuda:1"]

    unavailable = check_edge.inspect_torch(torch, 2)["cuda"]
    assert unavailable["status"] == "failed" and "visible CUDA device range" in unavailable["error"]


@pytest.mark.parametrize("configured, requested, require_cuda, selected, probe_index", [
    (" CPU ", "auto", False, "cpu", 0),
    ("cpu", "auto", True, "cpu", 0),
    ("cpu", "cuda:1", True, "cuda:1", 1),
    ("cuda:1", "auto", True, "cuda:1", 1),
    ("wrong", "cpu", False, "cpu", 0),
])
def test_edge_report_matches_application_placement_and_allows_explicit_override(
        monkeypatch, tmp_path, configured, requested, require_cuda, selected, probe_index):
    from backend.vision.model_manager import torch

    monkeypatch.setenv("CROWD_VISION_DEVICE", configured)
    monkeypatch.setenv("ENABLE_VISION", "yes")
    monkeypatch.setenv("CROWDGUARD_CAMERA_REGISTRY", "fixture-registry.json")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(check_edge, "ROOT", tmp_path)
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / ".live-vlm").write_text("cuda\n", encoding="ascii")
    checkpoint = tmp_path / "weights" / "detector.pt"
    checkpoint.write_bytes(b"fixture")
    monkeypatch.setattr(check_edge, "inspect_packages", lambda: {})
    monkeypatch.setattr(check_edge, "installed_version", lambda name: "fixture-version" if name == "onnxruntime-gpu" else None)
    monkeypatch.setattr(check_edge, "inspect_python", lambda: {})
    monkeypatch.setattr(check_edge, "inspect_nvidia", lambda: {})
    monkeypatch.setattr(check_edge, "inspect_bytetrack", lambda: {"status": "ok"})

    def tensor_probe(runtime, index):
        assert runtime is torch and index == probe_index
        return {"cpu": {"status": "ok"}, "cuda": {"status": "ok"}}

    def measure(path, frames, mode, runtime, *, device, image, video):
        assert path == checkpoint and frames == 2 and mode == "track" and runtime is torch
        assert device == selected
        return {"status": "ok", "device": device}

    monkeypatch.setattr(check_edge, "inspect_torch", tensor_probe)
    monkeypatch.setattr(check_edge, "measure_inference", measure)
    report = check_edge.collect_report(checkpoint, "track", 2, device=requested, require_cuda=require_cuda)

    placement = report["placement"]
    assert placement["vision_profile"] == "external_publishers"
    assert placement["application_yolo_device"] == (None if configured == "wrong" else configured.strip().lower())
    assert placement["selected_test_device"] == selected
    assert placement["cuda_tensor_status"] == "ok"
    assert placement["bytetrack_association_device"] == placement["simulation_device"] == "cpu"
    assert placement["smolvlm2"] == {"status": "configured", "configured_device": "cuda"}
    assert placement["metric_depth"] == {"onnxruntime_gpu": "fixture-version", "onnxruntime_cpu": None}
    if require_cuda and selected == "cpu":
        assert report["inference"]["status"] == "skipped"
        assert report["inference"]["reason"] == "The configured YOLO device is not CUDA"
    else:
        assert report["inference"] == {"status": "ok", "device": selected}


def test_inference_uses_generated_frames_and_cuda_synchronization(monkeypatch):
    calls = []

    class Worker:
        def __init__(self, path, name, *, classes, track, device):
            assert Path(path).name == "detector.pt"
            assert classes == [0] and track
            assert device == "cuda:1"
            self.model = SimpleNamespace(predictor=SimpleNamespace(device=device))

        def load(self):
            return True

        def predict(self, frame):
            calls.append(frame.shape)
            assert frame.dtype.name == "uint8" and not frame.any()
            return []

    monkeypatch.setitem(sys.modules, "backend.vision.models", SimpleNamespace(YOLOWorker=Worker))
    torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=calls.append))
    result = check_edge.measure_inference(Path("detector.pt"), 2, "track", torch, device="cuda:1")
    assert calls == [(480, 640, 3), "cuda:1"] * 3
    assert result["timed_frames"] == 2 and result["detections_per_frame"] == [0, 0]
    assert result["device"] == "cuda:1"
    assert not result["persistent_track_observed"]
    assert result["status"] == "ok"
    assert result["p95_ms"] >= result["median_ms"] >= 0


@pytest.mark.parametrize("mode, detections, status, error", [
    ("detect", [[], [], []], "failed", "No people were detected in timed frames"),
    ("detect", [[], [{}], []], "ok", None),
    ("track", [[{"track_id": "person"}]] * 3, "ok", None),
    ("track", [[{"track_id": person}] for person in ("one", "two", "three")],
     "failed", "No track ID persisted across consecutive frames"),
])
def test_local_image_requires_detections_and_stable_tracks(monkeypatch, mode, detections, status, error):
    fixture = np.zeros((32, 64, 3), dtype=np.uint8)
    predictions = iter(detections)

    class Worker:
        def __init__(self, path, name, *, classes, track, device):
            assert track == (mode == "track")
            self.model = SimpleNamespace(predictor=SimpleNamespace(device=device))

        def load(self):
            return True

        def predict(self, frame):
            assert frame is fixture
            return next(predictions)

    monkeypatch.setitem(sys.modules, "backend.vision.models", SimpleNamespace(YOLOWorker=Worker))
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(imread=lambda _: fixture))
    result = check_edge.measure_inference(Path("detector.pt"), 2, mode, None,
                                          device="cpu", image=Path("people.jpg"))

    assert result["status"] == status
    assert result.get("error") == error
    assert result["frame_size"] == [64, 32]
    if mode == "track":
        assert result["persistent_track_observed"] == (status == "ok")
        assert result["tracker_association_device"] == "cpu"


def test_cli_sets_offline_options_and_returns_requested_failure(monkeypatch, capsys):
    for key in ("YOLO_CONFIG_DIR", "YOLO_AUTOINSTALL", "YOLO_OFFLINE", "YOLO_VERBOSE", "HF_HUB_OFFLINE"):
        monkeypatch.setenv(key, "fixture")

    def collect(path, inference, frames, *, device, require_cuda, image, video):
        assert inference == "track" and frames == 5
        assert device == "cuda:1" and require_cuda
        assert image == Path("people.jpg").resolve() and video is None
        assert path == check_edge.DEFAULT_WEIGHTS
        assert os.environ["YOLO_AUTOINSTALL"] == "False"
        assert os.environ["YOLO_OFFLINE"] == "True"
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert Path(os.environ["YOLO_CONFIG_DIR"]).is_dir()
        print("third-party status")
        return {"inference": {"status": "skipped"}, "pytorch": {"cuda": {"status": "unavailable"}}}

    monkeypatch.setattr(check_edge, "collect_report", collect)
    assert check_edge.main(["--inference", "track", "--require-cuda", "--device", "cuda:1",
                            "--image", "people.jpg"]) == 1
    output = capsys.readouterr()
    assert json.loads(output.out)["inference"]["status"] == "skipped"
    assert "third-party status" in output.err
