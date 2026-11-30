import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from scripts import check_edge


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
        cuda=SimpleNamespace(is_available=lambda: False, get_device_name=lambda _: "test GPU"),
    )
    result = check_edge.inspect_torch(torch)
    assert result["cpu"]["status"] == "ok"
    assert result["cuda"] == {"status": "unavailable", "reason": "CPU-only PyTorch build"}
    torch.version.cuda = "12.8"
    torch.cuda.is_available = lambda: True
    assert check_edge.inspect_torch(torch)["cuda"] == {
        "device": "test GPU", "status": "failed", "error": "kernel failed",
    }


def test_inference_uses_generated_frames_and_cuda_synchronization(monkeypatch):
    calls = []

    class Worker:
        device = "cuda"

        def __init__(self, path, name, *, classes, track):
            assert Path(path).name == "detector.pt"
            assert classes == [0] and track

        def load(self):
            return True

        def predict(self, frame):
            calls.append(frame.shape)
            assert frame.dtype.name == "uint8" and not frame.any()
            return []

    def synchronize():
        calls.append("sync")

    monkeypatch.setitem(sys.modules, "backend.vision.models", SimpleNamespace(YOLOWorker=Worker))
    torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=synchronize))
    result = check_edge.measure_inference(Path("detector.pt"), 2, "track", torch)
    assert calls == [(480, 640, 3), "sync"] * 3
    assert result["timed_frames"] == 2 and result["detections_per_frame"] == [0, 0]
    assert result["status"] == "ok"
    assert result["p95_ms"] >= result["median_ms"] >= 0


def test_cli_sets_offline_options_and_returns_requested_failure(monkeypatch, capsys):
    for key in ("YOLO_CONFIG_DIR", "YOLO_AUTOINSTALL", "YOLO_OFFLINE", "YOLO_VERBOSE", "HF_HUB_OFFLINE"):
        monkeypatch.setenv(key, "fixture")

    def collect(path, inference, frames):
        assert inference == "track" and frames == 5
        assert path == check_edge.DEFAULT_WEIGHTS
        assert os.environ["YOLO_AUTOINSTALL"] == "False"
        assert os.environ["YOLO_OFFLINE"] == "True"
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert Path(os.environ["YOLO_CONFIG_DIR"]).is_dir()
        print("third-party status")
        return {"inference": {"status": "skipped"}, "pytorch": {"cuda": {"status": "unavailable"}}}

    monkeypatch.setattr(check_edge, "collect_report", collect)
    assert check_edge.main(["--inference", "track", "--require-cuda"]) == 1
    output = capsys.readouterr()
    assert json.loads(output.out)["inference"]["status"] == "skipped"
    assert "third-party status" in output.err
