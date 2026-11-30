"""Inspect the local edge runtime and optionally time inference on generated frames."""

import argparse
from contextlib import redirect_stdout
import csv
from hashlib import file_digest
from importlib import import_module, metadata
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_WEIGHTS = ROOT / "weights" / "yolov8n.pt"


def inspect_python():
    """Identify the active interpreter and probe the project's venv launcher."""
    current = {"path": sys.executable, "version": sys.version.split()[0], "status": "running"}
    candidate = ROOT / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    venv = {"path": str(candidate), "status": "missing"}
    if candidate.is_file():
        try:
            result = subprocess.run(
                [str(candidate), "-I", "-c", "import sys; print(sys.version.split()[0])"],
                capture_output=True, text=True, timeout=8, check=False,
            )
            if result.returncode == 0:
                venv.update(status="usable", version=result.stdout.strip())
            else:
                venv.update(status="unusable", error=result.stderr.strip() or f"exit {result.returncode}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            venv.update(status="unusable", error=str(exc))
    return {"active": current, "project_venv": venv, "path_python": shutil.which("python")}


def inspect_nvidia():
    """Driver inventory is independent of the Python build's CUDA support."""
    utility = shutil.which("nvidia-smi")
    if utility is None:
        return {"status": "unavailable", "devices": []}
    try:
        result = subprocess.run(
            [utility, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, check=True,
        )
        devices = [
            {"name": name, "driver": driver, "memory_mib": int(memory) if memory.isdigit() else None}
            for name, driver, memory in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
        ]
        return {"status": "ok", "devices": devices}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"status": "failed", "devices": [], "error": str(exc)}


def inspect_packages():
    pins = {
        name: pin
        for requirements in ("requirements.txt", "requirements-deploy.txt")
        for line in (ROOT / requirements).read_text(encoding="utf-8").splitlines()
        if not line.startswith(("#", "-")) and "==" in line
        for name, pin in [line.split("==", maxsplit=1)]
    }
    packages = {}
    for name in ("numpy", "torch", "torchvision", "ultralytics", "opencv-python", "lap"):
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        packages[name] = {
            "installed": installed,
            "pin": pins[name],
            "matches_pin": installed is not None and installed.split("+")[0] == pins[name],
        }
    return packages


def inspect_torch(torch):
    result = {"version": torch.__version__, "built_cuda": torch.version.cuda}
    try:
        cpu = torch.tensor([1.0, 2.0], device="cpu") * 2
        if cpu.tolist() != [2.0, 4.0]:
            raise RuntimeError("CPU tensor returned an unexpected result")
        result["cpu"] = {"status": "ok"}
    except (OSError, RuntimeError) as exc:
        result["cpu"] = {"status": "failed", "error": str(exc)}

    cuda = {"status": "unavailable"}
    try:
        if torch.cuda.is_available():
            cuda["device"] = torch.cuda.get_device_name(0)
            values = torch.tensor([1.0, 2.0], device="cuda:0") * 2
            torch.cuda.synchronize()
            if values.cpu().tolist() != [2.0, 4.0]:
                raise RuntimeError("CUDA tensor returned an unexpected result")
            cuda["status"] = "ok"
        elif torch.version.cuda is None:
            cuda["reason"] = "CPU-only PyTorch build"
        else:
            cuda["reason"] = "CUDA-enabled PyTorch cannot see a usable CUDA device"
    except (OSError, RuntimeError, AssertionError) as exc:
        cuda.update(status="failed", error=str(exc))
    result["cuda"] = cuda
    return result


def inspect_bytetrack():
    """Verify the lap binary and import the same tracker used by the worker."""
    try:
        lap = import_module("lap")
        numpy = import_module("numpy")
        _, columns, _ = lap.lapjv(numpy.array([[0.0, 1.0], [1.0, 0.0]]))
        if columns.tolist() != [0, 1]:
            raise RuntimeError("lap.lapjv returned an unexpected assignment")
        import_module("ultralytics.trackers.byte_tracker").BYTETracker
        return {"status": "ok"}
    except ModuleNotFoundError as exc:
        return {"status": "unavailable", "error": str(exc)}
    except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as exc:
        return {"status": "failed", "error": str(exc)}


def inspect_checkpoint(path):
    record = {"path": str(path), "status": "missing"}
    if path.is_file():
        try:
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            record.update(status="ok", size_bytes=path.stat().st_size, sha256=digest)
        except OSError as exc:
            record.update(status="failed", error=str(exc))
    return record


def measure_inference(path, frames, mode, torch):
    from backend.vision.models import YOLOWorker
    import numpy as np

    worker = YOLOWorker(str(path), "edge_readiness", classes=[0], track=mode == "track")
    start = time.perf_counter()
    if not worker.load():
        raise RuntimeError(worker.load_error or "person detector could not load local weights")
    load_ms = (time.perf_counter() - start) * 1000
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    worker.predict(frame)
    if worker.device == "cuda":
        torch.cuda.synchronize()

    samples = []
    counts = []
    for _ in range(frames):
        start = time.perf_counter()
        detections = worker.predict(frame)
        if worker.device == "cuda":
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
        counts.append(len(detections))
    return {
        "status": "ok", "mode": mode, "device": worker.device, "frame_size": [640, 480],
        "source": "generated blank frames", "warmup_frames": 1, "timed_frames": frames,
        "load_ms": round(load_ms, 3), "median_ms": round(median(samples), 3),
        "p95_ms": round(sorted(samples)[math.ceil(0.95 * frames) - 1], 3),
        "detections_per_frame": counts,
    }


def collect_report(weights, inference, frames):
    packages = inspect_packages()
    try:
        torch = import_module("torch")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        torch = None
        pytorch = {"status": "unavailable", "error": str(exc),
                   "cpu": {"status": "unavailable"}, "cuda": {"status": "unavailable"}}
    else:
        pytorch = inspect_torch(torch)
    bytetrack = inspect_bytetrack()
    checkpoints = {
        "person": inspect_checkpoint(weights),
        "traffic": inspect_checkpoint(ROOT / "weights" / "yolov8s.pt"),
    }
    measurement = {"status": "not_requested"}
    if inference:
        reason = None
        if checkpoints["person"]["status"] != "ok":
            reason = "local person checkpoint is unavailable"
        elif pytorch["cpu"]["status"] != "ok":
            reason = "PyTorch is unavailable or its CPU check failed"
        elif inference == "track" and bytetrack["status"] != "ok":
            reason = "ByteTrack preflight failed"
        if reason:
            measurement = {"status": "skipped", "mode": inference, "reason": reason}
        else:
            try:
                measurement = measure_inference(weights, frames, inference, torch)
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                measurement = {"status": "failed", "mode": inference, "error": str(exc)}

    return {
        "python": inspect_python(), "nvidia": inspect_nvidia(), "packages": packages,
        "pytorch": pytorch, "bytetrack": bytetrack, "checkpoints": checkpoints,
        "inference": measurement,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="local person checkpoint")
    parser.add_argument("--inference", choices=("detect", "track"), help="time the requested worker mode")
    parser.add_argument("--frames", type=int, default=5, help="number of frames to time after warmup")
    parser.add_argument("--require-cuda", action="store_true", help="fail if the CUDA tensor check fails")
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error("--frames must be positive")
    weights = args.weights.resolve()
    if weights.suffix.lower() != ".pt":
        parser.error("--weights must be a local .pt checkpoint")

    with TemporaryDirectory(prefix="crowdguard-edge-") as config, redirect_stdout(sys.stderr):
        os.environ.update(YOLO_CONFIG_DIR=config, YOLO_AUTOINSTALL="False", YOLO_OFFLINE="True",
                          YOLO_VERBOSE="False", HF_HUB_OFFLINE="1")
        report = collect_report(weights, args.inference, args.frames)
    print(json.dumps(report, indent=2, allow_nan=False))
    failed = (args.inference and report["inference"]["status"] != "ok"
              or args.require_cuda and report["pytorch"]["cuda"]["status"] != "ok")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
