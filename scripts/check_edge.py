"""Inspect the local edge runtime and optionally verify inference on local frames."""

import argparse
from contextlib import contextmanager, redirect_stdout
import csv
from hashlib import file_digest
from importlib import import_module, metadata
from itertools import repeat
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.model_checkpoints import (
    CROWD_MODEL_SPECS,
    CROWDHUMAN_WEIGHTS,
    crowd_worker_options,
    get_crowd_model_spec,
)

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
            [utility, "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, check=True,
        )
        devices = [
            {"index": int(index), "name": name, "driver": driver,
             "memory_mib": int(memory) if memory.isdigit() else None}
            for index, name, driver, memory in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
        ]
        return {"status": "ok", "devices": devices}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"status": "failed", "devices": [], "error": (getattr(exc, "stderr", None) or str(exc)).strip()}


def installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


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
        installed = installed_version(name)
        packages[name] = {
            "installed": installed,
            "pin": pins[name],
            "matches_pin": installed is not None and installed.split("+")[0] == pins[name],
        }
    return packages


def inspect_torch(torch, cuda_index=0):
    result = {"version": torch.__version__, "built_cuda": torch.version.cuda}
    try:
        cpu = torch.tensor([1.0, 2.0], device="cpu") * 2
        if cpu.tolist() != [2.0, 4.0]:
            raise RuntimeError("CPU tensor returned an unexpected result")
        result["cpu"] = {"status": "ok"}
    except (OSError, RuntimeError) as exc:
        result["cpu"] = {"status": "failed", "error": str(exc)}

    cuda = {"status": "unavailable", "index": cuda_index, "devices": []}
    try:
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                cuda["devices"].append({
                    "index": index, "name": properties.name,
                    "compute_capability": [properties.major, properties.minor],
                    "memory_mib": round(properties.total_memory / (1024 ** 2)),
                })
            if cuda_index >= len(cuda["devices"]):
                raise ValueError(f"cuda:{cuda_index} is outside the visible CUDA device range")
            device = f"cuda:{cuda_index}"
            cuda["device"] = cuda["devices"][cuda_index]["name"]
            values = torch.tensor([1.0, 2.0], device=device) * 2
            torch.cuda.synchronize(device)
            if values.cpu().tolist() != [2.0, 4.0]:
                raise RuntimeError("CUDA tensor returned an unexpected result")
            cuda["status"] = "ok"
        elif torch.version.cuda is None:
            cuda["reason"] = "CPU-only PyTorch build"
        else:
            cuda["reason"] = "CUDA-enabled PyTorch cannot see a usable CUDA device"
    except (OSError, RuntimeError, AssertionError, ValueError) as exc:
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


def inspect_placement(torch):
    configured = os.environ.get("CROWD_VISION_DEVICE", "auto").strip().lower()
    try:
        configured = parse_device(configured)
    except argparse.ArgumentTypeError:
        configured = "invalid"
    application_device = None
    error = None
    if configured == "invalid":
        error = "CROWD_VISION_DEVICE must be auto, cpu, or cuda:N"
    elif torch is None:
        error = "PyTorch could not be imported"
    else:
        try:
            application_device = import_module("backend.vision.model_manager").resolve_device(configured)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            error = str(exc)

    # Older installations use an empty marker for the CPU worker.
    try:
        marker = (ROOT / "weights" / ".live-vlm").read_text(encoding="ascii").strip() or "cpu"
    except FileNotFoundError:
        vlm = {"status": "disabled", "configured_device": None}
    except (OSError, UnicodeError):
        vlm = {"status": "unavailable", "configured_device": None}
    else:
        supported = marker in ("cpu", "cuda")
        vlm = {"status": "configured" if supported else "unavailable",
               "configured_device": marker if supported else None}

    enabled = os.environ.get("ENABLE_VISION", "1").strip().lower() not in ("0", "false", "no")
    profile = "local" if enabled else "disabled"
    if enabled and os.environ.get("CROWDGUARD_CAMERA_REGISTRY"):
        profile = "external_publishers"
    return {
        "vision_profile": profile,
        "configured_yolo_device": configured,
        "application_yolo_device": application_device,
        "application_yolo_error": error,
        "bytetrack_association_device": "cpu",
        "simulation_device": "cpu",
        "smolvlm2": vlm,
        "metric_depth": {"onnxruntime_gpu": installed_version("onnxruntime-gpu"),
                         "onnxruntime_cpu": installed_version("onnxruntime")},
    }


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


@contextmanager
def inference_frames(count, *, image=None, video=None):
    if image is None and video is None:
        import numpy as np

        yield repeat(np.zeros((480, 640, 3), dtype=np.uint8), count), "generated blank frames"
        return

    import cv2

    if image is not None:
        frame = cv2.imread(str(image))
        if frame is None:
            raise ValueError(f"Image could not be read: {image}")
        yield repeat(frame, count), "local image"
        return

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Video could not be opened: {video}")

        def read_frames():
            for index in range(count):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Video supplied {index} decodable frames; the check requires {count}")
                yield frame

        yield read_frames(), "local video"
    finally:
        capture.release()


def _track_ids(detections):
    return {track for detection in detections if (track := detection.get("track_id")) is not None}


def measure_inference(path, frames, mode, torch, *, device, image=None, video=None):
    from backend.vision.models import YOLOWorker

    tracking = mode == "track"
    worker = YOLOWorker(
        str(path), "edge_readiness", classes=[0], track=tracking, device=device, **crowd_worker_options(path)
    )
    start = time.perf_counter()
    if not worker.load():
        raise RuntimeError(worker.load_error or "person detector could not load local weights")
    load_ms = (time.perf_counter() - start) * 1000
    samples = []
    counts = []
    track_counts = []
    persistent_track = False
    with inference_frames(frames + 1, image=image, video=video) as (inputs, source):
        first = next(inputs)
        height, width = first.shape[:2]
        previous_tracks = _track_ids(worker.predict(first))
        actual_device = str(worker.model.predictor.device)
        if actual_device != device:
            raise RuntimeError(f"YOLO used {actual_device} instead of requested {device}")
        cuda = actual_device.startswith("cuda:")
        if cuda:
            torch.cuda.synchronize(actual_device)

        for frame in inputs:
            start = time.perf_counter()
            detections = worker.predict(frame)
            if cuda:
                torch.cuda.synchronize(actual_device)
            samples.append((time.perf_counter() - start) * 1000)
            counts.append(len(detections))
            if tracking:
                tracks = _track_ids(detections)
                track_counts.append(len(tracks))
                persistent_track |= bool(previous_tracks & tracks)
                previous_tracks = tracks

    measurement = {
        "status": "ok", "mode": mode, "device": actual_device, "frame_size": [width, height],
        "source": source, "warmup_frames": 1, "timed_frames": frames,
        "load_ms": round(load_ms, 3), "median_ms": round(median(samples), 3),
        "p95_ms": round(sorted(samples)[math.ceil(0.95 * frames) - 1], 3),
        "detections_per_frame": counts,
    }
    if tracking:
        measurement.update(track_ids_per_frame=track_counts, persistent_track_observed=persistent_track,
                           tracker_association_device="cpu")
    if image is not None or video is not None:
        if not any(counts):
            measurement.update(status="failed", error="No people were detected in timed frames")
        elif tracking and not persistent_track:
            measurement.update(status="failed", error="No track ID persisted across consecutive frames")
    return measurement


def collect_report(weights, inference, frames, *, device="auto", require_cuda=False, image=None, video=None):
    packages = inspect_packages()
    try:
        torch = import_module("torch")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        torch = None
        pytorch = {"status": "unavailable", "error": str(exc),
                   "cpu": {"status": "unavailable"}, "cuda": {"status": "unavailable"}}
    placement = inspect_placement(torch)
    selected = placement["application_yolo_device"] if device == "auto" else device
    selected_cuda = selected is not None and selected.startswith("cuda:")
    if torch is not None:
        cuda_index = int(selected.split(":")[1]) if selected_cuda else 0
        pytorch = inspect_torch(torch, cuda_index)
    placement.update(selected_test_device=selected, cuda_tensor_status=pytorch["cuda"]["status"])
    bytetrack = inspect_bytetrack()
    checkpoints = {
        "person": inspect_checkpoint(weights),
        "traffic": inspect_checkpoint(ROOT / "weights" / "yolov8s.pt"),
    }
    if CROWDHUMAN_WEIGHTS.is_file() or weights.name.lower() == CROWDHUMAN_WEIGHTS.name.lower():
        checkpoints["crowdhuman"] = inspect_checkpoint(CROWDHUMAN_WEIGHTS)
    measurement = {"status": "not_requested"}
    test_input = image if image is not None else video
    test_asset = inspect_checkpoint(test_input) if test_input is not None else None
    if inference:
        reason = None
        if checkpoints["person"]["status"] != "ok":
            reason = "local person checkpoint is unavailable"
        elif pytorch["cpu"]["status"] != "ok":
            reason = "PyTorch is unavailable or its CPU check failed"
        elif selected is None:
            reason = placement["application_yolo_error"] or "The application could not select a YOLO device"
        elif require_cuda and not selected_cuda:
            reason = "The configured YOLO device is not CUDA"
        elif selected_cuda and pytorch["cuda"]["status"] != "ok":
            reason = "Requested CUDA device did not pass the tensor check"
        elif inference == "track" and bytetrack["status"] != "ok":
            reason = "ByteTrack preflight failed"
        elif test_asset is not None and test_asset["status"] != "ok":
            reason = "Local test input is unavailable"
        if reason:
            measurement = {"status": "skipped", "mode": inference, "reason": reason}
        else:
            try:
                measurement = measure_inference(weights, frames, inference, torch, device=selected,
                                                image=image, video=video)
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError, AssertionError) as exc:
                measurement = {"status": "failed", "mode": inference, "error": str(exc)}

    return {
        "python": inspect_python(), "nvidia": inspect_nvidia(), "packages": packages,
        "pytorch": pytorch, "bytetrack": bytetrack, "checkpoints": checkpoints,
        "placement": placement,
        "requested_device": device, "test_input": test_asset, "inference": measurement,
    }


def parse_device(value):
    if value == "cuda":
        return "cuda:0"
    if value in ("auto", "cpu"):
        return value
    if re.fullmatch(r"cuda:[0-9]+", value):
        return f"cuda:{int(value.split(':')[1])}"
    raise argparse.ArgumentTypeError("device must be auto, cpu or cuda:N")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    detector = parser.add_mutually_exclusive_group()
    detector.add_argument("--weights", type=Path, help="local person checkpoint")
    detector.add_argument(
        "--crowd-model",
        choices=tuple(CROWD_MODEL_SPECS),
        help="built-in crowd detector profile (default: yolov8n, crowdhuman: YOLO26n-P2 full-body)",
    )
    parser.add_argument("--inference", choices=("detect", "track"), help="time the requested worker mode")
    parser.add_argument("--frames", type=int, default=5, help="number of frames to time after warmup")
    parser.add_argument("--device", type=parse_device, default="auto",
                        help="auto follows the app's CROWD_VISION_DEVICE, or select cpu or cuda:N explicitly")
    parser.add_argument("--require-cuda", action="store_true", help="require a working CUDA device for this check")
    media = parser.add_mutually_exclusive_group()
    media.add_argument("--image", type=Path, help="local image with people, repeated across frames")
    media.add_argument("--video", type=Path, help="local video with people, read in frame order")
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error("--frames must be positive")
    if (args.image or args.video) and args.inference is None:
        parser.error("--image and --video require --inference")
    if args.device == "cpu" and args.require_cuda:
        parser.error("--require-cuda cannot be used with --device cpu")
    if args.weights is not None:
        selected_weights = args.weights
    elif args.crowd_model is not None:
        selected_weights = get_crowd_model_spec(args.crowd_model, weights_dir=ROOT / "weights")["path"]
    else:
        selected_weights = DEFAULT_WEIGHTS
    weights = selected_weights.resolve()
    if weights.suffix.lower() != ".pt":
        parser.error("--weights must be a local .pt checkpoint")

    with TemporaryDirectory(prefix="crowdguard-edge-") as config, redirect_stdout(sys.stderr):
        os.environ.update(YOLO_CONFIG_DIR=config, YOLO_AUTOINSTALL="False", YOLO_OFFLINE="True",
                          YOLO_VERBOSE="False", HF_HUB_OFFLINE="1")
        report = collect_report(weights, args.inference, args.frames, device=args.device,
                                require_cuda=args.require_cuda,
                                image=args.image.resolve() if args.image else None,
                                video=args.video.resolve() if args.video else None)
    print(json.dumps(report, indent=2, allow_nan=False))
    selected = report.get("placement", {}).get("selected_test_device") or ""
    inference_failed = args.inference is not None and report["inference"]["status"] != "ok"
    cuda_requested = args.require_cuda or args.device.startswith("cuda:")
    cuda_failed = cuda_requested and report["pytorch"]["cuda"]["status"] != "ok"
    wrong_placement = args.require_cuda and not selected.startswith("cuda:")
    return int(inference_failed or cuda_failed or wrong_placement)


if __name__ == "__main__":
    sys.exit(main())
