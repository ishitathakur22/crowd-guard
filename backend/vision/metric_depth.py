"""Opt-in optical-axis depth from a pinned local ONNX model."""

from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import re
from statistics import median
from time import perf_counter

import numpy as np

from ..metric_geometry import MetricCamera, in_walkable_coverage, vector
from .onnx_contract import check_onnx_contract


MAX_MODEL_INPUT_PIXELS = 4_194_304
CUDA_PROVIDER = "CUDAExecutionProvider"
CONFIG_FIELDS = {
    "format_version", "camera_model", "model_path", "model_sha256",
    "input_size", "floor_tolerance_m", "calibration_revision",
}


def normalize_depth_device(requested):
    if not isinstance(requested, str):
        raise ValueError("Metric-depth device must be auto, cpu, cuda, or cuda:N")
    device = requested.strip().lower()
    if device in {"auto", "cpu"}:
        return device
    match = re.fullmatch(r"cuda(?::([0-9]{1,9}))?", device)
    if match is None:
        raise ValueError("Metric-depth device must be auto, cpu, cuda, or cuda:N")
    return f"cuda:{int(match[1] or '0')}"


def _local_file(parent, name):
    if (not isinstance(name, str) or not name.strip() or "://" in name
            or PureWindowsPath(name).drive.startswith("\\\\") or name.startswith(("//", "\\\\"))):
        raise ValueError("metric depth expects a local file path")
    resolved = (parent / name).resolve()
    if str(resolved).startswith(("//", "\\\\")):
        raise ValueError("metric depth expects a local file path")
    if not resolved.is_file():
        raise ValueError(f"metric depth file {resolved.name} is missing")
    return resolved


def _cpu_runner(weights):
    import cv2

    try:
        net = cv2.dnn.readNetFromONNX(np.frombuffer(weights, dtype=np.uint8))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    except cv2.error as exc:
        raise ValueError("OpenCV could not load the pinned metric depth ONNX model") from exc

    def run(blob):
        try:
            net.setInput(blob)
            return net.forward()
        except cv2.error as exc:
            raise ValueError("OpenCV could not run the metric depth ONNX model") from exc

    return run


def _cuda_runner(weights, device):
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise ValueError("Metric depth CUDA needs onnxruntime-gpu and compatible NVIDIA runtime libraries") from exc

    get_providers = getattr(ort, "get_available_providers", None)
    if get_providers is None or CUDA_PROVIDER not in get_providers():
        raise ValueError("ONNX Runtime does not expose its CUDA execution provider")
    try:
        if hasattr(ort, "preload_dlls"):
            # Load dedicated NVIDIA dependencies before creating the session.
            ort.preload_dlls(directory="")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        # Session creation fails if any model operator would execute on CPU.
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        index = int(device.split(":")[1])
        session = ort.InferenceSession(weights, sess_options=options, providers=[(CUDA_PROVIDER, {
            "device_id": index, "use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC",
        })])
        # Python can recreate a failed session with a different provider. Check
        # what it actually created and prevent provider changes on run errors.
        if CUDA_PROVIDER not in session.get_providers():
            raise ValueError("ONNX Runtime did not initialize its CUDA execution provider")
        session.disable_fallback()
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
    except Exception as exc:
        raise ValueError(f"Metric depth could not initialize {device} with CPU operator fallback disabled") from exc

    def run(blob):
        try:
            return session.run([output_name], {input_name: blob})[0]
        except Exception as exc:
            raise ValueError(f"ONNX Runtime could not run metric depth on {device}") from exc

    return run


def _depth_map(result, input_size):
    width, height = input_size
    if not isinstance(result, np.ndarray) or result.shape != (1, 1, height, width) or result.dtype != np.float32:
        raise ValueError("metric depth returned an unexpected map shape or dtype")
    return result[0, 0]


def _probe_runner(run, input_size, *, measure):
    width, height = input_size
    blob = np.zeros((1, 3, height, width), dtype=np.float32)
    _depth_map(run(blob), input_size)
    if not measure:
        return None
    timings = []
    for _ in range(3):
        started = perf_counter()
        _depth_map(run(blob), input_size)
        timings.append((perf_counter() - started) * 1000)
    return median(timings)


class MetricDepth:
    """Run a single depth network in one worker and project samples onto the venue floor."""

    def __init__(self, run, camera, calibration, input_size, floor_tolerance_m, model_sha256, *,
                 requested_device, device, device_timings_ms, cuda_unavailable_reason):
        self._run = run
        self._camera = camera
        self.camera_id = calibration.camera_id
        self.frame_size = calibration.frame_size
        self.calibration_revision = calibration.revision
        self.grid_size = (calibration.aggregator.grid_width, calibration.aggregator.grid_height)
        self.input_size = input_size
        self.floor_tolerance_m = floor_tolerance_m
        self.model_sha256 = model_sha256
        self.requested_device = requested_device
        self.device = device
        self.device_timings_ms = device_timings_ms
        self.cuda_unavailable_reason = cuda_unavailable_reason

    @classmethod
    def from_file(cls, path, calibration, *, device="auto"):
        requested = normalize_depth_device(device)
        path = _local_file(Path.cwd(), str(path))
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        if (not isinstance(config, dict) or config.keys() != CONFIG_FIELDS
                or type(config.get("format_version")) is not int or config["format_version"] != 1):
            raise ValueError("expected a version 1 live metric depth configuration")
        if calibration is None or config["calibration_revision"] != calibration.revision:
            raise ValueError("metric depth requires the configured measured calibration revision")
        input_size = config["input_size"]
        if (not isinstance(input_size, list) or len(input_size) != 2
                or any(type(axis) is not int or axis < 1 for axis in input_size)
                or input_size[0] * input_size[1] > MAX_MODEL_INPUT_PIXELS):
            raise ValueError(f"input_size must be [width, height] with at most {MAX_MODEL_INPUT_PIXELS} pixels")
        floor_tolerance, = vector([config["floor_tolerance_m"]], 1, "floor_tolerance_m")
        if floor_tolerance < 0:
            raise ValueError("floor_tolerance_m must be nonnegative")
        digest = config["model_sha256"]
        if not isinstance(digest, str) or re.fullmatch("[0-9a-fA-F]{64}", digest) is None:
            raise ValueError("model_sha256 must be a 64-digit SHA-256 hex digest")

        camera_path = _local_file(path.parent, config["camera_model"])
        camera = MetricCamera.from_data(json.loads(camera_path.read_text(encoding="utf-8-sig")), calibration)
        model_path = _local_file(path.parent, config["model_path"])
        if model_path.suffix.casefold() != ".onnx":
            raise ValueError("metric depth requires a local .onnx checkpoint")
        weights = model_path.read_bytes()
        if sha256(weights).hexdigest() != digest.lower():
            raise ValueError("metric depth checkpoint does not match its configured SHA-256")

        check_onnx_contract(weights, input_size)
        selected = requested
        timings = {}
        cuda_reason = None
        if requested == "cpu":
            run = _cpu_runner(weights)
        elif requested != "auto":
            run = _cuda_runner(weights, requested)
            _probe_runner(run, input_size, measure=False)
        else:
            try:
                run = _cuda_runner(weights, "cuda:0")
                timings["cuda:0"] = _probe_runner(run, input_size, measure=True)
            except ValueError as exc:
                cuda_reason = str(exc)
                selected, run = "cpu", _cpu_runner(weights)
            else:
                selected = "cuda:0"
                try:
                    cpu = _cpu_runner(weights)
                    timings["cpu"] = _probe_runner(cpu, input_size, measure=True)
                except ValueError:
                    pass  # Keep the working route for a CUDA-only model.
                if "cpu" in timings and timings["cpu"] <= timings[selected]:
                    selected, run = "cpu", cpu
        return cls(run, camera, calibration, tuple(input_size), floor_tolerance, digest.lower(),
                   requested_device=requested, device=selected, device_timings_ms=timings,
                   cuda_unavailable_reason=cuda_reason)

    def check_model(self):
        """Smoke the declared input lattice with a synthetic zero tensor."""
        _probe_runner(self._run, self.input_size, measure=False)

    def predict(self, frame):
        """Return a depth map aligned to the calibrated BGR frame."""
        import cv2

        width, height = self.frame_size
        if not isinstance(frame, np.ndarray) or frame.shape != (height, width, 3) or frame.dtype != np.uint8:
            raise ValueError("metric depth needs a uint8 BGR frame matching the measured calibration")
        blob = cv2.dnn.blobFromImage(frame, 1 / 255, self.input_size, swapRB=True, crop=False)
        depth = _depth_map(self._run(blob), self.input_size)
        # A bad depth must stay local to its output cell during realignment.
        return cv2.resize(depth, self.frame_size, interpolation=cv2.INTER_NEAREST_EXACT)

    def point(self, depth_map, pixel, calibration, walls=()):
        """Return a trusted floor coordinate or the reason no position is available."""
        if (calibration is None
                or (calibration.camera_id, calibration.frame_size, calibration.revision)
                != (self.camera_id, self.frame_size, self.calibration_revision)):
            return "invalid_projection", None
        width, height = self.frame_size
        x, y = pixel
        if (not 0 <= x < width or not 0 <= y < height
                or not isinstance(depth_map, np.ndarray) or depth_map.shape != (height, width)):
            return "missing_depth", None
        depth = float(depth_map[int(y), int(x)])
        if not np.isfinite(depth) or depth <= 0:
            return "missing_depth", None
        point = self._camera.project(pixel, depth)
        if not np.all(np.isfinite(point)):
            return "invalid_projection", None
        if not in_walkable_coverage(point[:2], self.grid_size, calibration, walls):
            return "outside_walkable_coverage", None
        if abs(point[2]) > self.floor_tolerance_m:
            return "outside_floor_tolerance", None
        return "projected", tuple(map(float, point[:2]))
