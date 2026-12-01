"""Opt-in optical-axis depth from a pinned local OpenCV DNN model."""

from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import re

import numpy as np

from ..metric_geometry import MetricCamera, in_walkable_coverage, vector
from .onnx_contract import check_onnx_contract


MAX_MODEL_INPUT_PIXELS = 4_194_304
CONFIG_FIELDS = {
    "format_version", "camera_model", "model_path", "model_sha256",
    "input_size", "floor_tolerance_m", "calibration_revision",
}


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


class MetricDepth:
    """Run a single depth network in one worker and project samples onto the venue floor."""

    def __init__(self, net, camera, calibration, input_size, floor_tolerance_m, model_sha256):
        self._net = net
        self._camera = camera
        self.camera_id = calibration.camera_id
        self.frame_size = calibration.frame_size
        self.calibration_revision = calibration.revision
        self.grid_size = (calibration.aggregator.grid_width, calibration.aggregator.grid_height)
        self.input_size = input_size
        self.floor_tolerance_m = floor_tolerance_m
        self.model_sha256 = model_sha256

    @classmethod
    def from_file(cls, path, calibration):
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
        import cv2

        try:
            net = cv2.dnn.readNetFromONNX(np.frombuffer(weights, dtype=np.uint8))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except cv2.error as exc:
            raise ValueError("OpenCV could not load the pinned metric depth ONNX model") from exc
        return cls(net, camera, calibration, tuple(input_size), floor_tolerance, digest.lower())

    def _forward(self, blob):
        import cv2

        width, height = self.input_size
        try:
            self._net.setInput(blob)
            result = self._net.forward()
        except cv2.error as exc:
            raise ValueError("OpenCV could not run the metric depth ONNX model") from exc
        if not isinstance(result, np.ndarray) or result.shape != (1, 1, height, width) or result.dtype != np.float32:
            raise ValueError("metric depth returned an unexpected map shape or dtype")
        return result[0, 0]

    def check_model(self):
        """Smoke the declared input lattice with a synthetic zero tensor."""
        width, height = self.input_size
        self._forward(np.zeros((1, 3, height, width), dtype=np.float32))

    def predict(self, frame):
        """Return a depth map aligned to the calibrated BGR frame."""
        import cv2

        width, height = self.frame_size
        if not isinstance(frame, np.ndarray) or frame.shape != (height, width, 3) or frame.dtype != np.uint8:
            raise ValueError("metric depth needs a uint8 BGR frame matching the measured calibration")
        blob = cv2.dnn.blobFromImage(frame, 1 / 255, self.input_size, swapRB=True, crop=False)
        depth = self._forward(blob)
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
