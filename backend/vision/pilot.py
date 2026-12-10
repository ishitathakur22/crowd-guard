"""Runtime inference for the versioned CrowdGuard trainer exports."""

from collections import deque
from math import ceil, floor, isfinite
import json
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np
import torch
from torch import nn

from .calibration import _simple_polygon
from .model_manager import model_manager
from .models import YOLOWorker


def _number(config, key, minimum, maximum, *, integer=False):
    value = config.get(key)
    valid_types = (int,) if integer else (int, float)
    if type(value) not in valid_types or not minimum <= value <= maximum:
        raise ValueError(f"Invalid pilot preprocessing value for {key}")
    return value


def _normalization(config, key, *, positive=False):
    values = config.get(key)
    if not isinstance(values, list) or len(values) != 3 or any(
        type(v) not in (int, float) or not isfinite(v)
        or (positive and not 0.0001 <= v <= 10) or abs(v) > 10 for v in values
    ):
        raise ValueError(f"Invalid pilot RGB normalization for {key}")
    return torch.tensor(values)[:, None, None, None]


def read_zones(path):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Pilot zones must be keyed by camera ID")
    for camera, entry in data.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid zone configuration for {camera}")
        size, zones = entry.get("frame_size"), entry.get("zones")
        if (not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n < 1 for n in size)
                or not isinstance(zones, dict) or len(zones) > 8):
            raise ValueError(f"Set a frame size and up to eight named zones for {camera}")
        for name, polygon in zones.items():
            if not isinstance(name, str) or not name.strip() or len(name) > 120:
                raise ValueError("Invalid pilot zone name")
            points = np.asarray(polygon, dtype=float)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) > 64
                    or not np.isfinite(points).all() or (points < 0).any()
                    or (points > np.asarray(size)).any() or not _simple_polygon(points)
                    or cv2.contourArea(points.astype(np.float32)) <= 0):
                raise ValueError(f"Invalid image polygon for pilot zone {name}")
    return data


class ResidualTrajectoryGRU(nn.Module):
    """Inference for the trainer's version 1 residual trajectory export in metres."""

    def __init__(self, hidden, steps):
        super().__init__()
        self.steps = steps
        self.encoder = nn.GRU(2, hidden, batch_first=True)
        self.head = nn.Linear(hidden, steps * 2)

    def forward(self, history):
        velocity = history.reshape(len(history), -1, 2).diff(dim=1)
        _, state = self.encoder(velocity / 0.25)
        steps = torch.arange(1, self.steps + 1, device=history.device, dtype=history.dtype)
        baseline = velocity[:, -1:, :] * steps[None, :, None]
        correction = self.head(state[-1]).reshape(-1, self.steps, 2) * 0.25
        return (baseline + correction).flatten(1)


class TrajectoryForecast:
    def __init__(self, export, device):
        config = export.preprocessing
        if config.get("coordinate_units") != "meters":
            raise ValueError("CrowdGuard path forecasts require a trajectory model trained in metres")
        self.history_size = _number(config, "history_steps", 2, 128, integer=True)
        self.future_size = _number(config, "future_steps", 1, 128, integer=True)
        hidden = _number(config, "hidden_size", 4, 4096, integer=True)
        self.interval = _number(config, "sample_interval_sec", 0.01, 10)
        self.device = device
        if export.family == "crowd-trajectory-gru-v1":
            self.model = ResidualTrajectoryGRU(hidden, self.future_size)
        else:
            self.model = nn.Sequential(nn.Linear(self.history_size * 2, hidden), nn.ReLU(),
                                       nn.Linear(hidden, self.future_size * 2))
        if export.weights.suffix == ".safetensors":
            from safetensors import SafetensorError
            from safetensors.torch import load_file

            try:
                state = load_file(export.weights)
            except SafetensorError as exc:
                raise ValueError("The forecast bundle contains invalid safetensors weights") from exc
        else:
            state = torch.load(export.weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.tracks = {}
        self.paths = []

    def reset(self):
        self.tracks.clear()
        self.paths = []

    @torch.inference_mode()
    def predict(self, timestamp, people):
        readings = {p.track_id: (p.x, p.y) for p in people if p.track_id is not None}
        self.tracks = {key: value for key, value in self.tracks.items()
                       if timestamp - value[0] <= self.interval * 1.5}
        due = {}
        for key, point in readings.items():
            if key not in self.tracks:
                samples = deque([point], maxlen=self.history_size)
                self.tracks[key] = (timestamp, point, timestamp + self.interval, samples)
                continue
            previous, last, next_sample, samples = self.tracks[key]
            if timestamp <= previous:
                continue
            updated = timestamp >= next_sample
            while next_sample <= timestamp:
                fraction = (next_sample - previous) / (timestamp - previous)
                samples.append(tuple(a + (b - a) * fraction for a, b in zip(last, point)))
                next_sample += self.interval
            self.tracks[key] = (timestamp, point, next_sample, samples)
            if updated and len(samples) == self.history_size:
                due[key] = samples

        self.paths = [path for path in self.paths if path["track_id"] in readings
                      and path["track_id"] not in due]
        if not due:
            return False
        history = torch.tensor([list(samples) for samples in due.values()], device=self.device, dtype=torch.float32)
        origins = history[:, -1:, :]
        future = self.model((history - origins).flatten(1)).reshape(-1, self.future_size, 2) + origins
        if not torch.isfinite(future).all():
            raise ValueError("Trajectory model returned non-finite coordinates")
        self.paths.extend({"track_id": key, "points": [origin, *points], "sample_interval_sec": self.interval}
                          for key, origin, points in zip(due, origins[:, 0].tolist(), future.tolist()))
        return True


class ConditionClassifier:
    def __init__(self, export, device):
        from torchvision.models.video import mc3_18

        config = export.preprocessing
        self.size = _number(config, "size", 32, 256, integer=True)
        self.frames = _number(config, "frames", 2, 32, integer=True)
        self.window = _number(config, "window_sec", 0.1, 120)
        self.threshold = _number(config, "threshold", 0.01, 0.99)
        self.mean = _normalization(config, "mean").to(device)
        self.std = _normalization(config, "std", positive=True).to(device)
        self.labels = export.labels
        if (not self.labels or not set(self.labels) <= {"queueing", "congestion", "opposing_flows"}):
            raise ValueError("A CrowdGuard condition model needs supported crowd condition labels")
        self.device = device
        self.model = mc3_18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.labels))
        self.model.load_state_dict(torch.load(export.weights, map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.reset()

    def reset(self):
        self.start = None
        self.samples = {}
        self.latest = []
        self.last_timestamp = None

    def _frame(self, frame, polygon):
        if polygon is not None:
            x, y = zip(*polygon)
            frame = frame[floor(min(y)):ceil(max(y)), floor(min(x)):ceil(max(x))]
        resized = cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    @torch.inference_mode()
    def predict(self, frame, timestamp, zones):
        step = self.window / self.frames
        if self.last_timestamp is not None and timestamp - self.last_timestamp > max(1, step * 2):
            self.reset()
        self.last_timestamp = timestamp
        if self.start is None:
            self.start = timestamp
            self.samples = {name: [] for name in zones}
        if timestamp + 1e-6 < self.start + len(self.samples[None]) * step:
            return False
        for name, polygon in zones.items():
            current = self._frame(frame, polygon)
            count = min(self.frames, 1 + floor((timestamp + 1e-6 - self.start) / step))
            samples = self.samples[name]
            samples.extend([samples[-1] if samples else current] * max(0, count - len(samples) - 1))
            samples.append(current)
        if len(self.samples[None]) < self.frames:
            return False
        latest = []
        for name, frames in self.samples.items():
            video = torch.from_numpy(np.asarray(frames)).permute(3, 0, 1, 2).to(self.device).float().div_(255)
            probabilities = self.model(((video - self.mean) / self.std).unsqueeze(0)).sigmoid()[0]
            if not torch.isfinite(probabilities).all():
                raise ValueError("Crowd condition model returned non-finite scores")
            latest.append({"zone_id": name, "start_sec": self.start, "end_sec": timestamp,
                           "scores": dict(zip(self.labels, probabilities.tolist())),
                           "labels": [label for label, score in zip(self.labels, probabilities.tolist())
                                      if score >= self.threshold]})
        self.latest = latest
        self.start = None
        self.samples = {}
        return True


class PilotRuntime:
    def __init__(self, exports, zones=None):
        self.exports = exports
        self.zones = zones or {}
        self.device = model_manager.device
        self.detector = self.forecast = self.condition = None
        self.reset()
        try:
            for task, export in exports.items():
                if task == "forecast":
                    self.forecast = TrajectoryForecast(export, self.device)
                elif task == "condition":
                    self.condition = ConditionClassifier(export, self.device)
                elif task == "detection":
                    if not export.labels or export.labels[0].casefold() not in {"person", "pedestrian"}:
                        raise ValueError("CrowdGuard detectors must use class 0 for pedestrians")
                    prep = export.preprocessing
                    size = _number(prep, "imgsz", 32, 2048, integer=True)
                    confidence = prep.get("confidence", YOLOWorker.DEFAULT_CONF)
                    if type(confidence) not in (int, float) or not 0 < confidence < 1:
                        raise ValueError("Invalid CrowdGuard detection confidence")
                    self.detector = YOLOWorker(str(export.weights), "crowd", classes=[0],
                                               track=True, image_size=size, conf=confidence,
                                               registration_name=f"pilot::{uuid4().hex[:10]}")
                    if not self.detector.load():
                        raise ValueError(self.detector.load_error or "The CrowdGuard detector could not be loaded")
                    if self.detector.model.names.get(0, "").casefold() != export.labels[0].casefold():
                        raise ValueError("Detector checkpoint names differ from the export label map")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.detector is not None:
            model_manager.unregister(self.detector.registration_name)
        self.detector = self.forecast = self.condition = None

    def reset(self):
        self.calls = {task: 0 for task in self.exports}
        self.latest = None
        self.reset_window()

    def reset_window(self):
        if self.forecast is not None:
            self.forecast.reset()
        if self.condition is not None:
            self.condition.reset()

    def validate_source(self, camera_id, frame_size, calibrated):
        if self.forecast is not None and not calibrated:
            raise ValueError("The trajectory model requires a matching camera floor calibration")
        zone = self.zones.get(camera_id)
        if self.condition is not None and zone is not None and tuple(zone["frame_size"]) != frame_size:
            raise ValueError("The condition zones do not match the camera frame size")

    def predict(self, frame, observation):
        timestamp = observation.captured_at
        if self.detector is not None:
            self.calls["detection"] += 1
        if self.forecast is not None and self.forecast.predict(timestamp, observation.people):
            self.calls["forecast"] += 1
        if self.condition is not None:
            zones = {None: None, **self.zones.get(observation.camera_id, {}).get("zones", {})}
            if self.condition.predict(frame, timestamp, zones):
                self.calls["condition"] += 1
        self.latest = {
            "camera_id": observation.camera_id, "captured_at": timestamp, "source": observation.source,
            "models": {task: export.reference() for task, export in self.exports.items()},
            "device": self.device, "paths": self.forecast.paths if self.forecast else [],
            "conditions": self.condition.latest if self.condition else [],
            "people": [{"x": person.x, "y": person.y} for person in observation.people[:2000]]
            if self.detector is not None and observation.calibration_revision is not None else [],
            "detection_count": len(observation.people) if self.detector is not None else None,
        }
        return self.latest
