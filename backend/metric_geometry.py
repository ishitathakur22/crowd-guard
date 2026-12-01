"""Rigid camera projection and walkable floor checks shared by depth consumers."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


def vector(value, size, label):
    try:
        valid = (isinstance(value, list) and len(value) == size
                 and all(type(component) in (int, float) and isfinite(component) for component in value))
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{label} must contain {size} finite numbers")
    return tuple(map(float, value))


@dataclass(frozen=True)
class MetricCamera:
    intrinsics: tuple[float, float, float, float]
    rotation: np.ndarray
    origin: np.ndarray

    @classmethod
    def from_data(cls, data, calibration):
        if not isinstance(data, dict) or type(data.get("format_version")) is not int or data["format_version"] != 1:
            raise ValueError("expected a version 1 metric camera model")
        size = data.get("frame_size")
        if (data.get("camera_id") != calibration.camera_id or not isinstance(size, list)
                or any(type(axis) is not int for axis in size) or tuple(size) != calibration.frame_size):
            raise ValueError("metric camera ID and frame size must match the calibration")

        intrinsics = data.get("intrinsics_px")
        if not isinstance(intrinsics, dict):
            raise ValueError("intrinsics_px must include fx, fy, cx, and cy")
        values = vector([intrinsics.get(key) for key in ("fx", "fy", "cx", "cy")], 4, "intrinsics_px")
        if min(values[:2]) <= 0:
            raise ValueError("fx and fy must be positive")

        rows = data.get("camera_to_grid_rotation")
        if not isinstance(rows, list) or len(rows) != 3:
            raise ValueError("camera_to_grid_rotation must be a 3-by-3 matrix")
        rotation = np.array([vector(row, 3, "camera_to_grid_rotation row") for row in rows])
        with np.errstate(over="ignore", invalid="ignore"):
            orthonormal = np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
        if not orthonormal or np.linalg.det(rotation) <= 0:
            raise ValueError("camera_to_grid_rotation must be a proper rotation")
        origin = np.array(vector(data.get("camera_origin_grid_m"), 3, "camera_origin_grid_m"))
        return cls(values, rotation, origin)

    def project(self, pixel, depth):
        """Convert optical-axis metres into local venue x, y, and height above the floor."""
        fx, fy, cx, cy = self.intrinsics
        u, v = pixel
        ray = np.array(((u - cx) / fx, (v - cy) / fy, 1.0))
        with np.errstate(over="ignore", invalid="ignore"):
            return self.origin + self.rotation @ (depth * ray)


def in_walkable_coverage(point, grid_size, calibration, walls):
    x, y = map(float, point)
    width, height = grid_size
    return (0 <= x < width and 0 <= y < height
            and (int(x), int(y)) not in walls and calibration.contains(x, y))
