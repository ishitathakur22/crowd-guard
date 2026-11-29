"""Measured floor calibration and its capture-source binding."""

from dataclasses import dataclass
from hashlib import sha256
import json

import cv2
import numpy as np

from .aggregator import VisionAggregator


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: str
    frame_size: tuple[int, int]
    coverage: tuple[tuple[float, float], ...]
    revision: str
    check_rmse_m: float | None
    aggregator: VisionAggregator

    @classmethod
    def from_data(cls, data, grid_size):
        try:
            camera_id = data["camera_id"]
            frame_size = tuple(data["frame_size"])
            image = np.asarray(data["reference_points_img"], dtype=float)
            grid = np.asarray(data["reference_points_grid"], dtype=float)
            polygon = np.asarray(data["coverage_polygon_grid"], dtype=float)
        except (KeyError, TypeError, ValueError):
            return None

        if (
            not isinstance(camera_id, str) or not camera_id.strip()
            or len(frame_size) != 2 or any(type(n) is not int or n < 1 for n in frame_size)
            or not _in_bounds(image, frame_size) or not _in_bounds(grid, grid_size)
            or not _in_bounds(polygon, grid_size) or not _simple_polygon(polygon)
        ):
            return None

        aggregator = VisionAggregator(*grid_size)
        if not aggregator.calibrate(image, grid):
            return None

        # Verify the measured floor boundary projects into the declared camera.
        # A polygon crossing the homography's horizon cannot represent visible floor.
        try:
            inverse = np.linalg.inv(aggregator.homography_matrix)
        except np.linalg.LinAlgError:
            return None
        homogeneous = np.column_stack((polygon, np.ones(len(polygon)))) @ inverse.T
        scale = homogeneous[:, 2]
        if not (np.all(scale > 0) or np.all(scale < 0)):
            return None
        if not _in_bounds(homogeneous[:, :2] / scale[:, None], frame_size, tolerance=0.01):
            return None
        if cv2.contourArea(polygon.astype(np.float32)) <= 0:
            return None

        check_image = data.get("check_points_img")
        check_grid = data.get("check_points_grid")
        check_rmse_m = None
        if check_image is not None or check_grid is not None:
            try:
                check_image = np.asarray(check_image, dtype=float)
                check_grid = np.asarray(check_grid, dtype=float)
            except (TypeError, ValueError):
                return None
            if (
                check_image.shape != check_grid.shape
                or not _in_bounds(check_image, frame_size)
                or not _in_bounds(check_grid, grid_size)
                or np.any(np.all(check_image[:, None] == image, axis=2))
            ):
                return None
            errors = aggregator.map_points_to_grid(check_image) - check_grid
            check_rmse_m = float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1))))
            if not np.isfinite(check_rmse_m):
                return None

        coverage = tuple(map(tuple, polygon.tolist()))
        revision = sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
        return cls(camera_id, frame_size, coverage, revision, check_rmse_m, aggregator)

    def contains(self, x, y):
        return cv2.pointPolygonTest(np.asarray(self.coverage, dtype=np.float32), (x, y), False) >= 0


def _in_bounds(points, size, tolerance=0):
    return (
        points.ndim == 2 and points.shape[1] == 2 and len(points) > 0
        and np.isfinite(points).all()
        and np.all(points >= -tolerance) and np.all(points <= np.asarray(size) + tolerance)
    )


def _simple_polygon(points):
    """Require distinct vertices and reject intersections of nonadjacent edges."""
    count = len(points)
    if count < 3 or len(np.unique(points, axis=0)) != count:
        return False

    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def intersects(a, b, c, d):
        if np.any(np.minimum(a, b) > np.maximum(c, d)) or np.any(np.minimum(c, d) > np.maximum(a, b)):
            return False
        return side(a, b, c) * side(a, b, d) <= 0 and side(c, d, a) * side(c, d, b) <= 0

    for i, a in enumerate(points):
        for j in range(i + 2, count):
            if i == 0 and j == count - 1:
                continue
            if intersects(a, points[i + 1], points[j], points[(j + 1) % count]):
                return False
    return True
