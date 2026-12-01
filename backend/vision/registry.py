"""Load the priority-ordered calibrations for registry-based camera ingestion."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from ..observations import coverage_contains, rasterize_coverage
from .calibration import CameraCalibration


def _read_object(path: Path, label: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read {label} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} {path} must contain a JSON object")
    return data


def _load_calibration(path, grid_size):
    data = _read_object(path, "camera calibration")
    if (data.get("grid_width"), data.get("grid_height")) != grid_size:
        raise ValueError(f"Camera calibration {path} grid dimensions must match the venue")
    try:
        calibration = CameraCalibration.from_data(data, grid_size)
    except OverflowError as exc:
        raise ValueError(f"Invalid camera calibration {path}: coordinate out of range") from exc
    if calibration is None:
        raise ValueError(f"Invalid camera calibration {path}: check the camera ID, frame size, measured points, and coverage polygon")
    if len(calibration.camera_id) > 200:
        raise ValueError(f"Camera ID in {path} must be at most 200 characters")
    return calibration


class CameraRegistry:
    """Calibrated cameras for a single venue grid, ordered by overlap priority."""

    def __init__(self, calibrations: dict[str, CameraCalibration]):
        self._calibrations = dict(calibrations)

    @classmethod
    def load_single(cls, path: str | Path, grid_size: tuple[int, int]) -> "CameraRegistry":
        calibration = _load_calibration(Path(path), grid_size)
        return cls({calibration.camera_id: calibration})

    @classmethod
    def load(cls, path: str | Path, grid_size: tuple[int, int]) -> "CameraRegistry":
        path = Path(path)
        data = _read_object(path, "camera registry")
        paths = data.get("cameras")
        if (not isinstance(paths, list) or not paths
                or any(not isinstance(name, str) or not name.strip() for name in paths)):
            raise ValueError(f"Camera registry {path} needs a nonempty cameras list of calibration paths")

        calibrations = {}
        for name in paths:
            calibration = _load_calibration(path.parent / name, grid_size)
            if calibration.camera_id in calibrations:
                raise ValueError(f"Duplicate camera ID {calibration.camera_id!r} in registry {path}")
            calibrations[calibration.camera_id] = calibration
        return cls(calibrations)

    @property
    def camera_ids(self) -> tuple[str, ...]:
        return tuple(self._calibrations)

    def matching_calibration(self, camera_id: str, frame_size: tuple[int, int]) -> CameraCalibration | None:
        calibration = self._calibrations.get(camera_id)
        if calibration is not None and calibration.frame_size == frame_size:
            return calibration
        return None

    def status(self) -> list[dict]:
        return [
            {
                "camera_id": calibration.camera_id,
                "priority": priority,
                "frame_size": calibration.frame_size,
                "calibration_revision": calibration.revision,
                "coverage_polygon_grid": calibration.coverage,
                "check_rmse_m": calibration.check_rmse_m,
            }
            for priority, calibration in enumerate(self._calibrations.values(), start=1)
        ]

    def walkable_masks(self, walkable) -> dict[str, np.ndarray]:
        """Return the calibrated walkable cells for each camera in registry order."""
        mask = np.asarray(walkable)
        grid_shapes = {
            (camera.aggregator.grid_height, camera.aggregator.grid_width)
            for camera in self._calibrations.values()
        }
        if mask.ndim != 2 or mask.dtype != np.bool_ or grid_shapes != {mask.shape}:
            raise ValueError("Walkable mask must be a boolean array matching the calibrated venue grid")

        height, width = mask.shape
        return {
            camera_id: rasterize_coverage(camera.coverage, width, height) & mask
            for camera_id, camera in self._calibrations.items()
        }

    def coverage_summary(self, walkable, *, gates=()) -> dict:
        """Describe walkable camera coverage and visibility around counting gates."""
        mask = np.asarray(walkable)
        views = self.walkable_masks(mask)
        height, width = mask.shape
        counts = np.zeros(mask.shape, dtype=np.intp)
        for view in views.values():
            counts += view

        pairs = []
        for (camera_a, first), (camera_b, second) in combinations(views.items(), 2):
            overlap = int(np.count_nonzero(first & second))
            adjacent = not overlap and (
                np.any(first[1:] & second[:-1]) or np.any(first[:-1] & second[1:])
                or np.any(first[:, 1:] & second[:, :-1]) or np.any(first[:, :-1] & second[:, 1:])
            )
            pairs.append({
                "camera_a": camera_a,
                "camera_b": camera_b,
                "overlap_walkable_cells": overlap,
                "relationship": "overlap" if overlap else "adjacent" if adjacent else "disjoint",
            })

        walkable_cells = int(np.count_nonzero(mask))
        covered_cells = int(np.count_nonzero(counts))
        return {
            "grid_width": width,
            "grid_height": height,
            "walkable_cells": walkable_cells,
            "covered_walkable_cells": covered_cells,
            "uncovered_walkable_cells": walkable_cells - covered_cells,
            "overlap_walkable_cells": int(np.count_nonzero(counts > 1)),
            "cameras": [
                {**status, "covered_walkable_cells": int(np.count_nonzero(views[status["camera_id"]]))}
                for status in self.status()
            ],
            "pairs": pairs,
            "gates": self._gate_coverage(gates, views, (width, height)),
        }

    def _gate_coverage(self, gates, views, grid_size):
        report = []
        for gate in gates:
            points = gate.crossing_check_points(grid_size)
            covering = []
            union_covers = False
            if points:
                x, y = np.asarray(points).T
                cells = (y.astype(int), x.astype(int))
                union = np.zeros(len(points), dtype=bool)
                for camera_id, view in views.items():
                    visible = view[cells] & coverage_contains(self._calibrations[camera_id].coverage, x, y)
                    union |= visible
                    if visible.all():
                        covering.append(camera_id)
                union_covers = bool(union.all())
            report.append({
                "gate_id": gate.gate_id,
                "cameras_covering_crossing": covering,
                "union_covers_crossing": union_covers,
            })
        return report
