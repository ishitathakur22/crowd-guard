"""Validate static multi-camera configuration independently of real devices."""

import json

import numpy as np
import pytest

pytest.importorskip("cv2")

from backend.vision.calibration import CameraCalibration
from backend.vision.registry import CameraRegistry
from backend.venue import VenueLayout


GRID = (10, 6)


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _calibration(camera_id, *, left=0, right=10, **overrides):
    return {
        "camera_id": camera_id,
        "frame_size": [100, 60],
        "grid_width": GRID[0],
        "grid_height": GRID[1],
        "reference_points_img": [[0, 0], [100, 0], [100, 60], [0, 60]],
        "reference_points_grid": [[0, 0], [10, 0], [10, 6], [0, 6]],
        "coverage_polygon_grid": [[left, 0], [right, 0], [right, 6], [left, 6]],
        "check_points_img": [[50, 20]],
        "check_points_grid": [[5, 2]],
        **overrides,
    }


def test_registry_resolves_relative_and_absolute_paths_and_preserves_priority(tmp_path):
    south = _calibration("south", left=4)
    north = _calibration("north", right=5)
    _write(tmp_path / "north.json", north)
    south_path = _write(tmp_path / "south.json", south)
    registry = CameraRegistry.load(_write(tmp_path / "cameras.json", {
        "cameras": [str(south_path), "north.json"],
    }), GRID)

    assert registry.camera_ids == ("south", "north")
    matching = registry.matching_calibration("south", (100, 60))
    assert matching is not None
    assert matching.revision == CameraCalibration.from_data(south, GRID).revision
    assert registry.matching_calibration("south", (60, 100)) is None
    assert registry.matching_calibration("missing", (100, 60)) is None
    statuses = json.loads(json.dumps(registry.status(), allow_nan=False))
    assert [(row["camera_id"], row["priority"]) for row in statuses] == [("south", 1), ("north", 2)]
    assert statuses[0] == {
        "camera_id": "south", "priority": 1, "frame_size": [100, 60],
        "coverage_polygon_grid": south["coverage_polygon_grid"],
        "calibration_revision": matching.revision, "check_rmse_m": pytest.approx(0, abs=1e-7),
    }


@pytest.mark.parametrize("data,error", [
    (None, "JSON object"),
    ({"cameras": []}, "nonempty cameras list"),
    ({"cameras": [" "]}, "nonempty cameras list"),
    ({"cameras": [12]}, "nonempty cameras list"),
    ({"cameras": ["missing.json"]}, "Could not read camera calibration"),
])
def test_invalid_registry_schema_or_missing_calibration_is_rejected(tmp_path, data, error):
    path = _write(tmp_path / "cameras.json", data)
    with pytest.raises(ValueError, match=error):
        CameraRegistry.load(path, GRID)


def test_bad_entry_rejects_the_whole_registry(tmp_path):
    _write(tmp_path / "north.json", _calibration("north"))
    path = _write(tmp_path / "cameras.json", {"cameras": ["north.json", "other.json"]})
    other = tmp_path / "other.json"

    _write(other, _calibration("north"))
    with pytest.raises(ValueError, match="Duplicate camera ID 'north'"):
        CameraRegistry.load(path, GRID)

    _write(other, _calibration("south", grid_width=11))
    with pytest.raises(ValueError, match="grid dimensions must match the venue"):
        CameraRegistry.load(path, GRID)

    _write(other, _calibration("x" * 201))
    with pytest.raises(ValueError, match="at most 200 characters"):
        CameraRegistry.load(path, GRID)

    _write(other, _calibration("south", coverage_polygon_grid=[[0, 0], [10, 6], [10, 0], [0, 6]]))
    with pytest.raises(ValueError, match="Invalid camera calibration"):
        CameraRegistry.load(path, GRID)

    other.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not read camera calibration"):
        CameraRegistry.load(path, GRID)


def test_coverage_summary_distinguishes_walkable_overlap_edges_and_gaps(tmp_path):
    _write(tmp_path / "west.json", _calibration("west", right=4))
    _write(tmp_path / "central.json", _calibration("central", left=3, right=7))
    _write(tmp_path / "east.json", _calibration("east", left=7, right=9))
    registry = CameraRegistry.load(_write(tmp_path / "cameras.json", {
        "cameras": ["west.json", "central.json", "east.json"],
    }), GRID)
    walkable = np.ones((GRID[1], GRID[0]), dtype=bool)
    walkable[1, 3] = walkable[2, 9] = False

    summary = json.loads(json.dumps(registry.coverage_summary(walkable), allow_nan=False))
    assert (summary["grid_width"], summary["grid_height"]) == GRID
    assert summary["walkable_cells"] == 58
    assert summary["covered_walkable_cells"] == 53
    assert summary["uncovered_walkable_cells"] == 5
    assert summary["overlap_walkable_cells"] == 5
    assert [(camera["camera_id"], camera["covered_walkable_cells"])
            for camera in summary["cameras"]] == [("west", 23), ("central", 23), ("east", 12)]
    assert summary["pairs"] == [
        {"camera_a": "west", "camera_b": "central", "overlap_walkable_cells": 5, "relationship": "overlap"},
        {"camera_a": "west", "camera_b": "east", "overlap_walkable_cells": 0, "relationship": "disjoint"},
        {"camera_a": "central", "camera_b": "east", "overlap_walkable_cells": 0, "relationship": "adjacent"},
    ]

    walkable[:, (3, 7)] = False
    blocked = registry.coverage_summary(walkable)
    assert blocked["overlap_walkable_cells"] == 0
    assert all(pair["relationship"] == "disjoint" for pair in blocked["pairs"])


def test_coverage_summary_rejects_mask_with_incorrect_grid_or_type(tmp_path):
    _write(tmp_path / "west.json", _calibration("west"))
    registry = CameraRegistry.load(_write(tmp_path / "cameras.json", {"cameras": ["west.json"]}), GRID)
    for mask in (np.ones(GRID, dtype=bool), np.ones((GRID[1], GRID[0]))):
        with pytest.raises(ValueError, match="boolean array matching the calibrated venue grid"):
            registry.coverage_summary(mask)


def test_gate_coverage_distinguishes_one_camera_union_and_blocked_crossings(tmp_path):
    _write(tmp_path / "west.json", _calibration("west", right=5))
    _write(tmp_path / "east.json", _calibration("east", left=5))
    registry = CameraRegistry.load(_write(tmp_path / "cameras.json", {
        "cameras": ["west.json", "east.json"],
    }), GRID)
    venue = VenueLayout.from_dict({
        "width": 10, "height": 6, "exits": [[9, 4]],
        "gates": [{"id": gate_id, "position": [x, 2], "line": [[x, 1], [x, 3]], "inward": [1, 0]}
                  for gate_id, x in (("interior", 2), ("seam", 5), ("edge", 0))],
    })
    walkable = np.ones((GRID[1], GRID[0]), dtype=bool)
    assert registry.coverage_summary(walkable, gates=venue.gates)["gates"] == [
        {"gate_id": "interior", "cameras_covering_crossing": ["west"], "union_covers_crossing": True},
        {"gate_id": "seam", "cameras_covering_crossing": [], "union_covers_crossing": True},
        {"gate_id": "edge", "cameras_covering_crossing": [], "union_covers_crossing": False},
    ]

    walkable[2, 4] = False
    seam = registry.coverage_summary(walkable, gates=venue.gates)["gates"][1]
    assert seam == {"gate_id": "seam", "cameras_covering_crossing": [], "union_covers_crossing": False}
