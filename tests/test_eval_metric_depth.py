from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from backend.venue import VenueLayout
from scripts.eval_metric_depth import evaluate, main, project_homography


@pytest.fixture
def calibration_inputs():
    venue = {
        "width": 10, "height": 6, "origin_m": [12, 24], "walls": [[1, 1]], "exits": [[8, 5]],
        "gates": [{"id": "entry", "position": [0, 2], "line": [[0, 1], [0, 3]], "inward": [1, 0]}],
    }
    calibration = {
        "camera_id": "north", "frame_size": [100, 60], "grid_width": 10, "grid_height": 6,
        "reference_points_img": [[0, 0], [100, 0], [100, 60], [0, 60]],
        "reference_points_grid": [[0, 6], [9, 6], [9, 0], [0, 0]],
        "coverage_polygon_grid": [[0, 0], [9, 0], [9, 6], [0, 6]],
    }
    model = {
        "format_version": 1, "camera_id": "north", "frame_size": [100, 60],
        "intrinsics_px": {"fx": 50, "fy": 50, "cx": 50, "cy": 30},
        "camera_to_grid_rotation": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        "camera_origin_grid_m": [5, 3, 5],
    }
    return venue, calibration, model


def sample(pixel, reference, depth):
    return {"pixel": pixel, "reference_grid": reference, "depth_m": depth}


def test_projection_reports_paired_errors_and_preserves_method_specific_evidence(calibration_inputs):
    venue, calibration, model = calibration_inputs
    rows = [
        sample([60, 35], [6, 2.5], 5),
        sample([70, 35], [7, 2.5], None),
        sample([55, 35], [5.5, 2.5], 0),
        sample([55, 45], [5.5, 1.5], 4),
        sample([95, 35], [8.75, 2.5], 5.2),
        sample([21, 41], [2.1, 1.9], 5),
        sample([0, 0], [0.5, 5.5], 5),
        sample([-1, 8], [0.5, 5], 5),
        sample([15, 45], [1.5, 1.5], 5),
        sample([30, 45], None, 5),
    ]
    report = evaluate(VenueLayout.from_dict(venue), calibration, model, rows, floor_tolerance=0.25)
    assert report["status"] == "compared"
    assert report["input_samples"] == 10
    assert report["eligible_samples"] == 6
    assert report["excluded_by_reason"] == {
        "homography_fit_pixel": 1, "pixel_outside_frame": 1, "reference_outside_walkable_coverage": 1,
        "missing_reference": 1,
    }
    assert report["metric_depth"]["status_counts"] == {
        "scored": 2, "missing_depth": 1, "invalid_depth": 1, "outside_floor_tolerance": 1,
        "outside_walkable_coverage": 1,
    }
    assert report["homography"]["status_counts"] == {"scored": 5, "outside_walkable_coverage": 1}
    paired = report["paired"]
    assert paired["samples"] == 1
    assert paired["homography"]["mean_error_m"] == pytest.approx(0.6)
    assert paired["homography"]["rmse_m"] == pytest.approx(0.6)
    assert paired["metric_depth"]["mean_error_m"] == pytest.approx(0)
    assert paired["mean_depth_minus_homography_error_m"] == pytest.approx(-0.6)


@pytest.mark.parametrize(("changes", "message"), [
    ({"camera_id": "south"}, "ID and frame size"),
    ({"frame_size": [200, 120]}, "ID and frame size"),
    ({"camera_to_grid_rotation": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]}, "proper rotation"),
    ({"intrinsics_px": {"fx": 0, "fy": 50, "cx": 50, "cy": 30}}, "fx and fy"),
])
def test_rejects_mismatched_and_invalid_camera_models(calibration_inputs, changes, message):
    venue, calibration, model = calibration_inputs
    with pytest.raises(ValueError, match=message):
        evaluate(VenueLayout.from_dict(venue), calibration, {**model, **changes}, [], floor_tolerance=0.25)


def test_homography_horizon_is_unprojectable():
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -50.0]])
    calibration = SimpleNamespace(aggregator=SimpleNamespace(homography_matrix=matrix))
    assert project_homography(calibration, (50.0, 25.0)) is None


def test_missing_depth_only_is_insufficient_and_baseline_remains_available(calibration_inputs):
    venue, calibration, model = calibration_inputs
    report = evaluate(VenueLayout.from_dict(venue), calibration, model,
                      [sample([60, 35], [6, 2.5], None)], floor_tolerance=0.25)
    assert report["status"] == "insufficient_data"
    assert report["homography"]["scored_samples"] == 1
    assert report["metric_depth"]["mean_error_m"] is None
    assert report["paired"]["mean_depth_minus_homography_error_m"] is None


def test_cli_fingerprints_inputs_and_refuses_to_replace_existing_report(calibration_inputs, tmp_path, monkeypatch):
    paths = {key: tmp_path / f"{key}.json" for key in ("venue", "calibration", "camera_model", "samples")}
    for key, value in zip(("venue", "calibration", "camera_model"), calibration_inputs, strict=True):
        paths[key].write_text(json.dumps(value), encoding="utf-8-sig")
    paths["samples"].write_text(json.dumps(sample([60, 35], [6, 2.5], 5)) + "\n", encoding="utf-8")
    output = tmp_path / "report.json"
    args = ["eval_metric_depth.py", "--floor-tolerance-m", "0.25", "--out", str(output)]
    args += [value for key, path in paths.items() for value in (f"--{key.replace('_', '-')}", str(path))]
    monkeypatch.setattr("sys.argv", args)
    main()
    original = output.read_bytes()
    assert json.loads(original)["inputs_sha256"] == {
        key: sha256(path.read_bytes()).hexdigest() for key, path in paths.items()
    }
    with pytest.raises(SystemExit) as exists:
        main()
    assert exists.value.code == 2
    assert output.read_bytes() == original
