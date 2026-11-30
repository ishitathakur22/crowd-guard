import json

import pytest

pytest.importorskip("cv2")

from scripts import prepare_pilot


def _write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def pilot_folder(tmp_path):
    _write_json(tmp_path / "venue.json", {
        "width": 8,
        "height": 5,
        "gates": [{"id": "north", "position": [1, 1], "line": [[1, 0], [1, 3]], "inward": [1, 0]}],
        "exits": [[7, 2]],
    })
    _write_json(tmp_path / "calibration.json", {
        "grid_width": 8,
        "grid_height": 5,
        "camera_id": "fixed-camera",
        "frame_size": [80, 50],
        "reference_points_img": [[0, 0], [80, 0], [80, 50], [0, 50]],
        "reference_points_grid": [[0, 0], [8, 0], [8, 5], [0, 5]],
        "coverage_polygon_grid": [[0, 0], [8, 0], [8, 5], [0, 5]],
        "check_points_img": [[20, 30]],
        "check_points_grid": [[2, 3]],
    })
    (tmp_path / "recording.mp4").write_bytes(b"Video metadata is mocked in these tests.")
    _write_json(tmp_path / "manual headcounts.json", [{"timestamp_sec": 5, "people": 0}])
    _write_json(tmp_path / "gate_counts.json", [{"gate_id": "north", "start_sec": 4, "end_sec": 6, "count": 1}])
    return tmp_path


def _manifest(folder, **overrides):
    path = folder / "pilot.json"
    _write_json(path, {
        "venue": "venue.json",
        "calibration": "calibration.json",
        "video": "recording.mp4",
        "headcounts": "manual headcounts.json",
        "reference_label": "test recording",
        **overrides,
    })
    return path


def test_count_only_intake_reports_missing_forecast_reference(pilot_folder, monkeypatch):
    expected = prepare_pilot.VideoInfo((80, 50), 25.0, 250)
    monkeypatch.setattr(prepare_pilot, "_inspect_video", lambda path: expected)

    data = prepare_pilot.load_pilot_inputs(_manifest(pilot_folder), inspect_video=True)

    assert data.headcounts == ({"timestamp_sec": 5.0, "people": 0},)
    assert data.annotations_path is None and data.annotations == {}
    assert data.gate_counts_path is None and data.gate_counts == ()
    assert data.video_info.duration_sec == 10.0
    assert data.video_path == pilot_folder / "recording.mp4"
    assert set(data.fingerprints) == {"manifest", "video", "calibration", "headcounts", "venue"}
    assert data.describe()["forecast_reference"] == "unavailable"


def test_spatial_intake_reports_nominal_future_matches(pilot_folder):
    path = pilot_folder / "positions.jsonl"
    path.write_text('{"timestamp_sec": 5, "people": []}\n'
                    '{"timestamp_sec": 7, "people": [{"x": 3.5, "y": 2.5}]}\n', encoding="utf-8")
    manifest = _manifest(pilot_folder, annotations=path.name, gate_counts="gate_counts.json",
                         headcounts=None, cuts=[5], horizons=[2, 4], step=2)

    data = prepare_pilot.load_pilot_inputs(manifest)

    assert data.headcounts == ()
    assert data.gate_counts[0]["count"] == 1
    assert data.describe()["nominal_cut_horizon_reference_matches"] == {"2": 1, "4": 0}


def test_mismatched_decoded_resolution_and_duration(pilot_folder, monkeypatch):
    manifest = _manifest(pilot_folder)
    monkeypatch.setattr(prepare_pilot, "_inspect_video", lambda path: prepare_pilot.VideoInfo((64, 50), 25, 250))
    with pytest.raises(ValueError, match="does not match calibration resolution"):
        prepare_pilot.load_pilot_inputs(manifest, inspect_video=True)

    monkeypatch.setattr(prepare_pilot, "_inspect_video", lambda path: prepare_pilot.VideoInfo((80, 50), 25, 25))
    with pytest.raises(ValueError, match="outside the video duration"):
        prepare_pilot.load_pilot_inputs(manifest, inspect_video=True)


def test_requires_independent_calibration_check_points(pilot_folder):
    path = pilot_folder / "calibration.json"
    data = json.loads(path.read_text())
    data.pop("check_points_img")
    data.pop("check_points_grid")
    _write_json(path, data)
    with pytest.raises(ValueError, match="independently measured"):
        prepare_pilot.load_pilot_inputs(_manifest(pilot_folder))


def test_gate_counts_reject_duplicate_windows(pilot_folder):
    path = pilot_folder / "gate_counts.json"
    rows = json.loads(path.read_text())
    rows.append({"gate_id": "north", "start_sec": 4, "end_sec": 6, "count": 0})
    _write_json(path, rows)
    with pytest.raises(ValueError, match="duplicate gate count window"):
        prepare_pilot.load_pilot_inputs(_manifest(pilot_folder, gate_counts=path.name))


def test_intake_needs_independent_reference(pilot_folder):
    with pytest.raises(ValueError, match="provide independent headcounts"):
        prepare_pilot.load_pilot_inputs(_manifest(pilot_folder, headcounts=None))
