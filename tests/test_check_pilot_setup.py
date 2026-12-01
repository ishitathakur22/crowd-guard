import json
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")

from scripts import check_pilot_setup


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def pilot_files(tmp_path):
    venue = write_json(tmp_path / "venue.json", {
        "width": 10, "height": 6, "exits": [[9, 4]],
        "gates": [{"id": gate_id, "position": [x, 2], "line": [[x, 1], [x, 3]], "inward": [1, 0]}
                  for gate_id, x in (("entry", 2), ("seam", 5), ("edge", 0))],
    })
    registry = write_json(tmp_path / "registry.json", {"cameras": ["west.json", "east.json"]})
    for name, left, right in (("west", 0, 5), ("east", 5, 10)):
        write_json(tmp_path / f"{name}.json", {
            "camera_id": name,
            "frame_size": [100, 60],
            "grid_width": 10,
            "grid_height": 6,
            "reference_points_img": [[0, 0], [100, 0], [100, 60], [0, 60]],
            "reference_points_grid": [[0, 0], [10, 0], [10, 6], [0, 6]],
            "coverage_polygon_grid": [[left, 0], [right, 0], [right, 6], [left, 6]],
            "check_points_img": [[55, 25]],
            "check_points_grid": [[5.5, 2.5]],
        })
    return venue, registry


def preflight(pilot_files, **kwargs):
    return check_pilot_setup.check_setup(*pilot_files, max_calibration_rmse_m=0.25, **kwargs)


def test_preflight_preserves_priority_and_distinguishes_gate_handoffs(pilot_files):
    report = preflight(pilot_files, count_gates=("entry", "seam"))
    assert report["status"] == "pass"
    assert [(row["camera_id"], row["priority"], row["status"]) for row in report["cameras"]] == [
        ("west", 1, "pass"), ("east", 2, "pass"),
    ]
    assert report["counting_gates"] == [
        {"gate_id": "entry", "status": "pass", "coverage": "single_camera_available", "cameras": ["west"]},
        {"gate_id": "seam", "status": "pass", "coverage": "requires_handoff", "cameras": []},
    ]
    assert report["coverage"]["uncovered_walkable_cells"] == 0
    assert report["arrival_profile"] == {"status": "not_configured", "gate_ids": []}
    assert report["physics_profile"] == {"status": "default"}


def test_preflight_distinguishes_missing_evidence_from_failed_gate_coverage(pilot_files, tmp_path):
    east_path = tmp_path / "east.json"
    calibration = json.loads(east_path.read_text(encoding="utf-8"))
    del calibration["check_points_img"]
    del calibration["check_points_grid"]
    write_json(east_path, calibration)

    incomplete = preflight(pilot_files)
    assert incomplete["status"] == "insufficient_data"
    assert incomplete["cameras"][1]["reasons"] == ["missing_independent_check_points"]
    assert incomplete["cameras"][1]["check_rmse_m"] is None
    assert incomplete["counting_gates"] == []

    blocked = preflight(pilot_files, count_gates=("edge", "typo"))
    assert blocked["status"] == "fail"
    assert blocked["counting_gates"] == [
        {"gate_id": "edge", "status": "fail", "coverage": "uncovered", "cameras": []},
        {"gate_id": "typo", "status": "fail", "coverage": "unknown_gate", "cameras": []},
    ]


def test_preflight_flags_projection_error_and_no_walkable_camera_cells(pilot_files, tmp_path):
    east_path = tmp_path / "east.json"
    calibration = json.loads(east_path.read_text(encoding="utf-8"))
    calibration["check_points_grid"] = [[6, 2.5]]
    calibration["coverage_polygon_grid"] = [[5, 0], [5.1, 0], [5.1, 0.1], [5, 0.1]]
    write_json(east_path, calibration)

    report = preflight(pilot_files)
    camera = report["cameras"][1]
    assert report["status"] == camera["status"] == "fail"
    assert camera["check_rmse_m"] == pytest.approx(0.5)
    assert camera["reasons"] == ["no_walkable_coverage", "projection_error_above_limit"]


def test_preflight_uses_runtime_arrival_and_physics_schemas(pilot_files, tmp_path):
    arrivals = write_json(tmp_path / "arrivals.json", {
        "source": "independent headcount",
        "gates": {"entry": [{"start_sec": 0, "end_sec": 1, "count": 0}]},
    })
    physics = write_json(tmp_path / "physics.json", {"parameters": {"B": 0.05}})
    report = preflight(pilot_files, arrival_profile=arrivals, physics_profile=physics)
    assert report["arrival_profile"] == {"status": "validated", "gate_ids": ["entry"]}
    assert report["physics_profile"] == {"status": "validated"}

    write_json(physics, {"parameters": {"B": -1}})
    with pytest.raises(ValueError, match="Invalid physics profile. B must be positive"):
        preflight(pilot_files, physics_profile=physics)

    data = json.loads(arrivals.read_text(encoding="utf-8"))
    data["gates"] = {"typo": data["gates"]["entry"]}
    write_json(arrivals, data)
    with pytest.raises(ValueError, match="Arrival profile names unknown venue gates. typo"):
        preflight(pilot_files, arrival_profile=arrivals)


def test_preflight_cli_exits_with_decision_and_preserves_existing_report(pilot_files, tmp_path, monkeypatch, capsys):
    venue, registry = pilot_files
    report_path = tmp_path / "preflight.json"
    args = ["check_pilot_setup.py", "--venue", str(venue), "--registry", str(registry),
            "--max-calibration-rmse-m", "0.25", "--count-gate", "edge", "--out", str(report_path)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as failed:
        check_pilot_setup.main()
    assert failed.value.code == 1
    saved = report_path.read_text(encoding="utf-8")
    assert json.loads(saved)["status"] == "fail"

    with pytest.raises(SystemExit) as cannot_overwrite:
        check_pilot_setup.main()
    assert cannot_overwrite.value.code == 2
    assert "Pilot setup check failed" in capsys.readouterr().err
    assert report_path.read_text(encoding="utf-8") == saved


def test_preflight_rejects_nonfinite_projection_limit(pilot_files):
    with pytest.raises(ValueError, match="RMSE limit must be finite and nonnegative"):
        check_pilot_setup.check_setup(*pilot_files, max_calibration_rmse_m=float("nan"))


def test_metric_depth_preflight_loads_each_requested_camera_and_reports_digest(pilot_files, tmp_path, monkeypatch):
    from backend.vision import depth_worker

    path = tmp_path / "east-depth.json"
    models = []
    probes = []

    def load(config, calibration, walls, device):
        models.append((config, calibration.camera_id, calibration.frame_size, tuple(walls), device))
        return SimpleNamespace(open=lambda: probes.append("open"), close=lambda: probes.append("close"),
                               status=lambda: {"model_sha256": "a" * 64, "requested_device": "cuda:0", "device": "cuda:0"})

    monkeypatch.setattr(depth_worker, "DepthWorker", load)
    report = preflight(pilot_files, metric_depth_configs=[("east", path)], metric_depth_device="cuda:0")

    assert models == [(path, "east", (100, 60), (), "cuda:0")]
    assert probes == ["open", "close"]
    assert report["metric_depth"] == [{"camera_id": "east", "status": "probed", "model_sha256": "a" * 64,
                                       "frame_size": (100, 60), "requested_device": "cuda:0", "device": "cuda:0",
                                       "calibration_revision": report["cameras"][1]["calibration_revision"]}]
    assert str(path) not in json.dumps(report)


def test_preflight_accepts_single_camera_and_reports_worker_timeout(pilot_files, tmp_path, monkeypatch):
    from backend.vision import depth_worker

    def stalled_probe():
        raise depth_worker.WorkerUnavailable("Metric-depth worker startup timed out")

    closed = []
    monkeypatch.setattr(depth_worker, "DepthWorker", lambda *_: SimpleNamespace(
        open=stalled_probe, close=lambda: closed.append(True),
    ))
    venue, registry = pilot_files
    calibration = registry.parent / "west.json"
    options = {"calibration_path": calibration, "max_calibration_rmse_m": 0.25}
    single = check_pilot_setup.check_setup(venue, **options)
    assert [camera["camera_id"] for camera in single["cameras"]] == ["west"]
    with pytest.raises(ValueError, match="model probe failed for west.*timed out"):
        check_pilot_setup.check_setup(venue, metric_depth_configs=[("west", tmp_path / "depth.json")], **options)
    assert closed == [True]


@pytest.mark.parametrize(("entries", "message"), [
    ([("typo", "depth.json")], "unknown cameras"),
    ([("west", "one.json"), ("west", "two.json")], "only one metric-depth config"),
])
def test_metric_depth_preflight_rejects_unknown_or_duplicate_camera_before_loading(pilot_files, entries, message):
    with pytest.raises(ValueError, match=message):
        preflight(pilot_files, metric_depth_configs=entries)
