from hashlib import sha256
import json
import time

import pytest

pytest.importorskip("cv2")

from backend.observations import ObservationFrame
from backend.simulation import SimulationEngine
from backend.venue import VenueLayout
from backend.vision.registry import CameraRegistry
from scripts.prepare_staff_coverage import main, prepare_staff_coverage
from scripts.record_pilot_events import extract_pilot_state


@pytest.fixture
def setup_files(tmp_path):
    def write(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    venue = write("venue.json", {
        "width": 8, "height": 5, "origin_m": [12, 18], "walls": [[3, 2]], "exits": [[7, 3]],
        "gates": [{"id": "entry", "position": [1, 1], "line": [[1, 0.5], [1, 1.5]], "inward": [1, 0]}],
    })
    for camera_id, left, right in (("west", 0, 5), ("east", 3, 8), ("wall", 3, 4)):
        top, bottom = (2, 3) if camera_id == "wall" else (0, 5)
        write(f"{camera_id}.json", {
            "camera_id": camera_id, "frame_size": [80, 50], "grid_width": 8, "grid_height": 5,
            "reference_points_img": [[0, 0], [80, 0], [80, 50], [0, 50]],
            "reference_points_grid": [[0, 0], [8, 0], [8, 5], [0, 5]],
            "coverage_polygon_grid": [[left, top], [right, top], [right, bottom], [left, bottom]],
        })
    registry = write("cameras.json", {"cameras": ["west.json", "east.json", "wall.json"]})
    return venue, registry


def test_staff_coverage_matches_runtime_event_hash_before_and_after_camera_loss(setup_files):
    venue_path, registry_path = setup_files
    union = prepare_staff_coverage(venue_path, registry_path)
    east = prepare_staff_coverage(venue_path, registry_path, ("east",))
    west = prepare_staff_coverage(venue_path, registry_path, ("west",))
    assert union["covered_cells"] == 39
    assert union["coverage"][2] == [True, True, True, False, True, True, True, True]
    assert east["covered_cells"] == west["covered_cells"] == 24
    assert east["coverage_sha256"] != west["coverage_sha256"]
    assert [row["camera_id"] for row in union["cameras"]] == ["west", "east", "wall"]
    digest = sha256(json.dumps(east["coverage"], separators=(",", ":")).encode("ascii")).hexdigest()
    assert east["coverage_sha256"] == digest

    venue = VenueLayout.load(venue_path)
    registry = CameraRegistry.load(registry_path, (venue.width, venue.height))
    engine = SimulationEngine(venue=venue, seed=20, shadow_mode=True)
    engine.configure_camera_priority(registry.camera_ids)
    engine.prediction_engine.horizon_minutes = 0.02
    engine.prediction_engine.snapshot_interval_sec = 0.5
    for camera_id in registry.camera_ids:
        calibration = registry.matching_calibration(camera_id, (80, 50))
        assert engine.ingest_multi_observation(ObservationFrame(
            "camera", camera_id, "fixture", 0, time.time(), time.monotonic(), (),
            calibration_revision=calibration.revision, coverage=calibration.coverage,
        ))

    def recorded_coverage():
        engine.update()
        return extract_pilot_state({"type": "state_update", "state": engine.get_state()})["observation"]

    assert recorded_coverage()["coverage_sha256"] == union["coverage_sha256"]
    engine.clear_multi_observation("west", "fixture")
    assert recorded_coverage()["coverage_sha256"] == east["coverage_sha256"]


@pytest.mark.parametrize(("camera_id", "error"), [("missing", "Unknown camera IDs"), ("wall", "no walkable floor")])
def test_staff_coverage_rejects_unavailable_counting_scope(setup_files, camera_id, error):
    with pytest.raises(ValueError, match=error):
        prepare_staff_coverage(*setup_files, (camera_id,))


def test_staff_coverage_cli_writes_new_report_without_replacing_an_existing_one(setup_files, tmp_path, monkeypatch):
    venue, registry = setup_files
    output = tmp_path / "coverage.json"
    monkeypatch.setattr("sys.argv", ["prepare_staff_coverage.py", "--venue", str(venue), "--registry", str(registry),
                                     "--camera", "east", "--out", str(output)])
    main()
    original = output.read_bytes()
    assert json.loads(original)["covered_cells"] == 24
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert output.read_bytes() == original
