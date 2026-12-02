import json
import time

from fastapi.testclient import TestClient

from backend import main
from backend.simulation import SimulationEngine
from backend.venue import VenueLayout
from backend.vision.registry import CameraRegistry


def test_external_cameras_share_coverage_and_disconnect_independently(tmp_path, monkeypatch):
    venue = VenueLayout.from_dict({
        "width": 10, "height": 6, "walls": [], "exits": [[9, 3]],
        "gates": [{"id": "entry", "position": [0, 2], "line": [[0, 1], [0, 3]], "inward": [1, 0]}],
    })
    engine = SimulationEngine(venue=venue, seed=42, shadow_mode=True)
    engine.prediction_engine.horizon_minutes = 0.02
    engine.prediction_engine.snapshot_interval_sec = 0.5

    for camera, left, right in (("north", 0, 6), ("south", 4, 10)):
        (tmp_path / f"{camera}.json").write_text(json.dumps({
            "camera_id": camera, "frame_size": [100, 60], "grid_width": 10, "grid_height": 6,
            "reference_points_img": [[0, 0], [100, 0], [100, 60], [0, 60]],
            "reference_points_grid": [[0, 0], [10, 0], [10, 6], [0, 6]],
            "coverage_polygon_grid": [[left, 0], [right, 0], [right, 6], [left, 6]],
        }), encoding="utf-8")
    manifest = tmp_path / "cameras.json"
    manifest.write_text(json.dumps({"cameras": ["north.json", "south.json"]}), encoding="utf-8")
    registry = CameraRegistry.load(manifest, (10, 6))
    engine.configure_camera_priority(registry.camera_ids)

    monkeypatch.setattr(main, "sim_engine", engine)
    monkeypatch.setattr(main, "camera_registry", registry)
    monkeypatch.setattr(main, "vision_pipeline", None)
    monkeypatch.setattr(main, "vision_task", None)
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    monkeypatch.setattr(main, "VISION_TOKEN", "synthetic-test-token")
    local = TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 5000))
    publisher = TestClient(main.app, client=("192.0.2.20", 5000))
    headers = {"Authorization": "Bearer synthetic-test-token"}

    assert local.get("/api/config").json()["vision_mode"] == "external"
    calibration = local.get("/api/vision/calibration").json()
    assert calibration["covered_walkable_cells"] == 60
    assert calibration["pairs"] == [{"camera_a": "north", "camera_b": "south",
                                      "overlap_walkable_cells": 12, "relationship": "overlap"}]
    assert calibration["gates"] == [
        {"gate_id": "entry", "cameras_covering_crossing": [], "union_covers_crossing": False},
    ]
    waiting = local.get("/api/vision/status").json()
    assert waiting["active_camera_count"] == 0 and waiting["camera_count"] == 2
    assert local.post("/api/vision/start", json={}).status_code == 409
    calibration_request = json.loads((tmp_path / "north.json").read_text(encoding="utf-8"))
    assert local.post("/api/vision/calibration", json=calibration_request).status_code == 409
    assert publisher.get("/api/vision/status", headers=headers).status_code == 403

    def payload(camera, xs):
        return {
            "camera_id": camera, "session_id": "same/test-session", "sequence": 1,
            "timestamp": time.time(), "frame_size": [100, 60],
            "calibration_revision": registry.matching_calibration(camera, (100, 60)).revision,
            "detections": [{"x": x, "y": 2.5, "track_id": index, "confidence": 0.9}
                           for index, x in enumerate(xs)],
        }

    depth = {"mode": "compare", "device": "cuda:0", "status": "degraded", "worker_restarts": 2,
             "worker_timeouts": 1, "worker_retry_in_sec": 0.5}
    north = {**payload("north", [5.1, 2.5]), "metric_depth": depth}
    south = payload("south", [5.3, 8.5])
    assert publisher.post("/ingest/vision", json=north).status_code == 401
    assert publisher.post("/ingest/vision", json={**south, "camera_id": "unknown"}, headers=headers).status_code == 409
    assert publisher.post("/ingest/vision", json={**south, "calibration_revision": "old"}, headers=headers).status_code == 409
    assert publisher.post("/ingest/vision", json={**south, "metric_depth": {**depth, "detail": "private/path"}},
                          headers=headers).status_code == 422
    assert publisher.post("/ingest/vision", json=south, headers=headers).status_code == 200
    assert publisher.post("/ingest/vision", json=north, headers=headers).status_code == 200
    conflicting_duplicate = {**north, "metric_depth": {**depth, "device": "cpu"}}
    assert publisher.post("/ingest/vision", json=conflicting_duplicate, headers=headers).status_code == 409

    engine.update()
    state = local.get("/api/state").json()
    observation = state["observation"]
    assert observation["active_camera_count"] == 2 and observation["observed_count"] == 3
    assert observation["coverage"][2] == [True] * 10
    assert sorted(person["x"] for person in state["real_agents"]) == [2.5, 5.1, 8.5]
    assert len({person["id"] for person in state["real_agents"]}) == 3
    assert state["forecast_source"] == "observed"
    assert observation["cameras"][0]["metric_depth"] == {"frames_sampled": 0, "frames_timed_out": 0,
                                                           "worker_recoveries": 0, "worker_failures": 0, **depth}
    assert "metric_depth" not in observation["cameras"][1]
    status = local.get("/api/vision/status").json()
    assert status["cameras"][0]["observation"]["metric_depth"]["device"] == "cuda:0"
    with monkeypatch.context() as expired:
        expired.setattr(engine, "_observation_max_age", 0.000001)
        stale = local.get("/api/vision/status").json()["cameras"][0]["observation"]
        assert stale["status"] == "stale" and "metric_depth" not in stale
    shared_track = next(person["track_id"] for person in state["real_agents"] if person["x"] == 5.1)

    disconnect = "/ingest/vision/same%2Ftest-session"
    assert publisher.delete(disconnect, headers=headers).status_code == 422
    assert publisher.delete(disconnect, params={"camera_id": "north"}, headers=headers).status_code == 200
    engine.update()
    state = local.get("/api/state").json()
    observation = state["observation"]
    assert observation["active_camera_count"] == 1 and observation["observed_count"] == 2
    assert observation["coverage"][2] == [False] * 4 + [True] * 6
    assert next(person["track_id"] for person in state["real_agents"] if person["x"] == 5.3) == shared_track
    assert all("metric_depth" not in camera for camera in observation["cameras"])
    assert publisher.post("/ingest/vision", json={**north, "sequence": 2}, headers=headers).status_code == 409

    replacement = {**payload("north", [2.5]), "session_id": "new-session"}
    assert publisher.post("/ingest/vision", json=replacement, headers=headers).status_code == 200
    engine.update()
    replacement_status = local.get("/api/vision/status").json()["cameras"][0]["observation"]
    assert replacement_status["session_id"] == "http:new-session"
    assert replacement_status["status"] == "fresh" and "metric_depth" not in replacement_status
