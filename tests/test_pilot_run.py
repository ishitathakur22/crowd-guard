import json

import numpy as np
import pytest

from scripts import run_pilot
from scripts.eval_venue import fingerprint


def test_forecast_cuts_only_use_causal_detector_frames():
    frames = {0.75: (), 1.125: (), 2.0: ()}
    assert run_pilot.select_cuts(frames, [1.0, 2.0], 0.25) == [
        {"planned_sec": 1.0, "forecast_origin_sec": 0.75, "frame_age_sec": 0.25},
        {"planned_sec": 2.0, "forecast_origin_sec": 2.0, "frame_age_sec": 0.0},
    ]
    with pytest.raises(ValueError, match="at or before cut"):
        run_pilot.select_cuts(frames, [1.0], 0.2)
    with pytest.raises(ValueError, match="same detector frame"):
        run_pilot.select_cuts(frames, [0.875, 1.0], 0.25)


@pytest.fixture
def study(tmp_path):
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "pilot.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 60))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG video writing is unavailable")
    try:
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        for _ in range(42):
            writer.write(frame)
    finally:
        writer.release()

    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    venue = write("venue.json", {
        "width": 8, "height": 5, "walls": [], "exits": [[7, 2]],
        "gates": [{"id": "A", "position": [1, 2], "line": [[1, 1], [1, 3]], "inward": [1, 0]}],
    })
    calibration = write("camera.json", {
        "camera_id": "fixture-camera", "frame_size": [80, 60], "grid_width": 8, "grid_height": 5,
        "reference_points_img": [[0, 0], [80, 0], [80, 60], [0, 60]],
        "reference_points_grid": [[0, 0], [8, 0], [8, 5], [0, 5]],
        "coverage_polygon_grid": [[0, 0], [8, 0], [8, 5], [0, 5]],
        "check_points_img": [[10, 12]], "check_points_grid": [[1, 1]],
    })
    gate_counts = write("gates.json", [{"gate_id": "A", "start_sec": 0, "end_sec": 3, "count": 1}])
    headcounts = write("headcounts.json", [
        {"timestamp_sec": 1, "people": 1}, {"timestamp_sec": 2, "people": 0},
        {"timestamp_sec": 3, "people": 1},
    ])
    observations = []
    calibration_hash, video_hash = fingerprint(calibration), fingerprint(video)
    for tick in range(42):
        observations.append({
            "timestamp_sec": tick / 10, "camera_id": "fixture-camera",
            "calibration_sha256": calibration_hash, "video_sha256": video_hash,
            "people": [{"x": 0.5 + tick / 30, "y": 2.0, "track_id": "walker"}],
        })
    detections = tmp_path / "provided.jsonl"
    detections.write_text("\n".join(map(json.dumps, observations)), encoding="utf-8")
    truth = tmp_path / "truth.jsonl"
    truth.write_text("\n".join(json.dumps({
        "timestamp_sec": row["timestamp_sec"], "people": row["people"],
    }) for row in observations if row["timestamp_sec"] in {1, 2, 3, 4}), encoding="utf-8")
    manifest = {
        "venue": venue.name, "calibration": calibration.name, "video": video.name,
        "headcounts": headcounts.name, "gate_counts": gate_counts.name,
        "reference_label": "synthetic replay test", "step": 1, "horizons": [1],
        "tolerance": 0.2,
    }
    spatial_manifest = write("pilot.json", {**manifest, "annotations": truth.name, "cuts": [1.05, 2.05, 3.05]})
    count_manifest = write("counts-only.json", manifest)
    return spatial_manifest, count_manifest, detections


def test_pilot_generated_export_scores_forecast_and_publishes_only_aggregate(study, tmp_path, monkeypatch):
    spatial_manifest, _, detector_input = study
    checkpoint = tmp_path / "detector.pt"
    checkpoint.write_bytes(b"stub model")

    def generate(bundle, weights, export_path):
        assert weights == checkpoint and bundle.video_info.frame_size == (80, 60)
        export_path.write_bytes(detector_input.read_bytes())

    monkeypatch.setattr(run_pilot, "_export_video", generate)
    result_dir = tmp_path / "result"
    result = run_pilot.run_pilot(spatial_manifest, result_dir, weights=checkpoint)

    assert result["spatial_forecast"]["observations_per_horizon"] == {"1": 3}
    assert result["spatial_forecast"]["status"] == "scored"
    assert result["gate_crossings"][0]["detected"] == 1
    assert len(result["spatial_forecast"]["headcounts_at_cuts"]) == 3
    assert result["detector_export"]["source"] == "generated"
    assert result["detector_export"]["calibration_verified"]
    assert result["detector_export"]["video_verified"]
    assert result["inputs_sha256"]["weights"] == fingerprint(checkpoint)
    assert {p.name for p in result_dir.iterdir()} == {"report.json"}
    assert json.loads((result_dir / "report.json").read_text(encoding="utf-8"))["reference_label"] == (
        "synthetic replay test"
    )
    with pytest.raises(FileExistsError):
        run_pilot.run_pilot(spatial_manifest, result_dir, weights=checkpoint)


def test_pilot_provided_frames_support_manual_counts_without_spatial_annotations(study, tmp_path, monkeypatch):
    _, count_manifest, detections = study

    def no_export(*_args):
        pytest.fail("provided detections unexpectedly opened the detector")

    monkeypatch.setattr(run_pilot, "_export_video", no_export)
    result_dir = tmp_path / "count-result"
    result = run_pilot.run_pilot(count_manifest, result_dir, detections=detections, keep_detections=True)

    assert result["spatial_forecast"]["status"] == "not_scored"
    assert result["manual_headcounts"] is not None
    assert result["gate_crossings"][0]["detected"] == 1
    assert result["detector_export"]["source"] == "provided"
    assert result["timing_sec"]["generate_detections"] is None
    assert (result_dir / "detections.jsonl").read_bytes() == detections.read_bytes()


def test_pilot_unverified_preexport_cannot_publish(study, tmp_path):
    spatial_manifest, _, detections = study
    rows = [json.loads(line) for line in detections.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("calibration_sha256")
        row.pop("camera_id")
    detections.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    output = tmp_path / "unverified-result"
    with pytest.raises(ValueError, match="verified camera ID"):
        run_pilot.run_pilot(spatial_manifest, output, detections=detections)
    assert not output.exists()
    assert not list(tmp_path.glob(".crowdguard-pilot-*"))


def test_pilot_rejects_detections_from_a_different_clip_with_same_calibration(study, tmp_path):
    spatial_manifest, _, detections = study
    rows = [json.loads(line) for line in detections.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["video_sha256"] = "0" * 64
    detections.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    output = tmp_path / "wrong-clip"
    with pytest.raises(ValueError, match="matching video fingerprint"):
        run_pilot.run_pilot(spatial_manifest, output, detections=detections)
    assert not output.exists()
