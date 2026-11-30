import json
import time

import numpy as np
import pytest

from backend.ingress import MeasuredGateArrivals
from backend.metrics import displacement_errors, exit_time_curve, nearest_neighbor_distances, overlap_rate
from backend.observations import ObservationFrame, ObservationPerson, rasterize_coverage
from backend.venue import VenueLayout
from scripts.eval_venue import (
    count_gate_crossings, evaluate, load_frames, load_manual_headcounts, score_advisories,
    score_gate_count_windows, score_manual_headcounts,
)


@pytest.fixture
def venue():
    return VenueLayout.from_dict({
        "width": 8,
        "height": 5,
        "origin_m": [100, 20],
        "walls": [[3, 0]],
        "gates": [{"id": "north", "position": [1, 1], "line": [[1, 0], [1, 3]], "inward": [1, 0]}],
        "exits": [[7, 2]],
    })


def test_person_metrics_on_missing_and_reordered_tracks():
    positions = [(0, 0), (0.5, 0), (0, 3)]
    assert np.allclose(nearest_neighbor_distances(positions), [0.5, 0.5, 3])
    assert overlap_rate(positions, [0.3, 0.3, 0.3]) == pytest.approx(2 / 3)
    assert overlap_rate([(0, 0)], [0.3]) is None
    assert nearest_neighbor_distances([]).size == 0
    assert exit_time_curve([4, 2], [0, 2, 3, 4]).tolist() == [0, 1, 1, 2]
    observed = {(1, "b"): (0, 0), (1, "a"): (1, 0), (2, "a"): (2, 0)}
    predicted = {(1, "a"): (2, 0), (1, "b"): (0, 2), (2, "a"): (3, 0), (2, "b"): (0, 0)}
    assert displacement_errors(predicted, observed) == {
        "ade_m": pytest.approx(4 / 3), "fde_m": 1, "matched_samples": 3, "final_matched_tracks": 1,
    }
    assert displacement_errors(predicted, {(1, "b"): (0, 0)})["fde_m"] is None


def test_observation_time_and_non_square_polygon():
    now = time.monotonic()
    frame = ObservationFrame(
        "camera", "north", "capture", 0, 100, now, (),
        coverage=((0, 0), (3, 0), (3, 2), (0, 2)), capture_monotonic=now - 4,
    )
    mask = rasterize_coverage(frame.coverage, 8, 5)
    assert mask.shape == (5, 8)
    assert mask[:2, :3].all() and mask.sum() == 6
    assert frame.age(now) == 4


def test_gate_intervals_and_direction(venue):
    assert venue.world_to_grid((101, 22)) == (1, 2)
    assert venue.grid()[0][3] == "wall"
    positions = {
        1: (ObservationPerson(0.7, 0.5, 1), ObservationPerson(1.5, 0.5, 2)),
        2: (ObservationPerson(1.1, 0.5, 1), ObservationPerson(0.9, 0.5, 2)),
    }
    assert count_gate_crossings(positions, venue, 0, 3, 1) == {"north": 1}
    assert count_gate_crossings(positions, venue, 0, 3, 0.5) == {"north": 0}
    assert count_gate_crossings(positions, venue, 1.5, 1.9, 1) == {"north": 1}
    assert count_gate_crossings(positions, venue, 1.9, 3, 1) == {"north": 0}
    assert venue.gates[0].inward_crossing_fraction((0.5, 4), (1.5, 4)) is None
    arrivals = MeasuredGateArrivals("fixture", {"north": [
        {"start_sec": 0, "end_sec": 10, "count": 10},
        {"start_sec": 10, "end_sec": 20, "count": 20},
    ]})
    assert arrivals.expected_by_gate(8, 6) == {"north": 10}
    assert arrivals.expected_by_gate(40, 5) == {"north": 0}


def test_venue_eval_uses_later_reference_only_for_matching_horizons(venue):
    cameras = {5: (ObservationPerson(3.5, 2.5),)}
    truth = {5: (ObservationPerson(3.5, 2.5),), 6: (ObservationPerson(4.5, 2.5),)}
    polygon = ((0, 0), (8, 0), (8, 5), (0, 5))
    report = evaluate(venue, cameras, truth, polygon, [5], [1, 2], 1, 0.01, 42)
    assert report["observations_per_horizon"] == {"1": 1, "2": 0}
    result = report["by_horizon_sec"]["1"][0]
    assert result["camera_count_error_people"] == 0
    assert result["persistence"]["density_mae_people_m2"] > 0
    assert result["persistence"]["occupancy_error_people"] == 0
    summary = report["summary_by_horizon_sec"]
    assert summary["1"]["paired_samples"] == 1 and summary["2"]["paired_samples"] == 0
    assert summary["1"]["occupancy_error_people"]["skill_vs_persistence"] is None
    assert summary["2"]["density_mae_people_m2"] is None
    warning = report["forecast_cells_by_cut"][0]
    assert warning["matched_future_samples"] == 1 and warning["requested_future_samples"] == 2
    assert warning["false_alert_cells"] is None


def test_replay_frame_provenance_detects_calibration_drift(tmp_path):
    path = tmp_path / "observations.jsonl"
    row = {"camera_id": "north", "calibration_sha256": "calibration-a",
           "timestamp_sec": 1.0, "people": []}
    path.write_text(json.dumps(row), encoding="utf-8")
    provenance = {}
    assert load_frames(path, expected_camera="north",
                       expected_calibration_sha256="calibration-a", provenance=provenance) == {1.0: ()}
    assert provenance["calibration_verified"] is True
    with pytest.raises(ValueError, match="different camera calibration"):
        load_frames(path, expected_camera="north", expected_calibration_sha256="calibration-b")

    rows = [row, {**row, "timestamp_sec": 2.0, "camera_id": "another"}]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="multiple cameras"):
        load_frames(path)


def test_advisory_lead_time_requires_reference_coverage():
    mask = np.ones((5, 15), dtype=bool)
    truth = np.full(mask.shape, np.inf)
    truth[2, 2] = 60
    alerts = [
        {"cell_x": 3, "cell_y": 2, "eta_sec": 60, "warning_id": "near"},
        {"cell_x": 12, "cell_y": 2, "eta_sec": 120, "warning_id": "far"},
    ]
    matched, unknown = score_advisories(alerts, mask, truth, fully_sampled=False)
    assert matched["lead_time_sec"] == 60 and matched["outcome"] == "matched"
    assert unknown["outcome"] == "insufficient_reference"
    assert score_advisories(alerts, mask, truth, fully_sampled=True)[1]["outcome"] == "false_alert"


def test_manual_headcounts_match_timestamps_and_only_count_visible_people(venue, tmp_path):
    path = tmp_path / "headcounts.json"
    path.write_text(json.dumps([
        {"timestamp_sec": 3, "people": 2},
        {"timestamp_sec": 1.09, "people": 0},
        {"timestamp_sec": 2, "people": 2},
    ]), encoding="utf-8")
    counts = load_manual_headcounts(path)
    camera = {
        1.1: (),
        2.0: (ObservationPerson(2, 2, "same"), ObservationPerson(2, 2, "same"),
              ObservationPerson(3, 0), ObservationPerson(7, 3)),
    }
    polygon = ((0, 0), (6, 0), (6, 5), (0, 5))
    report = score_manual_headcounts(venue, camera, polygon, counts, 0.15)
    assert report["paired_samples"] == report["distinct_detector_frames"] == 2
    assert report["unmatched_timestamps_sec"] == [3]
    assert report["samples"][0]["detected_people"] == 0
    assert report["samples"][1]["detected_people"] == 1
    assert report["mae_people"] == 0.5
    assert report["mean_bias_people"] == -0.5


@pytest.mark.parametrize("rows", [
    [{"timestamp_sec": 0, "people": True}],
    [{"timestamp_sec": -1, "people": 0}],
    [{"timestamp_sec": 1, "people": 0}, {"timestamp_sec": 1.0, "people": 0}],
])
def test_invalid_manual_headcount_records_are_rejected(tmp_path, rows):
    path = tmp_path / "headcounts.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError):
        load_manual_headcounts(path)


def test_gate_validation_distinguishes_empty_frames_from_missing_tracks_or_coverage(venue):
    window = {"gate_id": "north", "start_sec": 0.2, "end_sec": 1.2, "count": 1}
    tracked = {
        0: (ObservationPerson(0.5, 1, "crossing"),),
        0.5: (ObservationPerson(1.25, 1, "crossing"),),
        1.0: (), 1.5: (),
    }
    row, = score_gate_count_windows(tracked, venue, [window], 0.51)
    assert row["status"] == "scored" and row["detected"] == 1
    empty, = score_gate_count_windows(dict.fromkeys(tracked, ()), venue, [window], 0.51)
    assert empty["status"] == "scored" and empty["detected"] == 0
    untracked, = score_gate_count_windows(
        {**dict.fromkeys(tracked, ()), 0.5: (ObservationPerson(1, 1),)}, venue, [window], 0.51
    )
    assert untracked["status"] == "missing_track_ids" and untracked["detected"] is None
    partial, = score_gate_count_windows(
        {**tracked, 1.0: (ObservationPerson(1, 1),)}, venue, [window], 0.51
    )
    assert partial["status"] == "partial_tracking" and partial["detected"] == 1
    assert partial["untracked_person_samples"] == 1 and partial["absolute_error_people"] is None
    sparse, = score_gate_count_windows({0: (), 1.5: ()}, venue, [window], 0.51)
    assert sparse["status"] == "missing_frame_coverage" and sparse["absolute_error_people"] is None
    outside, = score_gate_count_windows(
        tracked, venue, [window], 0.51, coverage_contains=lambda x, y: x >= 2
    )
    assert outside["status"] == "gate_outside_coverage" and outside["detected"] is None
