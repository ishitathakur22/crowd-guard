import json
import time

import numpy as np
import pytest

from backend.ingress import MeasuredGateArrivals
from backend.metrics import displacement_errors, exit_time_curve, nearest_neighbor_distances, overlap_rate
from backend.observations import ObservationFrame, ObservationPerson, rasterize_coverage
from backend.prediction import PredictionEngine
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


@pytest.fixture
def warning_replay(venue, monkeypatch):
    clear = np.zeros((venue.height, venue.width))
    busy = clear.copy()
    # One 20-person count makes the nine surrounding density neighborhoods breach.
    busy[2, 2] = 20
    polygon = ((0, 0), (venue.width, 0), (venue.width, venue.height), (0, venue.height))

    def replay(truth, busy_horizons, *, horizons=(1, 2), cuts=(5,), tolerance=0):
        def forecast(engine, *_args, sim_time_sec, **_options):
            grids = [(offset, busy if offset in busy_horizons else clear)
                     for offset in range(1, max(horizons) + 1)]
            engine.last_forecast_grids = grids
            engine._build_eta_maps(grids, sim_time_sec)
            return [engine._snapshot_from_density(grid, offset) for offset, grid in grids]

        monkeypatch.setattr(PredictionEngine, "forecast", forecast)
        return evaluate(venue, dict.fromkeys(cuts, ()), truth, polygon, cuts, horizons, 1,
                        tolerance, seed=42)

    return replay


def test_warning_replay_uses_first_native_breach_and_respects_each_horizon(warning_replay):
    crowd = tuple(ObservationPerson(2.5, 2.5, i) for i in range(20))
    report = warning_replay({5: (), 5.25: crowd, 5.5: crowd, 6: (), 7: ()}, {2})

    # The short-lived breach clears before either point-in-time reference.
    snapshots = report["summary_by_horizon_sec"]
    assert snapshots["1"]["model_breaches"]["observed_breach_cells"] == 0
    assert snapshots["2"]["model_breaches"]["false_alert_cells"] == 9

    short = report["warning_summary_by_horizon_sec"]["1"]
    assert short["fully_sampled_cuts"] == 1
    assert short["observed_breach_cells"] == short["missed_alert_cells"] == 9
    assert short["true_alert_cells"] == short["false_alert_cells"] == 0
    assert short["lead_time_sec"] is None
    assert short["operator_advisories"]["issued"] == 0

    long = report["warning_summary_by_horizon_sec"]["2"]
    assert long["fully_sampled_cuts"] == 1
    assert long["observed_breach_cells"] == long["true_alert_cells"] == 9
    assert long["missed_alert_cells"] == long["false_alert_cells"] == 0
    assert long["lead_time_sec"] == {"min": 0.25, "median": 0.25, "max": 0.25}
    assert long["operator_advisories"] == {
        "issued": 1, "matched": 1, "false_alerts": 0, "unverified": 0,
        "lead_time_sec": {"min": 0.25, "median": 0.25, "max": 0.25},
        "eta_error_sec": {"min": 1.75, "median": 1.75, "max": 1.75},
    }
    assert report["forecast_cells_by_cut"][0]["lead_times_sec"] == [0.25] * 9


def test_warning_replay_distinguishes_a_missing_endpoint_from_explicit_empty(warning_replay):
    report = warning_replay({5: (), 5.5: ()}, {1}, horizons=(1,))
    incomplete = report["warning_summary_by_horizon_sec"]["1"]
    assert incomplete["requested_cuts"] == incomplete["cuts_with_initial_reference"] == 1
    assert incomplete["cuts_with_future_reference"] == 1
    assert incomplete["fully_sampled_cuts"] == 0
    assert incomplete["false_alert_cells"] is None
    assert incomplete["unverified_alert_cells"] == 9
    assert incomplete["lead_time_sec"] is None
    assert incomplete["operator_advisories"]["unverified"] == 1

    report = warning_replay({5: (), 6: ()}, {1}, horizons=(1,))
    complete = report["warning_summary_by_horizon_sec"]["1"]
    assert complete["fully_sampled_cuts"] == 1
    assert complete["observed_breach_cells"] == complete["missed_alert_cells"] == 0
    assert complete["false_alert_cells"] == 9
    assert complete["unverified_alert_cells"] == 0
    assert complete["operator_advisories"]["false_alerts"] == 1


def test_warning_summary_keeps_partial_and_complete_cuts_distinct(warning_replay):
    # Both cuts have a two-second endpoint. Only the second has the earlier forecast slot.
    report = warning_replay({5: (), 7: (), 10: (), 11: (), 12: ()}, {2},
                            horizons=(2,), cuts=(5, 10))
    summary = report["warning_summary_by_horizon_sec"]["2"]
    assert summary["requested_cuts"] == summary["cuts_with_future_reference"] == 2
    assert summary["fully_sampled_cuts"] == 1
    assert summary["false_alert_cells"] == summary["unverified_alert_cells"] == 9


def test_warning_replay_requires_reference_at_or_before_the_cut(warning_replay):
    report = warning_replay({5.125: (), 6: ()}, {1}, horizons=(1,), tolerance=0.25)

    assert report["headcounts_at_cuts"] == []
    snapshot = report["summary_by_horizon_sec"]["1"]
    assert snapshot["paired_samples"] == 1
    assert snapshot["model_breaches"]["paired_samples"] == 0
    warning = report["warning_summary_by_horizon_sec"]["1"]
    assert warning["cuts_with_initial_reference"] == warning["cuts_with_future_reference"] == 0
    assert warning["observed_breach_cells"] is None
    assert warning["true_alert_cells"] is None
    assert warning["missed_alert_cells"] is None
    assert warning["false_alert_cells"] is None
    assert warning["lead_time_sec"] is None


def test_warning_window_excludes_reference_after_horizon(warning_replay):
    crowd = tuple(ObservationPerson(2.5, 2.5, i) for i in range(20))
    report = warning_replay({5: (), 6.125: crowd}, {1}, horizons=(1,), tolerance=0.25)

    # Endpoint density can pair within tolerance while warning outcomes stay causal.
    snapshot = report["summary_by_horizon_sec"]["1"]
    assert snapshot["model_breaches"]["true_alert_cells"] == 9
    warning = report["warning_summary_by_horizon_sec"]["1"]
    assert warning["cuts_with_initial_reference"] == 1
    assert warning["cuts_with_future_reference"] == warning["fully_sampled_cuts"] == 0
    assert warning["observed_breach_cells"] is None
    assert warning["false_alert_cells"] is None
    assert warning["unverified_alert_cells"] == 9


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


def test_advisory_scores_eta_and_leaves_unobserved_floor_unverified():
    walkable = np.ones((5, 15), dtype=bool)
    neighborhood = walkable.copy()
    neighborhood[2, [1, 10]] = False
    first_breach = np.full(walkable.shape, np.inf)
    first_breach[2, 1] = 1
    first_breach[2, 3] = 3
    alerts = [
        {"cell_x": 2, "cell_y": 2, "eta_sec": 5, "warning_id": "matched"},
        {"cell_x": 12, "cell_y": 2, "eta_sec": 5, "warning_id": "unverified"},
    ]

    matched, unverified = score_advisories(alerts, neighborhood, first_breach,
                                         fully_sampled=True, walkable=walkable)
    assert matched["outcome"] == "matched"
    assert matched["lead_time_sec"] == 3
    assert matched["eta_error_sec"] == 2
    assert unverified["outcome"] == "insufficient_reference"
    assert unverified["eta_error_sec"] is None

    walkable[2, 10] = False
    _, false_alert = score_advisories(alerts, neighborhood, first_breach,
                                      fully_sampled=True, walkable=walkable)
    assert false_alert["outcome"] == "false_alert"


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

    one_sided, = score_gate_count_windows(
        tracked, venue, [window], 0.51, coverage_contains=lambda x, y: x >= 1
    )
    assert one_sided["status"] == "gate_outside_coverage" and one_sided["absolute_error_people"] is None
    two_sided, = score_gate_count_windows(
        tracked, venue, [window], 0.51, coverage_contains=lambda x, y: 0.5 <= x <= 1.5
    )
    assert two_sided["status"] == "scored" and two_sided["detected"] == 1
