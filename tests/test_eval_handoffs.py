import json
import sys

import pytest

from scripts import eval_handoffs


def _snapshot(time, people, *, reference):
    id_field = "person_id" if reference else "track_id"
    return {"timestamp_sec": time, "people": [
        {"camera_id": camera, "x": x, "y": 1.5, id_field: identity}
        for camera, x, identity in people
    ]}


def _save(path, frames, *, reference):
    path.write_text("\n".join(json.dumps(_snapshot(*frame, reference=reference)) for frame in frames),
                    encoding="utf-8")


def test_handoff_cli_scores_changes_misses_reuse_and_unpaired_frames(tmp_path, monkeypatch):
    reference = tmp_path / "reference.jsonl"
    predictions = tmp_path / "prediction.jsonl"
    report_path = tmp_path / "report.json"
    _save(reference, [
        (0, [("north", 0, "a"), ("north", 2, "b"), ("north", 4, "c"), ("north", 6, "d")]),
        (0.5, [("east", 0.5, "a"), ("east", 2.5, "b"), ("east", 4.5, "c")]),
        (1, [("south", 1, "a")]),
        (2, []),
        (5, [("east", 6.5, "d")]),
    ], reference=True)
    _save(predictions, [
        (0, [("north", 0.2, "v1"), ("north", 2.2, "v2"), ("north", 4.2, "v3"), ("north", 6.2, "v4"),
             ("south", 0, "wrong-camera")]),
        (0.5, [("east", 0.5, "v1"), ("east", 2.5, "v1"), ("east", 4.5, None)]),
        (2, [("south", 1.5, "unmatched")]),
        (5, [("east", 6.5, "v4")]),
        (6, [("east", 7, "unannotated")]),
    ], reference=False)
    monkeypatch.setattr(sys, "argv", [
        "eval_handoffs", "--reference", str(reference), "--predictions", str(predictions), "--out", str(report_path),
    ])
    eval_handoffs.main()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["frames"] == {"annotated": 5, "paired": 4, "missing_predictions": 1,
                                "predictions_without_annotations": 1}
    assert report["observations"] == {
        "reference_people": 9, "predicted_people_at_annotated_times": 10, "matched_people": 8,
        "missed_people": 1, "unmatched_predictions": 2, "matched_without_track_id": 1,
        "matched_track_ids": 4, "track_ids_matched_to_multiple_people": 1,
    }
    assert report["handoffs"] == {"reference_handoffs": 4, "retained_ids": 1, "identity_switches": 1,
                                  "missed_handoffs": 2, "retention_rate": 0.25, "skipped_long_gaps": 1}
    north_east = next(row for row in report["by_camera_direction"] if row["from_camera"] == "north")
    assert north_east == {"from_camera": "north", "to_camera": "east", "reference_handoffs": 3,
                          "retained_ids": 1, "identity_switches": 1, "missed_handoffs": 1,
                          "retention_rate": pytest.approx(1 / 3)}
    assert all(len(digest) == 64 for digest in report["inputs_sha256"].values())


def test_spatial_assignment_prioritizes_two_eligible_matches_over_greedy_nearest():
    point = eval_handoffs.TrackPoint
    truth = [point("north", 0, 0, 1), point("north", 0.5, 0, 2)]
    predictions = [point("north", 0.1, 0, "shared"), point("north", -0.45, 0, "exclusive"),
                   point("east", 0, 0, "other-view")]
    assert eval_handoffs.match_points(truth, predictions, 0.5) == {1: "exclusive", 2: "shared"}


def test_empty_annotations_and_absent_prediction_file_rows(tmp_path):
    reference = tmp_path / "reference.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    predictions.touch()
    reference.touch()
    with pytest.raises(ValueError, match="at least one annotated timestamp"):
        eval_handoffs.load_snapshots(reference, reference=True)
    _save(reference, [(1, [])], reference=True)
    actual = eval_handoffs.load_snapshots(reference, reference=True)
    found = eval_handoffs.load_snapshots(predictions, reference=False)
    report = eval_handoffs.evaluate_handoffs(actual, found, radius=0.5, max_gap=2)
    assert report["frames"]["missing_predictions"] == 1
    assert report["handoffs"]["retention_rate"] is None
    assert report["observations"]["missed_people"] == 0


@pytest.mark.parametrize(("frames", "error"), [
    ([(1, []), (1, [])], "strictly increasing"),
    ([(1, [("north", 0, 1), ("east", 0, 1)])], "once per timestamp"),
    ([(1, [("north", 0, None)])], "invalid person_id"),
    ([(1, [("north", float("nan"), 1)])], "finite number"),
    ([(1, [(" ", 0, 1)])], "nonempty camera_id"),
])
def test_invalid_reference_snapshots_are_rejected(tmp_path, frames, error):
    reference = tmp_path / "reference.jsonl"
    _save(reference, frames, reference=True)
    with pytest.raises(ValueError, match=error):
        eval_handoffs.load_snapshots(reference, reference=True)
