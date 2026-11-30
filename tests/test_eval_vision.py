import json
import sys

import pytest

from scripts import eval_vision


def test_tracking_cli_distinguishes_box_recall_from_identity(tmp_path, monkeypatch):
    reference = tmp_path / "reference.txt"
    prediction = tmp_path / "tracks.txt"
    output = tmp_path / "scores.json"
    reference.write_text("1,1,1,1,10,10\n2,1,1,1,10,10\n3,1,1,1,10,10\n")
    prediction.write_text(
        "1,10,1,1,10,10,.9,-1,-1,-1\n"
        "2,11,1,1,10,10,.9,-1,-1,-1\n"
        "3,11,1,1,10,10,.9,-1,-1,-1\n"
        "4,12,1,1,10,10,.9,-1,-1,-1\n"
    )
    monkeypatch.setattr(sys, "argv", [
        "eval_vision", "--reference", str(reference), "--predictions", str(prediction),
        "--frames", "4", "--out", str(output),
    ])
    eval_vision.main()
    report = json.loads(output.read_text())
    assert report["true_positives"] == 3
    assert report["false_positives"] == 1
    assert report["false_negatives"] == 0
    assert report["precision"] == 0.75
    assert report["recall"] == 1.0
    assert report["idf1"] == pytest.approx(4 / 7)
    assert report["clear_mot"] == {
        "true_positives": 3, "false_positives": 1, "false_negatives": 0,
        "identity_switches": 1, "mota": pytest.approx(1 / 3),
    }
    assert len(report["inputs_sha256"]["reference"]) == 64


def test_detection_assignment_counts_duplicate_proposals_once(tmp_path):
    path = tmp_path / "detections.txt"
    path.write_text("1,-1,1,1,10,10,.9,-1,-1,-1\n1,-1,1,1,10,10,.8,-1,-1,-1\n")
    detected = eval_vision.load_boxes(path, 2, reference=False, detection_only=True)
    truth = {1: [eval_vision.PersonBox(1, (1, 1, 11, 11))],
             2: [eval_vision.PersonBox(1, (1, 1, 11, 11))]}
    result = eval_vision.score_sequence(truth, detected, 2, detection_only=True)
    assert result["true_positives"] == result["false_positives"] == result["false_negatives"] == 1
    assert "idf1" not in result
    assert "clear_mot" not in result


def test_clear_matching_preserves_eligible_tracks_in_ambiguous_frames():
    box = eval_vision.PersonBox
    left, right = (1, 1, 5, 5), (2, 1, 6, 5)
    truth = {1: [box(1, left), box(2, right)], 2: [box(2, right), box(1, left)]}
    predictions = {1: [box(10, left), box(20, right)], 2: [box(20, left), box(10, right)]}

    clear = eval_vision.score_sequence(truth, predictions, 2)["clear_mot"]
    assert clear["true_positives"] == 4
    assert clear["identity_switches"] == 0
    assert clear["mota"] == 1


def test_clear_counts_a_switch_after_a_missing_frame_and_handles_empty_truth():
    box = eval_vision.PersonBox
    bounds = (1, 1, 5, 5)
    truth = {frame: [box(1, bounds)] for frame in (1, 2, 3)}
    predictions = {1: [box(10, bounds)], 3: [box(20, bounds)]}

    clear = eval_vision.score_sequence(truth, predictions, 3)["clear_mot"]
    assert clear["false_negatives"] == clear["identity_switches"] == 1
    assert clear["mota"] == pytest.approx(1 / 3)
    empty = eval_vision.score_sequence({}, predictions, 3)["clear_mot"]
    assert empty["false_positives"] == 2 and empty["mota"] is None


@pytest.mark.parametrize(("contents", "error"), [
    ("3,1,1,1,10,10\n", "frame must be"),
    ("1,1,1,1,10,10\n1,1,2,2,10,10\n", "duplicate track ID"),
    ("1,1,1,1,10,10,0,1,1\n", "marked pedestrians"),
])
def test_invalid_reference_frames_are_rejected(tmp_path, contents, error):
    path = tmp_path / "reference.txt"
    path.write_text(contents)
    with pytest.raises(ValueError, match=error):
        eval_vision.load_boxes(path, 2, reference=True, detection_only=False)
