from hashlib import sha256
import json

import pytest

from backend.ingress import MeasuredGateArrivals
from backend.venue import VenueLayout
from scripts.eval_venue import score_gate_count_windows
from scripts.fit_gate_arrivals import fit_gate_arrivals, main


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def window(gate, start, end, count):
    return {"gate_id": gate, "start_sec": start, "end_sec": end, "count": count}


@pytest.fixture
def sources(tmp_path):
    venue = write(tmp_path / "venue.json", {
        "width": 8, "height": 5, "exits": [[6, 2]],
        "gates": [{"id": gate, "position": [x, 1], "line": [[x, 1], [x, 2]], "inward": [1, 0]}
                  for gate, x in (("west", 1), ("east", 7))],
    })
    training = write(tmp_path / "training.json", [
        window("west", 10, 20, 10), window("west", 0, 10, 20), window("west", 25, 30, 0),
    ])
    holdout = write(tmp_path / "holdout.json", [
        window("west", 5, 15, 16), window("west", 18, 28, 2), window("west", 25, 30, 0), window("east", 0, 10, 2),
    ])
    return venue, training, holdout


def test_profile_loads_in_runtime_and_scores_only_complete_holdout_windows(sources, tmp_path):
    venue, training, holdout = sources
    result = fit_gate_arrivals(venue, training, source="training-run", holdout_path=holdout)
    profile = MeasuredGateArrivals.load(write(tmp_path / "profile.json", result))
    assert profile.expected_by_gate(5, 10) == {"west": 15}
    assert result["inputs_sha256"]["holdout_gate_counts"] == sha256(holdout.read_bytes()).hexdigest()
    validation = result["holdout"]
    assert validation["status"] == "scored" and validation["scored_windows"] == 2
    assert validation["mean_absolute_error_people"] == 0.5
    assert validation["mean_signed_error_people"] == -0.5
    assert [(row["status"], row["expected_people"]) for row in validation["windows"]] == [
        ("scored", 15), ("uncovered_training_window", None), ("scored", 0), ("missing_training_gate", None),
    ]
    venue_rows = score_gate_count_windows({}, VenueLayout.load(venue), validation["windows"], 1, arrivals=profile)
    assert [row["profile_expected"] for row in venue_rows] == [15, None, 0, None]


def test_profile_declines_reused_training_and_overlapping_training_intervals(sources):
    venue, training, _ = sources
    with pytest.raises(ValueError, match="separate counted recording"):
        fit_gate_arrivals(venue, training, source="training-run", holdout_path=training)
    write(training, [window("west", 0, 10, 5), window("west", 8, 20, 5)])
    with pytest.raises(ValueError, match="nonoverlapping intervals"):
        fit_gate_arrivals(venue, training, source="training-run")
    write(training, [window("west", 0, 1e-320, 5)])
    with pytest.raises(ValueError, match="rate must be finite"):
        fit_gate_arrivals(venue, training, source="training-run")


def test_cli_writes_profile_before_holdout_is_available_and_preserves_existing_file(sources, tmp_path, monkeypatch):
    venue, training, _ = sources
    output = tmp_path / "profile.json"
    monkeypatch.setattr("sys.argv", ["fit_gate_arrivals.py", "--venue", str(venue), "--training", str(training),
                                     "--source", "training-run", "--out", str(output)])
    main()
    original = output.read_bytes()
    assert json.loads(original)["holdout"] == {"status": "not_scored"}
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert output.read_bytes() == original
