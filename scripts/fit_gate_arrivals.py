"""Build a measured gate-arrival profile and score independent held-out counts."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.ingress import MeasuredGateArrivals, parse_gate_count_windows
from backend.venue import VenueLayout


def score_holdout(profile, windows):
    rows, errors = [], []
    for row in windows:
        gate_id, start, end = (row[key] for key in ("gate_id", "start_sec", "end_sec"))
        expected = profile.expected_for_complete_window(gate_id, start, end)
        status = "uncovered_training_window" if gate_id in profile.gate_ids else "missing_training_gate"
        error = None
        if expected is not None:
            error = expected - row["count"]
            errors.append(error)
            status = "scored"
        rows.append({**row, "status": status, "expected_people": expected, "signed_error_people": error})

    return {
        "status": "scored" if errors else "insufficient_data",
        "scored_windows": len(errors),
        "mean_absolute_error_people": mean(map(abs, errors)) if errors else None,
        "mean_signed_error_people": mean(errors) if errors else None,
        "windows": rows,
    }


def fit_gate_arrivals(venue_path, training_path, *, source, holdout_path=None):
    if holdout_path is not None and training_path.samefile(holdout_path):
        raise ValueError("Use a separate counted recording for holdout validation")
    paths = {"venue": venue_path, "training_gate_counts": training_path, "holdout_gate_counts": holdout_path}
    inputs = {name: path.read_bytes() for name, path in paths.items() if path is not None}
    venue = VenueLayout.from_dict(json.loads(inputs["venue"]))
    gate_ids = tuple(gate.gate_id for gate in venue.gates)
    groups = defaultdict(list)
    for row in parse_gate_count_windows(json.loads(inputs["training_gate_counts"]), gate_ids):
        groups[row["gate_id"]].append({key: row[key] for key in ("start_sec", "end_sec", "count")})
    gates = {gate_id: sorted(groups[gate_id], key=lambda row: row["start_sec"])
             for gate_id in gate_ids if gate_id in groups}
    profile = MeasuredGateArrivals(source, gates)
    holdout = {"status": "not_scored"}
    if holdout_path is not None:
        holdout = score_holdout(profile, parse_gate_count_windows(json.loads(inputs["holdout_gate_counts"]), gate_ids))
    fingerprints = {name: sha256(contents).hexdigest() for name, contents in inputs.items()}
    return {"format_version": 1, "source": profile.source, "gates": gates,
            "holdout": holdout, "inputs_sha256": fingerprints}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venue", required=True, type=Path, help="measured venue layout JSON")
    parser.add_argument("--training", required=True, type=Path, help="training gate count windows JSON")
    parser.add_argument("--source", required=True, help="label for the training recording")
    parser.add_argument("--holdout", type=Path, help="independent gate count windows on the comparable time axis")
    parser.add_argument("--out", required=True, type=Path, help="new arrival profile JSON")
    args = parser.parse_args()
    try:
        profile = fit_gate_arrivals(args.venue, args.training, source=args.source, holdout_path=args.holdout)
        document = json.dumps(profile, indent=2, allow_nan=False) + "\n"
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(document)
    except (KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        parser.exit(2, f"Gate arrival profile failed. {exc}\n")
    print(f"Saved {len(profile['gates'])} measured gate profiles. Holdout {profile['holdout']['status']}.")


if __name__ == "__main__":
    main()
