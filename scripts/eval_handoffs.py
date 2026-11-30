"""Score venue-level tracking across camera changes on annotated snapshots."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import lap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.eval_vision import fingerprint, ratio


@dataclass(frozen=True)
class TrackPoint:
    camera_id: str
    x: float
    y: float
    identity: int | str | None


def finite_number(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def load_snapshots(path, *, reference):
    snapshots = {}
    previous = None
    id_field = "person_id" if reference else "track_id"
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                snapshot = json.loads(line)
                if not isinstance(snapshot, dict) or not isinstance(snapshot.get("people"), list):
                    raise ValueError("expected an object with timestamp_sec and a people list")
                timestamp = finite_number(snapshot.get("timestamp_sec"), "timestamp_sec")
                if timestamp < 0 or (previous is not None and timestamp <= previous):
                    raise ValueError("timestamps must be nonnegative and strictly increasing")
                points = []
                seen_reference_ids = set()
                for person in snapshot["people"]:
                    if not isinstance(person, dict) or id_field not in person:
                        raise ValueError(f"each person must have {id_field}")
                    identity = person[id_field]
                    if not (type(identity) is int or (isinstance(identity, str) and identity.strip())
                            or (identity is None and not reference)):
                        raise ValueError(f"invalid {id_field}")
                    camera = person.get("camera_id")
                    if not isinstance(camera, str) or not camera.strip():
                        raise ValueError("each person must have a nonempty camera_id")
                    if reference:
                        if identity in seen_reference_ids:
                            raise ValueError("a reference person must appear once per timestamp")
                        seen_reference_ids.add(identity)
                    points.append(TrackPoint(camera, finite_number(person.get("x"), "x"),
                                             finite_number(person.get("y"), "y"), identity))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            snapshots[timestamp] = points
            previous = timestamp
    if reference and not snapshots:
        raise ValueError("the reference needs at least one annotated timestamp")
    return snapshots


def match_points(reference, predicted, radius):
    """Maximize the number of same-camera matches, then minimize floor distance."""
    truth_by_camera, found_by_camera = defaultdict(list), defaultdict(list)
    for point in reference:
        truth_by_camera[point.camera_id].append(point)
    for point in predicted:
        found_by_camera[point.camera_id].append(point)

    matches = {}
    for camera in truth_by_camera.keys() & found_by_camera.keys():
        actual = sorted(truth_by_camera[camera], key=lambda point: repr(point.identity))
        found = sorted(found_by_camera[camera], key=lambda point: (point.x, point.y, repr(point.identity)))
        actual_xy = np.array([(point.x, point.y) for point in actual])
        found_xy = np.array([(point.x, point.y) for point in found])
        with np.errstate(over="ignore"):
            dx, dy = (actual_xy[:, None, :] - found_xy[None, :, :]).transpose(2, 0, 1)
            distances = np.hypot(dx, dy)
        eligible = distances <= radius
        scores = np.zeros_like(distances)
        scores[eligible] = min(scores.shape) + 1 - distances[eligible] / radius
        _, assigned, _ = lap.lapjv(-scores, extend_cost=True)
        for row, column in enumerate(assigned):
            if column >= 0 and eligible[row, column]:
                matches[actual[row].identity] = found[column].identity
    return matches


def summarize_handoffs(counts):
    total = sum(counts.values())
    return {
        "reference_handoffs": total,
        "retained_ids": counts["retained"],
        "identity_switches": counts["switched"],
        "missed_handoffs": counts["missed"],
        "retention_rate": ratio(counts["retained"], total),
    }


def evaluate_handoffs(truth, predicted, *, radius, max_gap):
    last_observation = {}
    handoffs = Counter()
    by_direction = defaultdict(Counter)
    identities = defaultdict(set)
    truth_count = prediction_count = matched = matched_with_id = long_gaps = 0
    for timestamp, actual in sorted(truth.items()):
        found = predicted.get(timestamp, ())
        matches = match_points(actual, found, radius)
        truth_count += len(actual)
        prediction_count += len(found)
        matched += len(matches)
        for person in actual:
            reference_id = person.identity
            track_id = matches.get(reference_id)
            if track_id is not None:
                matched_with_id += 1
                identities[track_id].add(reference_id)

            previous = last_observation.get(reference_id)
            last_observation[reference_id] = (timestamp, person.camera_id, track_id)
            if previous is None or previous[1] == person.camera_id:
                continue
            when, previous_camera, previous_id = previous
            if timestamp - when > max_gap:
                long_gaps += 1
                continue
            if previous_id is None or track_id is None:
                outcome = "missed"
            elif previous_id == track_id:
                outcome = "retained"
            else:
                outcome = "switched"
            handoffs[outcome] += 1
            by_direction[(previous_camera, person.camera_id)][outcome] += 1

    return {
        "format_version": 1,
        "distance_threshold_m": radius,
        "max_transition_gap_sec": max_gap,
        "frames": {
            "annotated": len(truth),
            "paired": len(truth.keys() & predicted.keys()),
            "missing_predictions": len(truth.keys() - predicted.keys()),
            "predictions_without_annotations": len(predicted.keys() - truth.keys()),
        },
        "observations": {
            "reference_people": truth_count,
            "predicted_people_at_annotated_times": prediction_count,
            "matched_people": matched,
            "missed_people": truth_count - matched,
            "unmatched_predictions": prediction_count - matched,
            "matched_without_track_id": matched - matched_with_id,
            "matched_track_ids": len(identities),
            "track_ids_matched_to_multiple_people": sum(len(ids) > 1 for ids in identities.values()),
        },
        "handoffs": {**summarize_handoffs(handoffs), "skipped_long_gaps": long_gaps},
        "by_camera_direction": [
            {"from_camera": before, "to_camera": after, **summarize_handoffs(counts)}
            for (before, after), counts in sorted(by_direction.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--distance-m", type=float, default=0.5, help="maximum floor distance for a match")
    parser.add_argument("--max-transition-gap-sec", type=float, default=2.0,
                        help="largest gap between annotated endpoints counted as a handoff")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not all(isfinite(value) and value > 0 for value in (args.distance_m, args.max_transition_gap_sec)):
        parser.error("distance and transition gap must be positive and finite")
    if len({path.resolve() for path in (args.reference, args.predictions, args.out)}) != 3:
        parser.error("reference, predictions and report must be separate files")

    temporary = None
    try:
        truth = load_snapshots(args.reference, reference=True)
        predicted = load_snapshots(args.predictions, reference=False)
        report = evaluate_handoffs(truth, predicted, radius=args.distance_m, max_gap=args.max_transition_gap_sec)
        report["inputs_sha256"] = {
            "reference": fingerprint(args.reference), "predictions": fingerprint(args.predictions),
        }
        with NamedTemporaryFile(dir=args.out.parent, mode="w", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
