"""Score person detections or tracks against a fully annotated local sequence."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import lap
import numpy as np


@dataclass(frozen=True)
class PersonBox:
    identity: int
    box: tuple[float, float, float, float]


def load_boxes(path, frame_count, *, reference, detection_only):
    frames = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            try:
                if len(row) not in ((6, 9) if reference else (10,)):
                    raise ValueError("expected a person-only annotation or an exported MOT row")
                frame, identity = map(int, row[:2])
                x, y, width, height = map(float, row[2:6])
                if not 1 <= frame <= frame_count:
                    raise ValueError(f"frame must be in 1..{frame_count}")
                if not all(map(isfinite, (x, y, width, height, x + width, y + height, width * height))):
                    raise ValueError("box coordinates and size must be finite")
                if width <= 0 or height <= 0:
                    raise ValueError("box width and height must be positive")
                untracked = detection_only and not reference
                if (untracked and identity != -1) or (not untracked and identity <= 0):
                    raise ValueError("expected -1 for a raw detection or a positive track ID")
                if not untracked:
                    if (frame, identity) in seen:
                        raise ValueError("duplicate track ID in one frame")
                    seen.add((frame, identity))
                if reference and len(row) == 9 and (int(row[6]) != 1 or int(row[7]) != 1):
                    raise ValueError("reference may only contain marked pedestrians")
                if not reference and not 0 <= float(row[6]) <= 1:
                    raise ValueError("detection confidence must be in 0..1")
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            frames[frame].append(PersonBox(identity, (x, y, x + width, y + height)))
    return frames


def box_iou(reference, predictions):
    truth = np.asarray([person.box for person in reference], dtype=float).reshape(-1, 4)
    found = np.asarray([person.box for person in predictions], dtype=float).reshape(-1, 4)
    start = np.maximum(truth[:, None, :2], found[None, :, :2])
    end = np.minimum(truth[:, None, 2:], found[None, :, 2:])
    intersection = np.prod(np.maximum(end - start, 0), axis=2)
    truth_area = np.prod(truth[:, 2:] - truth[:, :2], axis=1)
    found_area = np.prod(found[:, 2:] - found[:, :2], axis=1)
    union = truth_area[:, None] + found_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def maximum_assignment_score(weights):
    if not weights.size:
        return 0
    objective, _, _ = lap.lapjv(-weights.astype(float), extend_cost=True)
    return round(-objective)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def clear_frame_matches(actual, found, overlaps, eligible, previous):
    """Prefer continuing eligible matches, then maximize total overlap."""
    scores = np.where(eligible, overlaps, 0.0)
    columns = {person.identity: col for col, person in enumerate(found)}
    continuity_weight = min(scores.shape) + 1
    for row, person in enumerate(actual):
        col = columns.get(previous.get(person.identity))
        if col is not None and eligible[row, col]:
            scores[row, col] += continuity_weight
    _, assigned_columns, _ = lap.lapjv(-scores, extend_cost=True)
    return {actual[row].identity: found[col].identity for row, col in enumerate(assigned_columns)
            if col >= 0 and eligible[row, col]}


def score_sequence(truth, predicted, frame_count, iou_threshold=0.5, *, detection_only=False):
    actual_boxes = sum(map(len, truth.values()))
    predicted_boxes = sum(map(len, predicted.values()))
    if detection_only:
        associations = None
    else:
        truth_ids = sorted({person.identity for rows in truth.values() for person in rows})
        found_ids = sorted({person.identity for rows in predicted.values() for person in rows})
        truth_index = {identity: idx for idx, identity in enumerate(truth_ids)}
        found_index = {identity: idx for idx, identity in enumerate(found_ids)}
        associations = np.zeros((len(truth_ids), len(found_ids)), dtype=np.int64)

    matched = 0
    clear_matched = identity_switches = 0
    previous_matches, last_matches = {}, {}
    for frame in sorted(truth.keys() & predicted.keys()):
        # Canonical ID order also makes equal-IoU cases independent of CSV row order.
        actual = sorted(truth[frame], key=lambda person: person.identity)
        found = sorted(predicted[frame], key=lambda person: person.identity)
        if not actual or not found:
            continue
        overlaps = box_iou(actual, found)
        eligible = overlaps >= iou_threshold
        matched += maximum_assignment_score(eligible)
        if associations is not None:
            for row, col in zip(*eligible.nonzero()):
                associations[truth_index[actual[row].identity], found_index[found[col].identity]] += 1
            previous_matches = clear_frame_matches(actual, found, overlaps, eligible, previous_matches)
            clear_matched += len(previous_matches)
            identity_switches += sum(identity in last_matches and last_matches[identity] != track
                                     for identity, track in previous_matches.items())
            last_matches.update(previous_matches)

    report = {
        "mode": "detection" if detection_only else "tracking",
        "frames": frame_count,
        "iou_threshold": iou_threshold,
        "reference_boxes": actual_boxes,
        "predicted_boxes": predicted_boxes,
        "true_positives": matched,
        "false_positives": predicted_boxes - matched,
        "false_negatives": actual_boxes - matched,
        "precision": ratio(matched, predicted_boxes),
        "recall": ratio(matched, actual_boxes),
    }
    if associations is not None:
        id_true_positives = maximum_assignment_score(associations)
        clear_false_positives = predicted_boxes - clear_matched
        clear_false_negatives = actual_boxes - clear_matched
        report.update(
            id_true_positives=id_true_positives,
            id_false_positives=predicted_boxes - id_true_positives,
            id_false_negatives=actual_boxes - id_true_positives,
            idf1=ratio(2 * id_true_positives, actual_boxes + predicted_boxes),
            clear_mot={
                "true_positives": clear_matched,
                "false_positives": clear_false_positives,
                "false_negatives": clear_false_negatives,
                "identity_switches": identity_switches,
                "mota": ratio(clear_matched - clear_false_positives - identity_switches, actual_boxes),
            },
        )
    return report


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True, help="total number of annotated frames")
    parser.add_argument("--iou", type=float, default=0.5, help="minimum intersection over union to match")
    parser.add_argument("--detection-only", action="store_true", help="score output from mot --detect-only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 1 or not 0 < args.iou <= 1:
        parser.error("--frames must be positive and --iou must be in (0, 1]")
    if len({path.resolve() for path in (args.reference, args.predictions, args.out)}) != 3:
        parser.error("reference, predictions and report must be separate files")

    temporary = None
    try:
        truth = load_boxes(args.reference, args.frames, reference=True, detection_only=args.detection_only)
        predicted = load_boxes(args.predictions, args.frames, reference=False, detection_only=args.detection_only)
        report = score_sequence(truth, predicted, args.frames, args.iou, detection_only=args.detection_only)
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
