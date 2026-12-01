"""Summarize recorded shadow-pilot coverage and gaps in the evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_pilot_events import nonnegative_number, read_jsonl, valid_count, validate_event


OBSERVATION_FIELDS = ("status", "fallback_reason", "calibration_revision", "covered_cells", "coverage_sha256")
CAMERA_FIELDS = ("status", "fallback_reason", "calibration_revision", "owned_cells")


def valid_label(value):
    return isinstance(value, str) and bool(value.strip()) and "://" not in value


def validate_state(state, cells_field):
    if not isinstance(state, dict) or not valid_label(state.get("status")):
        raise ValueError("Expected a dashboard status label")
    for key in ("fallback_reason", "calibration_revision"):
        value = state.get(key)
        if value is not None and not valid_label(value):
            raise ValueError(f"Expected a dashboard label in {key}")
    cells = state.get(cells_field)
    if cells is not None and not valid_count(cells):
        raise ValueError(f"Expected a nonnegative integer in {cells_field}")


def validate_snapshot(row):
    validate_event(row)
    if not nonnegative_number(row.get("elapsed_sec")):
        raise ValueError("Expected elapsed_sec from the event recorder")
    observation = row["observation"]
    validate_state(observation, "covered_cells")
    cameras = observation.get("cameras", [])
    if not isinstance(cameras, list):
        raise ValueError("Expected a list of camera observations")
    camera_ids = set()
    for camera in cameras:
        validate_state(camera, "owned_cells")
        camera_id = camera.get("camera_id")
        if not valid_label(camera_id) or camera_id in camera_ids:
            raise ValueError("Expected distinct camera IDs in each snapshot")
        camera_ids.add(camera_id)


def summarize_series(timestamps, states, max_gap):
    status_seconds = Counter()
    unobserved_sec = 0.0
    gaps = []
    changes = []
    for start, end, before, after in zip(timestamps, timestamps[1:], states, states[1:]):
        duration = end - start
        reason = None
        if duration > max_gap:
            reason = "snapshot_gap"
        elif before is None or after is None:
            reason = "camera_missing"
        if reason is None:
            status_seconds[before["status"]] += duration
        else:
            unobserved_sec += duration
            gaps.append({"from_elapsed_sec": start, "to_elapsed_sec": end, "reason": reason})
        if before != after:
            changes.append({"elapsed_sec": end, "previous_elapsed_sec": start, "from": before, "to": after,
                            "interval_attributed": reason is None})
    return {
        "snapshots_by_status": dict(Counter(state["status"] for state in states if state is not None)),
        "status_seconds": dict(status_seconds),
        "attributed_sec": sum(status_seconds.values(), 0.0),
        "unobserved_sec": unobserved_sec,
        "unobserved_intervals": gaps,
        "changes": changes,
    }


def summarize_coverage(events, *, max_gap):
    if not nonnegative_number(max_gap) or max_gap == 0:
        raise ValueError("The maximum snapshot gap must be finite and positive")
    timestamps = [event["elapsed_sec"] for event in events]
    if any(earlier >= later for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("Elapsed timestamps must increase within one event recording")

    observations = []
    camera_snapshots = []
    camera_ids = set()
    for event in events:
        observation = event["observation"]
        observations.append({key: observation.get(key) for key in OBSERVATION_FIELDS})
        cameras = {
            camera["camera_id"]: {key: camera.get(key) for key in CAMERA_FIELDS}
            for camera in observation.get("cameras", [])
        }
        camera_ids.update(cameras)
        camera_snapshots.append(cameras)

    overall = summarize_series(timestamps, observations, max_gap)
    return {
        "format_version": 1,
        "status": "summarized" if overall["attributed_sec"] else "insufficient_data",
        "event_snapshots": len(events),
        "max_gap_sec": max_gap,
        "first_elapsed_sec": timestamps[0] if timestamps else None,
        "last_elapsed_sec": timestamps[-1] if timestamps else None,
        "span_sec": timestamps[-1] - timestamps[0] if timestamps else 0.0,
        **overall,
        "cameras": {
            camera_id: summarize_series(timestamps, [row.get(camera_id) for row in camera_snapshots], max_gap)
            for camera_id in sorted(camera_ids)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path, help="JSONL from record_pilot_events.py")
    parser.add_argument("--max-gap-sec", required=True, type=float, help="largest snapshot gap to attribute")
    parser.add_argument("--out", type=Path, help="new JSON report path, defaults to stdout")
    args = parser.parse_args()
    try:
        events, event_hash = read_jsonl(args.events, validate_snapshot)
        report = summarize_coverage(events, max_gap=args.max_gap_sec)
        report["inputs_sha256"] = {"events": event_hash}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(output, end="")
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Pilot coverage review failed. {exc}\n")


if __name__ == "__main__":
    main()
