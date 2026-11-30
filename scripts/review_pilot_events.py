"""Compare recorded shadow-pilot headcounts with independent staff counts."""

import argparse
from bisect import bisect_left
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean


COVERAGE_HASH = re.compile(r"[a-f0-9]{64}")


def nonnegative_number(value):
    try:
        return type(value) in (int, float) and isfinite(value) and value >= 0
    except OverflowError:
        return False


def valid_count(value):
    return type(value) is int and nonnegative_number(value)


def valid_coverage(value):
    return isinstance(value, str) and COVERAGE_HASH.fullmatch(value) is not None


def read_jsonl(path, validate):
    digest = sha256()
    rows = []
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, start=1):
            digest.update(raw)
            try:
                line = raw.decode("utf-8-sig" if number == 1 else "utf-8").strip()
                if line:
                    row = json.loads(line)
                    validate(row)
                    rows.append(row)
            except ValueError as exc:
                raise ValueError(f"{path} line {number}. {exc}") from exc
    return rows, digest.hexdigest()


def validate_staff(row):
    if (not isinstance(row, dict) or not nonnegative_number(row.get("observed_at_unix_sec"))
            or not valid_count(row.get("people")) or not valid_coverage(row.get("coverage_sha256"))):
        raise ValueError("Expected observed_at_unix_sec, a nonnegative integer people count, and coverage_sha256")


def validate_event(row):
    if not isinstance(row, dict) or not nonnegative_number(row.get("recorded_at_unix_sec")):
        raise ValueError("Expected recorded_at_unix_sec in the pilot event")
    observation = row.get("observation")
    if not isinstance(observation, dict) or not isinstance(observation.get("status"), str):
        raise ValueError("Expected observation status in the pilot event")
    for key, validate in (("captured_at", nonnegative_number), ("age_sec", nonnegative_number),
                          ("observed_count", valid_count), ("coverage_sha256", valid_coverage)):
        value = observation.get(key)
        if value is not None and not validate(value):
            raise ValueError(f"Invalid observation.{key} in the pilot event")


def unmatched_reason(observation, staff, tolerance, max_age):
    if observation["status"] != "fresh":
        return "snapshot_not_fresh"
    if observation.get("source") != "camera":
        return "not_live_camera"
    coverage = observation.get("coverage_sha256")
    if coverage is None:
        return "missing_coverage"
    if coverage != staff["coverage_sha256"]:
        return "coverage_mismatch"
    if any(observation.get(key) is None for key in ("age_sec", "captured_at", "observed_count")):
        return "missing_observation_metadata"
    if observation["age_sec"] > max_age:
        return "snapshot_too_old"
    if abs(observation["captured_at"] - staff["observed_at_unix_sec"]) > tolerance:
        return "capture_outside_tolerance"
    return None


def review_headcounts(events, staff_rows, *, tolerance, max_age):
    if not nonnegative_number(tolerance) or not nonnegative_number(max_age):
        raise ValueError("Time tolerance and maximum frame age must be finite and nonnegative")
    times = [event["recorded_at_unix_sec"] for event in events]
    if any(earlier >= later for earlier, later in zip(times, times[1:])):
        raise ValueError("Pilot event timestamps must increase within one recording")
    staff_times = [staff["observed_at_unix_sec"] for staff in staff_rows]
    if len(set(staff_times)) != len(staff_times):
        raise ValueError("Staff counts must have distinct timestamps")

    samples = []
    errors = []
    captures = set()
    unmatched = Counter()
    for staff in sorted(staff_rows, key=lambda row: row["observed_at_unix_sec"]):
        stamp = staff["observed_at_unix_sec"]
        row = {"observed_at_unix_sec": stamp, "staff_people": staff["people"],
               "staff_coverage_sha256": staff["coverage_sha256"]}
        index = bisect_left(times, stamp)
        nearby = events[max(0, index - 1):index + 1]
        closest = min(nearby, key=lambda event: abs(event["recorded_at_unix_sec"] - stamp), default=None)
        reason = "no_snapshot_within_tolerance"
        if closest is not None and abs(closest["recorded_at_unix_sec"] - stamp) <= tolerance:
            observation = closest["observation"]
            captured_at = observation.get("captured_at") if observation.get("source") == "camera" else None
            row.update(recorded_at_unix_sec=closest["recorded_at_unix_sec"], observation_status=observation["status"],
                       snapshot_coverage_sha256=observation.get("coverage_sha256"),
                       captured_at_unix_sec=captured_at,
                       frame_age_sec=observation.get("age_sec"))
            reason = unmatched_reason(observation, staff, tolerance, max_age)
            if reason is None:
                observed = observation["observed_count"]
                error = observed - staff["people"]
                row.update(status="matched", observed_people=observed, count_error_people=error)
                captures.add(observation["captured_at"])
                errors.append(error)
        if reason is not None:
            row.update(status="unmatched", reason=reason)
            unmatched[reason] += 1
        samples.append(row)
    return {
        "format_version": 1,
        "status": "compared" if errors else "insufficient_data",
        "tolerance_sec": tolerance,
        "max_frame_age_sec": max_age,
        "event_snapshots": len(events),
        "staff_samples": len(staff_rows),
        "paired_samples": len(errors),
        "distinct_capture_timestamps": len(captures),
        "mean_absolute_error_people": mean(map(abs, errors)) if errors else None,
        "mean_signed_error_people": mean(errors) if errors else None,
        "unmatched_by_reason": dict(unmatched),
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path, help="JSONL from record_pilot_events.py")
    parser.add_argument("--staff", required=True, type=Path, help="independent staff headcount JSONL")
    parser.add_argument("--tolerance-sec", required=True, type=float, help="maximum difference from a staff count")
    parser.add_argument("--max-frame-age-sec", required=True, type=float, help="maximum frame age in a snapshot")
    parser.add_argument("--out", type=Path, help="new JSON report path (default: stdout)")
    args = parser.parse_args()
    try:
        events, event_hash = read_jsonl(args.events, validate_event)
        staff, staff_hash = read_jsonl(args.staff, validate_staff)
        report = review_headcounts(events, staff, tolerance=args.tolerance_sec, max_age=args.max_frame_age_sec)
        report["inputs_sha256"] = {"events": event_hash, "staff": staff_hash}
        document = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(document, end="")
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(document)
            print(f"{report['status']} at {report['paired_samples']} paired counts. Saved {args.out}")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Pilot headcount review failed. {exc}\n")


if __name__ == "__main__":
    main()
