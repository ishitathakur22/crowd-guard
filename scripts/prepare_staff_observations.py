"""Convert independently collected staff observations from CSV to review JSONL."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.observations import summarize_coverage_mask
from scripts.review_pilot_advisories import staff_windows, validate_staff_window
from scripts.review_pilot_events import validate_staff


HEADCOUNT_COLUMNS = ("observed_at", "people")
ADVISORY_COLUMNS = ("warning_id", "start", "end", "outcome", "congestion_at")


def read_coverage_hash(path):
    footprint = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(footprint, dict) or type(footprint.get("format_version")) is not int
            or footprint["format_version"] != 1):
        raise ValueError("Expected a version 1 footprint from prepare_staff_coverage.py")
    covered_cells, fingerprint = summarize_coverage_mask(footprint.get("coverage"))
    if not covered_cells or fingerprint != footprint.get("coverage_sha256"):
        raise ValueError("The footprint coverage must be nonempty and match its coverage_sha256")
    return fingerprint


def unix_seconds(value, field):
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO date and time with a UTC offset") from exc
    if parsed.utcoffset() is None:
        raise ValueError(f"{field} must be an ISO date and time with a UTC offset")
    return parsed.timestamp()


def convert_headcount(values, fingerprint):
    people = values["people"]
    if re.fullmatch(r"[0-9]+", people) is None:
        raise ValueError("people must be a nonnegative whole number")
    row = {
        "observed_at_unix_sec": unix_seconds(values["observed_at"], "observed_at"),
        "people": int(people),
        "coverage_sha256": fingerprint,
    }
    validate_staff(row)
    return row


def convert_advisory(values, fingerprint):
    outcome = values["outcome"]
    onset = values["congestion_at"]
    if outcome == "clear" and not onset:
        congestion_at = None
    elif outcome == "congestion" and onset:
        congestion_at = unix_seconds(onset, "congestion_at")
    else:
        raise ValueError("Use clear with an empty congestion_at, or congestion with an explicit congestion_at")

    row = {
        "warning_id": values["warning_id"],
        "coverage_sha256": fingerprint,
        "start_unix_sec": unix_seconds(values["start"], "start"),
        "end_unix_sec": unix_seconds(values["end"], "end"),
        "congestion_at_unix_sec": congestion_at,
    }
    validate_staff_window(row)
    return row


def convert_observations(path, fingerprint, mode):
    columns = HEADCOUNT_COLUMNS if mode == "headcounts" else ADVISORY_COLUMNS
    convert = convert_headcount if mode == "headcounts" else convert_advisory
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames
        if fields is None or len(fields) != len(columns) or set(fields) != set(columns):
            raise ValueError(f"Expected CSV columns {','.join(columns)}")
        rows = []
        for values in reader:
            try:
                if None in values or any(value is None for value in values.values()):
                    raise ValueError("Expected one value per column")
                rows.append(convert({key: value.strip() for key, value in values.items()}, fingerprint))
            except ValueError as exc:
                raise ValueError(f"CSV line {reader.line_num}. {exc}") from exc

    if mode == "headcounts":
        if len({row["observed_at_unix_sec"] for row in rows}) != len(rows):
            raise ValueError("Staff counts must have distinct timestamps")
    else:
        staff_windows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("headcounts", "advisories"))
    parser.add_argument("--csv", required=True, type=Path, help="independent staff observations in CSV")
    parser.add_argument("--footprint", required=True, type=Path, help="JSON from prepare_staff_coverage.py")
    parser.add_argument("--out", required=True, type=Path, help="new staff observation JSONL file")
    args = parser.parse_args()
    try:
        fingerprint = read_coverage_hash(args.footprint)
        rows = convert_observations(args.csv, fingerprint, args.mode)
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        parser.exit(2, f"Staff observation intake failed. {exc}\n")
    print(f"Saved {len(rows)} {args.mode} rows to {args.out}")


if __name__ == "__main__":
    main()
