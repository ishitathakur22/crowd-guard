"""Check an offline handoff report against agreed pilot targets."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_pilot_report import EXIT_CODES, check_value, decision_status, is_finite_number, read_json_file


MIN_SAMPLES = "min_reference_handoffs"
COUNTS = ("reference_handoffs", "retained_ids", "identity_switches", "missed_handoffs")
TARGET_METRICS = {
    MIN_SAMPLES: "reference_handoffs",
    "min_retention_rate": "retention_rate",
    "max_identity_switches": "identity_switches",
    "max_missed_handoffs": "missed_handoffs",
}
DIRECTION_FIELDS = ("from_camera", "to_camera")
EMPTY_SUMMARY = {**dict.fromkeys(COUNTS, 0), "retention_rate": None}


def direction(row):
    if not isinstance(row, dict):
        raise ValueError("each camera direction must be an object")
    start, end = (row.get(key) for key in DIRECTION_FIELDS)
    if any(not isinstance(camera, str) or not camera.strip() for camera in (start, end)) or start == end:
        raise ValueError("a camera direction needs distinct, nonempty from_camera and to_camera IDs")
    return start, end


def validate_criteria(criteria):
    if not isinstance(criteria, dict) or not criteria or criteria.keys() - TARGET_METRICS.keys():
        raise ValueError("each requested scope needs recognized handoff criteria")
    for key, value in criteria.items():
        if key == "min_retention_rate":
            valid = is_finite_number(value) and 0 <= value <= 1
        else:
            minimum = 1 if key == MIN_SAMPLES else 0
            valid = type(value) is int and value >= minimum
        if not valid:
            raise ValueError(f"invalid value for {key}")
    return {MIN_SAMPLES: 1, **criteria}


def validate_targets(targets):
    if not isinstance(targets, dict) or targets.keys() - {"overall", "by_camera_direction"}:
        raise ValueError("targets must contain overall, by_camera_direction, or both")
    overall = validate_criteria(targets["overall"]) if "overall" in targets else {}
    directions = targets.get("by_camera_direction", [])
    if not isinstance(directions, list):
        raise ValueError("by_camera_direction targets must be a list")
    by_direction = {}
    for row in directions:
        key = direction(row)
        if key in by_direction:
            raise ValueError(f"duplicate target direction {key!r}")
        by_direction[key] = validate_criteria({field: value for field, value in row.items()
                                              if field not in DIRECTION_FIELDS})
    if not overall and not by_direction:
        raise ValueError("choose at least one overall or directional handoff criterion")
    return overall, by_direction


def read_summary(row):
    if not isinstance(row, dict) or any(field not in row for field in (*COUNTS, "retention_rate")):
        raise ValueError("expected a handoff summary with outcome counts and retention_rate")
    counts = {field: row[field] for field in COUNTS}
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError("handoff counts must be nonnegative integers")
    total = counts["reference_handoffs"]
    if total != sum(counts[field] for field in COUNTS[1:]):
        raise ValueError("reference_handoffs must equal the sum of the outcome counts")
    rate = row["retention_rate"]
    if total == 0:
        if rate is not None:
            raise ValueError("retention_rate must be null when there are zero reference handoffs")
    elif not is_finite_number(rate) or rate != counts["retained_ids"] / total:
        raise ValueError("retention_rate must agree with the outcome counts")
    return {**counts, "retention_rate": rate}


def read_report(report):
    if not isinstance(report, dict) or type(report.get("format_version")) is not int or report["format_version"] != 1:
        raise ValueError("expected an eval_handoffs.py report with format_version 1")
    overall = read_summary(report.get("handoffs"))
    directions = report.get("by_camera_direction")
    if not isinstance(directions, list):
        raise ValueError("report by_camera_direction must be a list")
    by_direction = {}
    for row in directions:
        key = direction(row)
        if key in by_direction:
            raise ValueError(f"duplicate report direction {key!r}")
        by_direction[key] = read_summary(row)
    if any(sum(row[field] for row in by_direction.values()) != overall[field] for field in COUNTS):
        raise ValueError("overall handoff counts must agree with the directional totals")
    return overall, by_direction


def assess_scope(summary, targets):
    criteria = {}
    for key, target in targets.items():
        insufficient = key != MIN_SAMPLES and summary["reference_handoffs"] < targets[MIN_SAMPLES]
        criteria[key] = check_value(key, target, summary[TARGET_METRICS[key]], evidence=key == MIN_SAMPLES,
                                    unavailable="Too few reference handoffs" if insufficient else None)
    return {
        "status": decision_status(criteria.values()) if criteria else "not_requested",
        **summary,
        "criteria": criteria,
    }


def assess_handoff_report(report, targets):
    overall_targets, direction_targets = validate_targets(targets)
    overall, by_direction = read_report(report)
    overall_result = assess_scope(overall, overall_targets)
    direction_results = [
        {"from_camera": start, "to_camera": end,
         **assess_scope(by_direction.get((start, end), EMPTY_SUMMARY), criteria)}
        for (start, end), criteria in direction_targets.items()
    ]
    return {
        "format_version": 1,
        "status": decision_status([overall_result, *direction_results]),
        "overall": overall_result,
        "by_camera_direction": direction_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="JSON from eval_handoffs.py")
    parser.add_argument("--targets", type=Path, required=True, help="JSON with overall or directional handoff criteria")
    parser.add_argument("--out", type=Path, help="new decision report path, defaults to stdout")
    args = parser.parse_args()

    try:
        report, report_hash = read_json_file(args.report)
        targets, targets_hash = read_json_file(args.targets)
        decision = assess_handoff_report(report, targets)
        decision["inputs_sha256"] = {"report": report_hash, "targets": targets_hash}
        document = json.dumps(decision, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(document, end="")
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(document)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Handoff report check failed. {exc}\n")
    raise SystemExit(EXIT_CODES[decision["status"]])


if __name__ == "__main__":
    main()
