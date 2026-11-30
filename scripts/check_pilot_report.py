"""Check a recorded CrowdGuard pilot report against explicit horizon targets."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


SKILL_METRICS = {
    "min_density_skill_vs_persistence": "density_mae_people_m2",
    "min_occupancy_skill_vs_persistence": "occupancy_error_people",
}
FORECAST_TARGETS = {"min_paired_samples", *SKILL_METRICS}
WARNING_COUNTS = {
    "min_future_reference_cuts": "cuts_with_future_reference",
    "min_fully_sampled_cuts": "fully_sampled_cuts",
    "min_observed_breach_cells": "observed_breach_cells",
    "min_matched_alert_cells": "true_alert_cells",
}
WARNING_LIMITS = {
    "max_missed_alert_cells": "missed_alert_cells",
    "max_false_alert_cells": "false_alert_cells",
}
WARNING_TARGETS = {*WARNING_COUNTS, *WARNING_LIMITS, "min_median_lead_time_sec"}
EXIT_CODES = {"pass": 0, "fail": 1, "insufficient_data": 3}


def is_finite_number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def read_json_file(path):
    content = path.read_bytes()
    data = json.loads(content.decode("utf-8-sig"), object_pairs_hook=unique_fields)
    return data, sha256(content).hexdigest()


def validate_targets(data):
    if not isinstance(data, dict) or set(data) != {"horizons_sec"}:
        raise ValueError("targets must contain an object named horizons_sec")
    horizons = data["horizons_sec"]
    if not isinstance(horizons, dict) or not horizons:
        raise ValueError("horizons_sec must select at least one horizon")
    for horizon, groups in horizons.items():
        if not (horizon.isascii() and horizon.isdecimal() and not horizon.startswith("0")):
            raise ValueError(f"invalid horizon {horizon!r}. Use positive whole seconds")
        if not isinstance(groups, dict) or not groups or groups.keys() - {"forecast", "warnings"}:
            raise ValueError(f"horizon {horizon} needs forecast or warnings targets")
        for group, targets in groups.items():
            allowed = FORECAST_TARGETS if group == "forecast" else WARNING_TARGETS
            if not isinstance(targets, dict) or not targets or targets.keys() - allowed:
                raise ValueError(f"horizon {horizon} has empty or unknown {group} targets")
            for key, value in targets.items():
                if key in SKILL_METRICS:
                    valid = is_finite_number(value) and value <= 1
                elif key == "min_median_lead_time_sec":
                    valid = is_finite_number(value) and value >= 0
                else:
                    valid = type(value) is int and value >= int(key.startswith("min_"))
                if not valid:
                    raise ValueError(f"horizon {horizon} has an invalid value for {key}")
    return horizons


def read_object(parent, key):
    value = parent.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"report field {key} must be an object")
    return value


def report_count(row, key):
    value = row.get(key)
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"report field {key} must be a nonnegative count or null")
    return value


def report_number(row, key):
    value = row.get(key)
    if value is not None and not is_finite_number(value):
        raise ValueError(f"report field {key} must be a finite number or null")
    return value


def evidence_floor(key, targets, evidence):
    if (evidence.get(key) or 0) < targets.get(key, 1):
        return f"Too few samples for {key}"
    return None


def decision_status(checks):
    statuses = {check["status"] for check in checks}
    if "fail" in statuses:
        return "fail"
    if "insufficient_data" in statuses:
        return "insufficient_data"
    return "pass"


def check_value(key, target, actual, *, evidence=False, unavailable=None):
    result = {"target": target, "actual": actual}
    if unavailable or actual is None:
        return {**result, "status": "insufficient_data", "reason": unavailable or "No scored value"}
    passed = actual >= target if key.startswith("min_") else actual <= target
    if evidence and not passed:
        return {**result, "status": "insufficient_data", "reason": "Too few samples"}
    return {**result, "status": "pass" if passed else "fail"}


def assess_forecast(row, targets):
    samples = report_count(row, "paired_samples")
    counts = {"min_paired_samples": samples}
    checks = {}
    for key, target in targets.items():
        if key == "min_paired_samples":
            checks[key] = check_value(key, target, samples, evidence=True)
            continue
        score = read_object(row, SKILL_METRICS[key])
        skill = report_number(score, "skill_vs_persistence")
        reason = evidence_floor("min_paired_samples", targets, counts)
        if reason is None and skill is None and score.get("persistence") == 0:
            reason = "Skill is undefined when persistence error is zero"
        checks[key] = check_value(key, target, skill, unavailable=reason)
    return {"status": decision_status(checks.values()), "paired_samples": samples, "criteria": checks}


def assess_warnings(row, targets):
    counts = {target: report_count(row, key) for target, key in WARNING_COUNTS.items()}
    future_reason = evidence_floor("min_future_reference_cuts", targets, counts)
    checks = {}
    for key, target in targets.items():
        if key in WARNING_COUNTS:
            checks[key] = check_value(key, target, counts[key], evidence=True)
        elif key == "max_false_alert_cells":
            reason = future_reason or evidence_floor("min_fully_sampled_cuts", targets, counts)
            checks[key] = check_value(key, target, report_count(row, WARNING_LIMITS[key]), unavailable=reason)
        elif key == "max_missed_alert_cells":
            reason = future_reason or evidence_floor("min_observed_breach_cells", targets, counts)
            checks[key] = check_value(key, target, report_count(row, WARNING_LIMITS[key]), unavailable=reason)
        else:
            reason = future_reason or evidence_floor("min_matched_alert_cells", targets, counts)
            lead_time = report_number(read_object(row, "lead_time_sec"), "median")
            checks[key] = check_value(key, target, lead_time, unavailable=reason)
    evidence = {key: counts[target] for target, key in WARNING_COUNTS.items()}
    evidence["unverified_alert_cells"] = report_count(row, "unverified_alert_cells")
    return {"status": decision_status(checks.values()), **evidence, "criteria": checks}


def assess_pilot_report(report, targets):
    """Assess selected horizons using the pilot report's paired summaries."""
    horizons = validate_targets(targets)
    if not isinstance(report, dict) or type(report.get("format_version")) is not int or report["format_version"] != 1:
        raise ValueError("expected a run_pilot.py report with format_version 1")
    spatial = read_object(report, "spatial_forecast")
    source_status = spatial.get("status")
    if source_status not in ("scored", "not_scored", "no_paired_reference"):
        raise ValueError("report needs a recognized spatial forecast status")
    forecasts = read_object(spatial, "summary_by_horizon_sec") if source_status == "scored" else {}
    warnings = read_object(spatial, "warning_summary_by_horizon_sec") if source_status == "scored" else {}
    decisions = {}
    for horizon, requested in sorted(horizons.items(), key=lambda item: (len(item[0]), item[0])):
        groups = {}
        if "forecast" in requested:
            groups["forecast"] = assess_forecast(read_object(forecasts, horizon), requested["forecast"])
        if "warnings" in requested:
            groups["warnings"] = assess_warnings(read_object(warnings, horizon), requested["warnings"])
        decisions[horizon] = {"status": decision_status(groups.values()), **groups}
    return {
        "format_version": 1,
        "status": decision_status(decisions.values()),
        "reference_label": report.get("reference_label"),
        "spatial_forecast_status": source_status,
        "horizons_sec": decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path, help="report.json from scripts/run_pilot.py")
    parser.add_argument("--targets", required=True, type=Path, help="JSON with explicit horizon targets")
    parser.add_argument("--out", type=Path, help="new file for the decision JSON (default: stdout)")
    args = parser.parse_args()
    try:
        report, report_hash = read_json_file(args.report)
        targets, targets_hash = read_json_file(args.targets)
        decision = assess_pilot_report(report, targets)
        decision["inputs_sha256"] = {"report": report_hash, "targets": targets_hash}
        output = json.dumps(decision, indent=2, allow_nan=False) + "\n"
        if args.out:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(output)
            print(f"{decision['status']} {args.out}")
        else:
            print(output, end="")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Pilot report check failed. {exc}\n")
    raise SystemExit(EXIT_CODES[decision["status"]])


if __name__ == "__main__":
    main()
