"""Index the local CrowdGuard pilot reports for review."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_pilot_retention import CATEGORIES as RETENTION_CATEGORIES, STATES as RETENTION_STATES, timestamp, utc_text


DECISION_STATUSES = {"pass": "passed", "fail": "failed", "insufficient_data": "insufficient_data"}
GATE_COVERAGE = {"single_camera_available", "requires_handoff", "uncovered", "unknown_gate"}
COVERAGE_COUNTS = ("walkable_cells", "covered_walkable_cells", "uncovered_walkable_cells", "overlap_walkable_cells")
WARNING_COUNTS = ("cuts_with_future_reference", "fully_sampled_cuts", "observed_breach_cells", "true_alert_cells",
                  "unverified_alert_cells")
STAFF_COUNTS = ("event_snapshots", "staff_samples", "paired_samples", "distinct_capture_timestamps")
ADVISORY_OUTCOMES = {"confirmed_onset", "verified_clear_in_window", "repeat_for_onset", "unverified"}
HANDOFF_COUNTS = ("reference_handoffs", "retained_ids", "identity_switches", "missed_handoffs")
OBSERVATION_STATES = {"fresh", "stale", "unavailable", "uncalibrated", "simulation"}
RELAY_COUNTS = ("previewed", "delivered", "retried", "dropped", "delivery_errors", "dashboard_errors")
RELAY_FLAGS = ("eligible_feed", "delivery_in_flight", "shutdown_incomplete")


def choice(row, field, allowed):
    value = row.get(field) if isinstance(row, dict) else None
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"Expected a recognized {field}")
    return value


def counts(row, fields, *, nullable=False):
    result = {}
    for field in fields:
        if not isinstance(row, dict) or field not in row:
            raise ValueError(f"Missing count {field}")
        value = row[field]
        if (nullable and value is None) or (type(value) is int and value >= 0):
            result[field] = value
        else:
            raise ValueError(f"Expected a nonnegative count for {field}")
    return result


def decision_status(report):
    return DECISION_STATUSES[choice(report, "status", DECISION_STATUSES)]


def summarize_rehearsal(report):
    source = choice(report, "source", {"synthetic"})
    status = choice(report, "status", {"passed"})
    checks = report.get("checks")
    if not isinstance(checks, list) or not checks or any(not isinstance(check, str) for check in checks):
        raise ValueError("Expected the synthetic rehearsal checks")
    return {"status": status, "source": source, "check_count": len(checks)}


def summarize_preflight(report):
    status = decision_status(report)
    coverage = counts(report.get("coverage"), COVERAGE_COUNTS)
    cameras, gates = report.get("cameras"), report.get("counting_gates")
    if not isinstance(cameras, list) or not isinstance(gates, list):
        raise ValueError("Expected camera and counting gate checks")
    return {
        "status": status,
        "coverage": coverage,
        "cameras_by_status": dict(Counter(decision_status(camera) for camera in cameras)),
        "counting_gates_by_coverage": dict(Counter(choice(gate, "coverage", GATE_COVERAGE) for gate in gates)),
    }


def summarize_acceptance(report):
    status = decision_status(report)
    spatial_status = choice(report, "spatial_forecast_status", {"scored", "not_scored", "no_paired_reference"})
    horizons = report.get("horizons_sec")
    if not isinstance(horizons, dict) or not horizons:
        raise ValueError("Expected replay acceptance results by horizon")
    results = {}
    for seconds, horizon in horizons.items():
        if not seconds.isascii() or not seconds.isdecimal() or seconds.startswith("0"):
            raise ValueError("Expected horizon keys in positive whole seconds")
        item = {"status": decision_status(horizon)}
        if "forecast" in horizon:
            forecast = horizon["forecast"]
            item["forecast"] = {"status": decision_status(forecast), **counts(forecast, ("paired_samples",), nullable=True)}
        if "warnings" in horizon:
            warnings = horizon["warnings"]
            item["warnings"] = {"status": decision_status(warnings), **counts(warnings, WARNING_COUNTS, nullable=True)}
        if len(item) == 1:
            raise ValueError("Expected forecast or warning results for each horizon")
        results[seconds] = item
    return {"status": status, "spatial_forecast_status": spatial_status, "horizons_sec": results}


def summarize_staff_review(report):
    status = choice(report, "status", {"compared", "insufficient_data"})
    sample_counts = counts(report, STAFF_COUNTS)
    unmatched = sample_counts["staff_samples"] - sample_counts["paired_samples"]
    if unmatched < 0:
        raise ValueError("Paired sample count exceeds the staff sample count")
    return {"status": status, **sample_counts, "unmatched_samples": unmatched}


def summarize_advisory_review(report):
    status = choice(report, "status", {"compared", "insufficient_data"})
    outcomes = report.get("outcomes")
    if not isinstance(outcomes, dict) or outcomes.keys() - ADVISORY_OUTCOMES:
        raise ValueError("Expected advisory outcome counts")
    return {
        "status": status,
        **counts(report, ("event_snapshots", "staff_windows")),
        "outcomes": counts(outcomes, outcomes.keys()),
    }


def summarize_coverage_review(report):
    status = choice(report, "status", {"summarized", "insufficient_data"})
    durations = {field: report.get(field) for field in ("span_sec", "attributed_sec", "unobserved_sec")}
    status_seconds = report.get("status_seconds")
    if not isinstance(status_seconds, dict) or status_seconds.keys() - OBSERVATION_STATES:
        raise ValueError("Expected coverage duration by observation status")
    if any(type(value) not in (int, float) or not 0 <= value < float("inf")
           for value in (*durations.values(), *status_seconds.values())):
        raise ValueError("Expected finite nonnegative coverage durations")
    return {"status": status, **counts(report, ("event_snapshots",)), **durations, "status_seconds": status_seconds}


def summarize_handoff_acceptance(report):
    status = decision_status(report)
    overall = counts(report.get("overall"), HANDOFF_COUNTS)
    directions = report.get("by_camera_direction")
    if not isinstance(directions, list):
        raise ValueError("Expected camera direction decisions")
    return {"status": status, "overall": overall,
            "directions_by_status": dict(Counter(decision_status(row) for row in directions))}


def summarize_metric_depth(report):
    status = choice(report, "status", {"compared", "insufficient_data"})
    sample_counts = counts(report, ("input_samples", "eligible_samples"))
    paired = report.get("paired")
    paired_count = counts(paired, ("samples",))["samples"]
    if (not paired_count <= sample_counts["eligible_samples"] <= sample_counts["input_samples"]
            or (status == "compared") != (paired_count > 0)):
        raise ValueError("Inconsistent metric-depth sample counts or status")
    comparison = {"paired_samples": paired_count}
    for key in ("homography", "metric_depth"):
        errors = paired.get(key)
        if counts(errors, ("scored_samples",))["scored_samples"] != paired_count:
            raise ValueError("Metric-depth comparison needs the same samples for both methods")
        rmse = errors.get("rmse_m")
        valid = (type(rmse) in (int, float) and 0 <= rmse < float("inf")) if paired_count else rmse is None
        if not valid:
            raise ValueError("Invalid paired metric-depth comparison RMSE")
        comparison[f"{key}_rmse_m"] = rmse
    return {"status": status, **sample_counts, **comparison}


def summarize_relay_health(report):
    mode = choice(report, "mode", {"preview", "send"})
    relay_status = choice(report, "relay_status", {"running", "stopped", "error", "interrupted"})
    dashboard_status = choice(report, "dashboard_status", {"connecting", "connected", "reconnecting", "disconnected"})
    updated_at = report.get("updated_at_unix_sec")
    if type(updated_at) not in (int, float) or not 0 <= updated_at < float("inf"):
        raise ValueError("Expected a finite nonnegative relay update timestamp")
    flags = {flag: report.get(flag) for flag in RELAY_FLAGS}
    if any(type(value) is not bool for value in flags.values()):
        raise ValueError("Expected boolean relay health flags")
    incomplete = flags["shutdown_incomplete"] or (flags["delivery_in_flight"] and relay_status != "running")
    return {
        "status": "incomplete" if incomplete else relay_status,
        "relay_status": relay_status,
        "mode": mode,
        "dashboard_status": dashboard_status,
        "updated_at_unix_sec": updated_at,
        **flags,
        **counts(report, RELAY_COUNTS),
    }


def summarize_retention(report):
    status = choice(report, "status", {"clear", "review_needed"})
    totals = counts(report.get("totals"), RETENTION_STATES)
    categories = report.get("categories")
    if not isinstance(categories, dict) or not categories or categories.keys() - RETENTION_CATEGORIES:
        raise ValueError("Expected recognized retention categories")
    categories = {name: counts(row, ("retention_days", *RETENTION_STATES)) for name, row in categories.items()}
    if any(sum(row[state] for row in categories.values()) != totals[state] for state in RETENTION_STATES):
        raise ValueError("Retention totals must match the category counts")

    unlisted = report.get("unlisted_categories")
    expected = {name for name, row in categories.items() if not any(row[state] for state in RETENTION_STATES)}
    if (not isinstance(unlisted, list) or any(not isinstance(name, str) for name in unlisted)
            or len(unlisted) != len(expected) or set(unlisted) != expected):
        raise ValueError("Unlisted retention categories must match the empty categories")
    review_needed = bool(unlisted) or any(totals[state] for state in ("due_soon", "expired", "missing"))
    if (status == "review_needed") != review_needed:
        raise ValueError("Retention status must match inventory review counts")
    return {
        "status": status,
        "as_of_utc": utc_text(timestamp(report.get("as_of_utc"), "Retention report time")),
        **counts(report, ("due_within_days",)),
        "totals": totals,
        "categories": categories,
        "unlisted_categories": unlisted,
    }


def summarize_file(path, summarize, version_field="format_version"):
    if path is None:
        return {"status": "missing"}
    payload = path.read_bytes()
    report = json.loads(payload.decode("utf-8-sig"))
    if not isinstance(report, dict) or type(report.get(version_field)) is not int or report[version_field] != 1:
        raise ValueError("Expected a version 1 pilot report")
    return {**summarize(report), "sha256": sha256(payload).hexdigest()}


def summarize_evidence(*, rehearsal=None, preflight=None, replay_acceptance=None, staff_review=None, advisory_review=None,
                       coverage_review=None, handoff_acceptance=None, metric_depth_review=None, relay_health=None,
                       retention_review=None):
    sources = {
        "synthetic_rehearsal": (rehearsal, summarize_rehearsal),
        "setup_preflight": (preflight, summarize_preflight),
        "replay_acceptance": (replay_acceptance, summarize_acceptance),
        "staff_headcounts": (staff_review, summarize_staff_review),
        "staff_advisories": (advisory_review, summarize_advisory_review),
    }
    if coverage_review is not None:
        sources["coverage_review"] = (coverage_review, summarize_coverage_review)
    if handoff_acceptance is not None:
        sources["handoff_acceptance"] = (handoff_acceptance, summarize_handoff_acceptance)
    if metric_depth_review is not None:
        sources["metric_depth_review"] = (metric_depth_review, summarize_metric_depth)
    if relay_health is not None:
        sources["relay_health"] = (relay_health, summarize_relay_health, "schema_version")
    if retention_review is not None:
        sources["retention_review"] = (retention_review, summarize_retention)
    evidence = {}
    for name, source in sources.items():
        try:
            evidence[name] = summarize_file(*source)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not index {name}. {exc}") from exc
    return {
        "format_version": 1,
        "evidence": evidence,
        "counts_by_status": dict(Counter(item["status"] for item in evidence.values())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rehearsal", type=Path, help="JSON from smoke_pilot.py")
    parser.add_argument("--preflight", type=Path, help="JSON from check_pilot_setup.py")
    parser.add_argument("--replay-acceptance", type=Path, help="JSON from check_pilot_report.py")
    parser.add_argument("--staff-review", type=Path, help="JSON from review_pilot_events.py")
    parser.add_argument("--advisory-review", type=Path, help="JSON from review_pilot_advisories.py")
    parser.add_argument("--coverage-review", type=Path, help="JSON from summarize_pilot_coverage.py")
    parser.add_argument("--handoff-acceptance", type=Path, help="JSON from check_handoff_report.py")
    parser.add_argument("--metric-depth-review", type=Path, help="paired floor position JSON from eval_metric_depth.py")
    parser.add_argument("--relay-health", type=Path, help="JSON health report from relay_live_advisories.py")
    parser.add_argument("--retention-review", type=Path, help="JSON report from check_pilot_retention.py")
    parser.add_argument("--out", type=Path, help="new JSON file (default: stdout)")
    args = parser.parse_args()
    try:
        summary = summarize_evidence(rehearsal=args.rehearsal, preflight=args.preflight,
                                     replay_acceptance=args.replay_acceptance, staff_review=args.staff_review,
                                     advisory_review=args.advisory_review, coverage_review=args.coverage_review,
                                     handoff_acceptance=args.handoff_acceptance, metric_depth_review=args.metric_depth_review,
                                     relay_health=args.relay_health, retention_review=args.retention_review)
        document = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(document, end="")
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(document)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Pilot evidence index failed. {exc}\n")


if __name__ == "__main__":
    main()
