from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.summarize_pilot_evidence import summarize_evidence


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_pilot_evidence.py"


def write_report(path, report):
    path.write_text(json.dumps({"format_version": 1, **report}), encoding="utf-8-sig")
    return path


def test_summary_projects_only_status_coverage_counts_and_input_hashes(tmp_path):
    rehearsal = write_report(tmp_path / "rehearsal.json", {
        "source": "synthetic", "status": "passed",
        "checks": ["shadow_actuation_blocked", "fresh_coverage_restored"],
    })
    preflight = write_report(tmp_path / "preflight.json", {
        "status": "fail",
        "coverage": {"walkable_cells": 10, "covered_walkable_cells": 8, "uncovered_walkable_cells": 2,
                     "overlap_walkable_cells": 1},
        "cameras": [{"camera_id": "private camera name", "status": "pass"},
                    {"camera_id": "second camera", "status": "insufficient_data"}],
        "counting_gates": [{"gate_id": "private gate name", "coverage": "uncovered"}],
    })
    acceptance = write_report(tmp_path / "acceptance.json", {
        "status": "insufficient_data", "spatial_forecast_status": "scored", "reference_label": "private clip name",
        "horizons_sec": {
            "60": {"status": "pass", "forecast": {"status": "pass", "paired_samples": 3, "criteria": {}}},
            "120": {"status": "insufficient_data", "warnings": {
                "status": "insufficient_data", "cuts_with_future_reference": 2, "fully_sampled_cuts": 0,
                "observed_breach_cells": None, "true_alert_cells": None, "unverified_alert_cells": 2,
            }},
        },
    })
    staff = write_report(tmp_path / "staff.json", {
        "status": "compared", "event_snapshots": 12, "staff_samples": 4, "paired_samples": 3,
        "distinct_capture_timestamps": 2, "samples": [{"notes": "private staff observation"}],
    })
    advisory = write_report(tmp_path / "advisory.json", {
        "status": "compared", "event_snapshots": 10, "staff_windows": 2,
        "outcomes": {"confirmed_onset": 2, "unverified": 1},
        "episodes": [{"warning_id": "private warning"}],
    })

    summary = summarize_evidence(rehearsal=rehearsal, preflight=preflight,
                                 replay_acceptance=acceptance, staff_review=staff, advisory_review=advisory)
    assert summary["counts_by_status"] == {"passed": 1, "failed": 1, "insufficient_data": 1, "compared": 2}
    evidence = summary["evidence"]
    for item, path in zip(evidence.values(), (rehearsal, preflight, acceptance, staff, advisory), strict=True):
        assert item["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert evidence["synthetic_rehearsal"]["source"] == "synthetic"
    assert evidence["synthetic_rehearsal"]["check_count"] == 2
    assert evidence["setup_preflight"]["coverage"]["uncovered_walkable_cells"] == 2
    assert evidence["setup_preflight"]["cameras_by_status"] == {"passed": 1, "insufficient_data": 1}
    assert evidence["setup_preflight"]["counting_gates_by_coverage"] == {"uncovered": 1}
    assert evidence["replay_acceptance"]["horizons_sec"]["60"]["forecast"] == {"status": "passed", "paired_samples": 3}
    assert evidence["replay_acceptance"]["horizons_sec"]["120"]["warnings"]["observed_breach_cells"] is None
    assert evidence["staff_headcounts"]["unmatched_samples"] == 1
    assert evidence["staff_headcounts"]["distinct_capture_timestamps"] == 2
    assert evidence["staff_advisories"]["outcomes"] == {"confirmed_onset": 2, "unverified": 1}
    assert "private" not in json.dumps(summary)
    assert "criteria" not in json.dumps(summary)


def test_omitted_inputs_are_missing_and_insufficient_staff_data_stays_distinct(tmp_path):
    staff = write_report(tmp_path / "staff.json", {
        "status": "insufficient_data", "event_snapshots": 1, "staff_samples": 2, "paired_samples": 0,
        "distinct_capture_timestamps": 0,
    })

    summary = summarize_evidence(staff_review=staff)
    assert summary["counts_by_status"] == {"missing": 4, "insufficient_data": 1}
    assert summary["evidence"]["synthetic_rehearsal"] == {"status": "missing"}
    assert summary["evidence"]["staff_headcounts"]["unmatched_samples"] == 2


def test_extensions_index_coverage_and_handoff_decisions_without_camera_details(tmp_path):
    coverage = write_report(tmp_path / "coverage.json", {
        "status": "summarized", "event_snapshots": 6, "span_sec": 10.0, "attributed_sec": 6.0,
        "unobserved_sec": 4.0, "status_seconds": {"fresh": 2.5, "stale": 3.5},
        "cameras": {"private camera": {"fresh_sec": 2.5}},
    })
    handoffs = write_report(tmp_path / "handoff.json", {
        "status": "insufficient_data", "overall": {
            "reference_handoffs": 5, "retained_ids": 4, "identity_switches": 1, "missed_handoffs": 0,
        },
        "by_camera_direction": [
            {"from_camera": "private camera", "to_camera": "private destination", "status": "pass"},
            {"from_camera": "private destination", "to_camera": "private camera", "status": "insufficient_data"},
        ],
    })
    summary = summarize_evidence(coverage_review=coverage, handoff_acceptance=handoffs)

    assert summary["counts_by_status"] == {"missing": 5, "summarized": 1, "insufficient_data": 1}
    assert summary["evidence"]["coverage_review"]["unobserved_sec"] == 4.0
    assert summary["evidence"]["coverage_review"]["status_seconds"] == {"fresh": 2.5, "stale": 3.5}
    assert summary["evidence"]["handoff_acceptance"]["overall"]["retained_ids"] == 4
    assert summary["evidence"]["handoff_acceptance"]["directions_by_status"] == {"passed": 1, "insufficient_data": 1}
    assert "private" not in json.dumps(summary)


def metric_depth_report(paired, status="compared"):
    return {
        "status": status, "camera_id": "private camera", "input_samples": 5, "eligible_samples": 4,
        "paired": {"samples": paired, "homography": {"scored_samples": paired, "rmse_m": 0.22 if paired else None},
                   "metric_depth": {"scored_samples": paired, "rmse_m": 0.13 if paired else None}},
        "samples": [{"reference_grid": [2, 3]}],
    }


def test_index_includes_metric_depth_paired_errors_and_input_hash(tmp_path):
    path = write_report(tmp_path / "depth.json", metric_depth_report(3))
    summary = summarize_evidence(metric_depth_review=path)
    assert summary["evidence"]["metric_depth_review"] == {
        "status": "compared", "input_samples": 5, "eligible_samples": 4, "paired_samples": 3,
        "homography_rmse_m": 0.22, "metric_depth_rmse_m": 0.13, "sha256": sha256(path.read_bytes()).hexdigest(),
    }
    assert "private" not in json.dumps(summary)

    path = write_report(path, metric_depth_report(0, "insufficient_data"))
    result = summarize_evidence(metric_depth_review=path)["evidence"]["metric_depth_review"]
    assert result["status"] == "insufficient_data"
    assert result["paired_samples"] == 0 and result["metric_depth_rmse_m"] is None


@pytest.mark.parametrize("paired", [0, 5])
def test_index_rejects_inconsistent_metric_depth_sample_counts(tmp_path, paired):
    path = write_report(tmp_path / "depth.json", metric_depth_report(paired))
    with pytest.raises(ValueError, match="Inconsistent metric-depth sample counts"):
        summarize_evidence(metric_depth_review=path)


@pytest.mark.parametrize(("changes", "message"), [
    ({"format_version": True}, "version 1"),
    ({"staff_samples": True}, "nonnegative count"),
    ({"paired_samples": 3}, "exceeds the staff sample count"),
])
def test_invalid_report_values_are_rejected(tmp_path, changes, message):
    staff = write_report(tmp_path / "staff.json", {
        "status": "compared", "event_snapshots": 2, "staff_samples": 2, "paired_samples": 2,
        "distinct_capture_timestamps": 2, **changes,
    })
    with pytest.raises(ValueError, match=message):
        summarize_evidence(staff_review=staff)


def test_cli_outputs_partial_summary_and_preserves_existing_report(tmp_path):
    preflight = write_report(tmp_path / "preflight.json", {
        "status": "fail",
        "coverage": {"walkable_cells": 10, "covered_walkable_cells": 8, "uncovered_walkable_cells": 2,
                     "overlap_walkable_cells": 1},
        "cameras": [{"status": "pass"}], "counting_gates": [{"coverage": "uncovered"}],
    })
    output = tmp_path / "evidence.json"
    command = [sys.executable, str(SCRIPT), "--preflight", str(preflight)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["counts_by_status"] == {"failed": 1, "missing": 4}

    command += ["--out", str(output)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stderr
    original = output.read_bytes()
    repeat = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
    assert repeat.returncode == 2
    assert output.read_bytes() == original


def test_cli_reports_a_provided_missing_path_as_input_error(tmp_path):
    output = tmp_path / "evidence.json"
    result = subprocess.run([sys.executable, str(SCRIPT), "--preflight", str(tmp_path / "missing.json"),
                             "--out", str(output)], capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 2
    assert "Could not index setup_preflight" in result.stderr
    assert not output.exists()
