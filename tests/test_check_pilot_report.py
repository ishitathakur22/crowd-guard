import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.check_pilot_report import assess_pilot_report
from scripts.eval_venue import summarize_horizon, summarize_warnings


@pytest.fixture
def report():
    forecast_sample = {
        "model": {"density_mae_people_m2": 0.5, "occupancy_error_people": 2},
        "persistence": {"density_mae_people_m2": 1, "occupancy_error_people": 4},
    }
    warning_window = {
        "native_future_samples": 2, "observed_breach_cells": 5,
        "missed_cells": 2, "false_alert_cells": 1, "unverified_alert_cells": 0,
        "lead_times_sec": [12, 16, 20], "operator_advisories": [],
    }
    return {
        "format_version": 1,
        "reference_label": "synthetic pilot fixture",
        "spatial_forecast": {
            "status": "scored",
            "summary_by_horizon_sec": {"60": summarize_horizon([forecast_sample] * 2)},
            "warning_summary_by_horizon_sec": {"60": summarize_warnings([warning_window], 1)},
        },
    }


def assess(report, **groups):
    return assess_pilot_report(report, {"horizons_sec": {"60": groups}})


def test_paired_skill_and_warning_counts_compare_inclusively(report):
    result = assess(report,
                    forecast={"min_paired_samples": 2, "min_density_skill_vs_persistence": 0.5,
                              "min_occupancy_skill_vs_persistence": 0.25},
                    warnings={"min_fully_sampled_cuts": 1, "min_observed_breach_cells": 5,
                              "min_matched_alert_cells": 3, "max_missed_alert_cells": 2,
                              "max_false_alert_cells": 1, "min_median_lead_time_sec": 16})
    assert result["status"] == "pass"
    horizon = result["horizons_sec"]["60"]
    assert horizon["forecast"]["paired_samples"] == 2
    assert horizon["warnings"]["true_alert_cells"] == 3
    assert horizon["warnings"]["criteria"]["min_median_lead_time_sec"]["actual"] == 16


def test_failure_remains_visible_when_a_different_horizon_has_no_evidence(report):
    result = assess_pilot_report(report, {"horizons_sec": {
        "60": {"forecast": {"min_density_skill_vs_persistence": 0.75}},
        "120": {"warnings": {"max_false_alert_cells": 0}},
    }})
    assert result["status"] == "fail"
    assert [row["status"] for row in result["horizons_sec"].values()] == ["fail", "insufficient_data"]


def test_sample_floor_and_zero_persistence_prevent_skill_decisions(report):
    horizon = report["spatial_forecast"]["summary_by_horizon_sec"]["60"]
    horizon["occupancy_error_people"] = {"model": 0, "persistence": 0, "skill_vs_persistence": None}
    floor = assess(report, forecast={"min_paired_samples": 3, "min_density_skill_vs_persistence": 1})
    assert floor["status"] == "insufficient_data"
    criteria = floor["horizons_sec"]["60"]["forecast"]["criteria"]
    assert criteria["min_density_skill_vs_persistence"]["actual"] == 0.5
    assert criteria["min_density_skill_vs_persistence"]["status"] == "insufficient_data"

    zero = assess(report, forecast={"min_occupancy_skill_vs_persistence": 0})
    skill = zero["horizons_sec"]["60"]["forecast"]["criteria"]["min_occupancy_skill_vs_persistence"]
    assert skill["actual"] is None and "persistence error is zero" in skill["reason"]


def test_false_alert_requires_complete_window_and_zero_breaches_cannot_verify_misses(report):
    report["spatial_forecast"]["warning_summary_by_horizon_sec"]["60"] = summarize_warnings([{
        "native_future_samples": 1, "observed_breach_cells": 0, "missed_cells": 0,
        "false_alert_cells": None, "unverified_alert_cells": 2,
        "lead_times_sec": [], "operator_advisories": [],
    }], 1)
    result = assess(report, warnings={"max_false_alert_cells": 0, "max_missed_alert_cells": 0,
                                     "min_median_lead_time_sec": 0})
    assert result["status"] == "insufficient_data"
    warnings = result["horizons_sec"]["60"]["warnings"]
    assert warnings["unverified_alert_cells"] == 2
    assert all(check["status"] == "insufficient_data" for check in warnings["criteria"].values())


@pytest.mark.parametrize("status", ["not_scored", "no_paired_reference"])
def test_unscored_forecast_has_insufficient_evidence(status, report):
    report["spatial_forecast"] = {"status": status}
    result = assess(report, forecast={"min_density_skill_vs_persistence": 0},
                    warnings={"min_future_reference_cuts": 1})
    assert result["status"] == "insufficient_data"


@pytest.mark.parametrize("targets", [
    {"60": {"forecast": {"min_paired_samples": True}}},
    {"60": {"forecast": {"min_density_skill_vs_persistence": float("inf")}}},
    {"60": {"warnings": {"max_false_alert_cells": -1}}},
    {"60": {"warnings": {"max_false_alerts": 0}}},
    {"060": {"warnings": {"min_fully_sampled_cuts": 1}}},
    {"60": {"forecast": {}}},
])
def test_invalid_targets_fail_clearly(targets, report):
    with pytest.raises(ValueError, match="horizon"):
        assess_pilot_report(report, {"horizons_sec": targets})


def test_malformed_report_counts_are_rejected(report):
    report["spatial_forecast"]["summary_by_horizon_sec"]["60"]["paired_samples"] = "2"
    with pytest.raises(ValueError, match="nonnegative count"):
        assess(report, forecast={"min_paired_samples": 2})


def test_cli_records_input_hashes_and_refuses_overwrite(tmp_path, report):
    source, targets, output = (tmp_path / name for name in ("report.json", "targets.json", "decision.json"))
    source.write_text(json.dumps(report), encoding="utf-8")
    targets.write_text('{"horizons_sec":{"120":{"forecast":{"min_paired_samples":2}}}}', encoding="utf-8-sig")
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_pilot_report.py"
    command = [sys.executable, str(script), "--report", str(source), "--targets", str(targets), "--out", str(output)]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    assert run.returncode == 3, run.stderr
    decision = json.loads(output.read_text(encoding="utf-8"))
    assert decision["status"] == "insufficient_data"
    assert decision["inputs_sha256"] == {
        "report": sha256(source.read_bytes()).hexdigest(), "targets": sha256(targets.read_bytes()).hexdigest(),
    }

    run = subprocess.run(command, capture_output=True, text=True, check=False)
    assert run.returncode == 2
    assert json.loads(output.read_text(encoding="utf-8")) == decision
