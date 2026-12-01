from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.check_handoff_report import assess_handoff_report
from scripts.eval_handoffs import summarize_handoffs


@pytest.fixture
def report():
    north_to_east = Counter(retained=3, missed=1)
    east_to_north = Counter(retained=1, switched=1)
    return {
        "format_version": 1,
        "handoffs": {**summarize_handoffs(north_to_east + east_to_north), "skipped_long_gaps": 2},
        "by_camera_direction": [
            {"from_camera": "north", "to_camera": "east", **summarize_handoffs(north_to_east)},
            {"from_camera": "east", "to_camera": "north", **summarize_handoffs(east_to_north)},
        ],
    }


def test_accepts_inclusive_overall_and_directional_limits(report):
    result = assess_handoff_report(report, {
        "overall": {"min_reference_handoffs": 6, "min_retention_rate": 4 / 6,
                    "max_missed_handoffs": 1, "max_identity_switches": 1},
        "by_camera_direction": [
            {"from_camera": "north", "to_camera": "east", "min_reference_handoffs": 4,
             "min_retention_rate": 0.75, "max_identity_switches": 0},
            {"from_camera": "east", "to_camera": "north", "max_identity_switches": 1},
        ],
    })
    assert result["status"] == "pass"
    assert result["overall"]["reference_handoffs"] == 6
    assert result["overall"]["criteria"]["max_missed_handoffs"] == {"target": 1, "actual": 1, "status": "pass"}
    assert [row["retention_rate"] for row in result["by_camera_direction"]] == [0.75, 0.5]


def test_undersampled_and_unseen_directions_are_insufficient(report):
    result = assess_handoff_report(report, {"by_camera_direction": [
        {"from_camera": "north", "to_camera": "east", "min_reference_handoffs": 5, "min_retention_rate": 1},
        {"from_camera": "south", "to_camera": "north", "max_identity_switches": 0},
    ]})
    assert result["status"] == "insufficient_data"
    assert result["overall"]["status"] == "not_requested"
    assert result["overall"]["reference_handoffs"] == 6
    sampled, unseen = result["by_camera_direction"]
    assert sampled["criteria"]["min_retention_rate"]["actual"] == 0.75
    assert sampled["criteria"]["min_retention_rate"]["status"] == "insufficient_data"
    assert unseen["reference_handoffs"] == 0 and unseen["retention_rate"] is None
    assert unseen["criteria"]["max_identity_switches"]["status"] == "insufficient_data"


def test_overall_failure_survives_an_unseen_direction(report):
    result = assess_handoff_report(report, {
        "overall": {"max_missed_handoffs": 0},
        "by_camera_direction": [{"from_camera": "south", "to_camera": "north", "min_retention_rate": 0}],
    })
    assert result["status"] == "fail"
    assert result["overall"]["criteria"]["max_missed_handoffs"]["status"] == "fail"
    assert result["by_camera_direction"][0]["status"] == "insufficient_data"


def test_zero_labeled_handoffs_cannot_satisfy_zero_switch_target():
    report = {"format_version": 1, "handoffs": summarize_handoffs(Counter()), "by_camera_direction": []}
    result = assess_handoff_report(report, {"overall": {"max_identity_switches": 0}})
    assert result["status"] == "insufficient_data"
    assert result["overall"]["criteria"]["min_reference_handoffs"]["target"] == 1


@pytest.mark.parametrize("criteria", [
    {"min_retention_rate": True}, {"min_retention_rate": 1.01}, {"min_retention_rate": float("inf")},
    {"min_reference_handoffs": 0}, {"max_identity_switches": 1.5}, {"max_missed_handoffs": -1},
    {"retention_rate": 1},
])
def test_rejects_invalid_criteria(report, criteria):
    with pytest.raises(ValueError, match="recognized|invalid value"):
        assess_handoff_report(report, {"overall": criteria})


def test_rejects_duplicate_directions_and_inconsistent_report(report):
    direction = {"from_camera": "north", "to_camera": "east", "min_reference_handoffs": 1}
    with pytest.raises(ValueError, match="duplicate target direction"):
        assess_handoff_report(report, {"by_camera_direction": [direction, direction]})
    report["handoffs"]["retention_rate"] = 0.5
    with pytest.raises(ValueError, match="retention_rate must agree"):
        assess_handoff_report(report, {"overall": {"min_reference_handoffs": 1}})
    report["handoffs"]["retention_rate"] = 4 / 6
    report["by_camera_direction"].pop()
    with pytest.raises(ValueError, match="overall handoff counts must agree"):
        assess_handoff_report(report, {"overall": {"min_reference_handoffs": 1}})


def test_cli_hashes_both_inputs_and_refuses_to_overwrite(tmp_path, report):
    source, targets, output = (tmp_path / name for name in ("handoffs.json", "targets.json", "decision.json"))
    source.write_text(json.dumps(report), encoding="utf-8")
    targets.write_text('{"overall":{"min_reference_handoffs":10}}', encoding="utf-8-sig")
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_handoff_report.py"
    command = [sys.executable, str(script), "--report", str(source), "--targets", str(targets), "--out", str(output)]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    assert run.returncode == 3, run.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["inputs_sha256"] == {
        "report": sha256(source.read_bytes()).hexdigest(), "targets": sha256(targets.read_bytes()).hexdigest(),
    }
    assert subprocess.run(command, capture_output=True, check=False).returncode == 2
    assert json.loads(output.read_text(encoding="utf-8")) == result
