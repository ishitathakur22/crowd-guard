import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_pilot.py"


def test_synthetic_pilot_cli_uses_its_own_venue_and_writes_a_new_report(tmp_path):
    pytest.importorskip("cv2")
    missing = str(tmp_path / "real-pilot-inputs.json")
    output = tmp_path / "reports" / "pilot-rehearsal.json"
    command = [sys.executable, str(SCRIPT), "--out", str(output)]
    env = {**os.environ, "ENABLE_VISION": "0", "CROWD_VENUE_LAYOUT": missing, "CROWDGUARD_CALIBRATION_PATH": missing,
           "CROWDGUARD_CAMERA_REGISTRY": missing, "CROWD_GATE_ARRIVALS": missing, "CROWD_SFM_PROFILE": missing}
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "Synthetic shadow-pilot rehearsal passed" in result.stdout
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report == {
        "format_version": 1, "source": "synthetic", "status": "passed", "checks": [
            "shadow_actuation_blocked", "overlap_deduplicated", "venue_track_retained",
            "stale_observation_cleared", "fresh_coverage_restored", "publisher_depth_health_session_bound",
        ],
    }

    duplicate = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10)
    assert duplicate.returncode != 0
    assert "choose a new report path" in duplicate.stderr
    assert json.loads(output.read_text(encoding="utf-8")) == report
