import os
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_advisory_relay.py"


def test_loopback_rehearsal_retries_and_ignores_existing_receiver_configuration(tmp_path):
    env = {**os.environ, "CROWDGUARD_ADVISORY_WEBHOOK_URL": "invalid-configured-destination",
           "CROWDGUARD_REHEARSAL_RECEIVER": "invalid-inherited-rehearsal-destination"}
    result = subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=25)
    assert result.returncode == 0, result.stderr
    assert "HTTP 503, idempotent retry, acknowledged delivery" in result.stdout
    assert not list(tmp_path.iterdir())
