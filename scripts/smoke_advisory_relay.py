"""Rehearse live advisory delivery on loopback with generated dashboard snapshots."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep, time

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve


def snapshot(warning):
    captured_at = time()
    observation = {
        "shadow_mode": True, "status": "fresh", "source": "camera", "source_id": "synthetic-rehearsal",
        "session_id": "fixture", "calibration_revision": "fixture-r1", "captured_at": captured_at,
        "age_sec": 0, "max_age_sec": 3, "coverage": [[True]], "observed_count": 3,
    }
    return {"type": "state_update", "state": {
        "observation": observation,
        "forecast_observation": {**observation, "refresh_interval_sec": 5},
        "forecast_source": "observed", "predictions": [{"timestamp_offset_sec": 60}],
        "forecast_warnings": ([{"warning_id": "pileup_0_0", "source": "observed", "current_breach": False,
                                "eta_sec": 12}] if warning else []),
    }}


def dashboard(connection):
    try:
        connection.send(json.dumps(snapshot(False)))
        sleep(0.05)
        connection.send(json.dumps(snapshot(True)))
        connection.recv(timeout=5)
    except (ConnectionClosed, TimeoutError):
        pass


def rehearse():
    requests = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            if self.path != "/advisories" or not 0 < size <= 4096:
                self.send_error(400)
                return
            requests.append((self.headers.get("Idempotency-Key"), self.rfile.read(size)))
            self.send_response(503 if len(requests) == 1 else 204)
            self.end_headers()

        def log_message(self, *_args):
            pass

    with (TemporaryDirectory(prefix="crowdguard-relay-") as directory,
          ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as receiver,
          serve(dashboard, "127.0.0.1", 0, close_timeout=1) as ws_server):
        ws_thread, receiver_thread = (Thread(target=server.serve_forever, daemon=True)
                                      for server in (ws_server, receiver))
        ws_thread.start()
        receiver_thread.start()
        try:
            path = Path(directory) / "health.json"
            command = [sys.executable, str(Path(__file__).with_name("relay_live_advisories.py")),
                       "--port", str(ws_server.socket.getsockname()[1]), "--duration-sec", "3",
                       "--send", "--webhook-env", "CROWDGUARD_REHEARSAL_RECEIVER", "--health-report", str(path)]
            env = {**os.environ, "CROWDGUARD_REHEARSAL_RECEIVER": f"http://127.0.0.1:{receiver.server_port}/advisories"}
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
            if result.returncode:
                raise RuntimeError(f"Live relay failed. {result.stderr.strip()}")
            health = json.loads(path.read_text(encoding="utf-8"))
            if len(requests) != 2 or requests[0] != requests[1]:
                raise RuntimeError("Expected one webhook delivery and one identical retry")
            key, body = requests[0]
            event = json.loads(body)
            if (not key or key != event.get("advisory_id") or event.get("warning_id") != "pileup_0_0"
                    or event.get("event_type") != "crowdguard_live_shadow_advisory"):
                raise RuntimeError("Webhook payload or idempotency key changed")
            if (health["delivered"], health["retried"], health["delivery_errors"], health["shutdown_incomplete"]) != (1, 1, 1, False):
                raise RuntimeError("Relay health did not record the acknowledged retry and complete shutdown")
        finally:
            ws_server.shutdown()
            receiver.shutdown()
            ws_thread.join(timeout=5)
            receiver_thread.join(timeout=5)


if __name__ == "__main__":
    try:
        rehearse()
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"Advisory rehearsal failed. {exc}")
    print("Synthetic live advisory rehearsal passed (HTTP 503, idempotent retry, acknowledged delivery).")
