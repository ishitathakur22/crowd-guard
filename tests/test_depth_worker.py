"""Exercise process watchdogs without a camera, model download, or network calls."""

from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from backend.vision import depth_worker


CHILD = """\
import json
import struct
import sys
import time

commands, replies = sys.stdin.buffer, sys.stdout.buffer

def read_message():
    header = commands.read(4)
    if len(header) != 4:
        raise SystemExit(0)
    return json.loads(commands.read(struct.unpack('!I', header)[0]))

def send(message):
    data = json.dumps(message).encode()
    replies.write(struct.pack('!I', len(data)) + data)
    replies.flush()

settings = read_message()
if sys.argv[1] == 'stall_open':
    time.sleep(30)
send({'status': 'ready', 'device': settings['device'], 'model_sha256': 'fixture-model'})
width, height = settings['frame_size']
while True:
    message = read_message()
    frame = commands.read(width * height * 3)
    if sys.argv[1] == 'stall_frame':
        time.sleep(30)
    send({'status': 'sampled', 'points': [['projected', pixel] for pixel in message['pixels']]})
"""


@pytest.mark.parametrize("stall", ["stall_open", "stall_frame"])
def test_worker_watchdog_replaces_stalled_process(monkeypatch, stall):
    command, root, env = depth_worker._worker_command()
    behaviors = iter((stall, "recover"))

    def fake_command():
        return [command[0], "-c", CHILD, next(behaviors)], root, env

    clock = [monotonic()]
    monkeypatch.setattr(depth_worker, "_worker_command", fake_command)
    monkeypatch.setattr(depth_worker, "monotonic", lambda: clock[0])
    monkeypatch.setattr(depth_worker, "WORKER_START_TIMEOUT_SEC", 2.0)
    monkeypatch.setattr(depth_worker, "WORKER_INFERENCE_TIMEOUT_SEC", 0.25)
    calibration = SimpleNamespace(camera_id="north", frame_size=(2, 2), revision="current", coverage=(),
                                  aggregator=SimpleNamespace(grid_width=10, grid_height=6))
    worker = depth_worker.DepthWorker(Path("fixture-depth.json"), calibration, (), "cuda:0")
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    try:
        if stall == "stall_frame":
            stalled = worker.open()
            with pytest.raises(depth_worker.WorkerUnavailable, match="inference stalled"):
                worker.predict_points(frame, [(1, 1)])
            assert stalled.poll() is not None
        else:
            with pytest.raises(depth_worker.WorkerUnavailable, match="startup stalled"):
                worker.open()

        assert not worker.can_attempt()
        assert worker.status()["worker_timeouts"] == 1
        clock[0] += 1.0
        assert worker.predict_points(frame, [(1, 0)]) == [["projected", [1, 0]]]
        assert worker.status() == {
            "device": "cuda:0", "model_sha256": "fixture-model", "worker_restarts": 1,
            "worker_recoveries": 1, "worker_timeouts": 1, "worker_failures": 1, "worker_retry_in_sec": 0.0,
        }
        recovered = worker.open()
    finally:
        worker.close()

    assert recovered.poll() is not None
