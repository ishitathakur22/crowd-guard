"""Bound native metric-depth calls in a process that can be replaced."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from threading import Lock, Timer
from time import monotonic

import numpy as np


WORKER_START_TIMEOUT_SEC = 45.0
WORKER_INFERENCE_TIMEOUT_SEC = 5.0
WORKER_STOP_TIMEOUT_SEC = 2.0
WORKER_RETRY_MIN_SEC = 0.5
WORKER_RETRY_MAX_SEC = 8.0
MAX_CONTROL_BYTES = 2 * 1024 * 1024
MAX_FRAME_BYTES = 128 * 1024 * 1024
LENGTH = struct.Struct("!I")


class WorkerUnavailable(RuntimeError):
    """A native worker operation failed and can be retried after backoff."""


def _read_exact(stream, size):
    content = stream.read(size)
    if len(content) != size:
        raise EOFError("Depth worker closed its pipe")
    return content


def _read_message(stream):
    size, = LENGTH.unpack(_read_exact(stream, LENGTH.size))
    if not 0 < size <= MAX_CONTROL_BYTES:
        raise ValueError("Invalid depth worker control message length")
    result = json.loads(_read_exact(stream, size))
    if not isinstance(result, dict):
        raise ValueError("Invalid depth worker control message")
    return result


def _write_message(stream, data):
    content = json.dumps(data, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if not 0 < len(content) <= MAX_CONTROL_BYTES:
        raise ValueError("Invalid depth worker control message length")
    stream.write(LENGTH.pack(len(content)))
    stream.write(content)


def _worker_command():
    executable = sys.executable
    env = None
    # Match multiprocessing's Windows venv path. Killing a redirect launcher
    # would leave the actual interpreter and inherited pipe handles running.
    if sys.platform == "win32" and os.path.normcase(executable) != os.path.normcase(sys._base_executable):
        env = {**os.environ, "__PYVENV_LAUNCHER__": executable}
        executable = sys._base_executable
    root = Path(__file__).resolve().parents[2]
    return [executable, "-m", "backend.vision.depth_worker"], root, env


class DepthWorker:
    """Hold one process and make one binary frame request at a time."""

    def __init__(self, config, calibration, walls, device):
        self.camera_id = calibration.camera_id
        self.frame_size = calibration.frame_size
        self.calibration_revision = calibration.revision
        self._settings = {
            "config": str(Path(config).absolute()),
            "device": device,
            "camera_id": calibration.camera_id,
            "frame_size": calibration.frame_size,
            "revision": calibration.revision,
            "coverage": calibration.coverage,
            "grid_size": [calibration.aggregator.grid_width, calibration.aggregator.grid_height],
            "walls": sorted(walls),
        }
        self._lock = Lock()
        self._process = None
        self._retired = None
        self._closed = False
        self._retry_at = 0.0
        self._delay = WORKER_RETRY_MIN_SEC
        self._starts = 0
        self._recoveries = 0
        self._timeouts = 0
        self._failures = 0
        self._metadata = {}

    def status(self):
        with self._lock:
            return {
                **self._metadata,
                "worker_restarts": max(0, self._starts - 1),
                "worker_recoveries": self._recoveries,
                "worker_timeouts": self._timeouts,
                "worker_failures": self._failures,
                "worker_retry_in_sec": round(max(0.0, self._retry_at - monotonic()), 3),
            }

    def can_attempt(self):
        with self._lock:
            return (not self._closed and monotonic() >= self._retry_at
                    and (self._retired is None or self._retired.poll() is not None))

    def open(self):
        try:
            with self._lock:
                if self._closed:
                    raise WorkerUnavailable("Metric-depth worker is closed")
                if self._process is not None:
                    return self._process
                if self._retired is not None:
                    if self._retired.poll() is None:
                        raise WorkerUnavailable("Waiting for the stalled metric-depth worker to exit")
                    self._close_pipes(self._retired)
                    self._retired = None
                command, root, env = _worker_command()
                process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self._process = process
                self._starts += 1
        except OSError as exc:
            self._failure(None)
            raise WorkerUnavailable("Could not start the metric-depth worker") from exc

        response = self._request(process, self._settings, WORKER_START_TIMEOUT_SEC, "startup")
        if response.get("status") == "invalid_config":
            self._detach(process)
            raise ValueError(response.get("detail", "Invalid metric-depth configuration"))
        if response.get("status") != "ready":
            self._failure(process)
            raise WorkerUnavailable("Metric-depth worker could not initialize")
        with self._lock:
            if self._process is not process:
                raise WorkerUnavailable("Metric-depth worker was stopped")
            self._metadata = {key: response[key] for key in (
                "device", "requested_device", "device_timings_ms", "cuda_unavailable_reason", "model_sha256",
            ) if key in response}
            if self._starts > 1:
                self._recoveries += 1
        return process

    def predict_points(self, frame, pixels):
        if not isinstance(frame, np.ndarray) or frame.shape != self.frame_size[::-1] + (3,) or frame.dtype != np.uint8:
            raise ValueError("Metric-depth frame does not match its measured camera binding")
        if frame.nbytes > MAX_FRAME_BYTES:
            raise ValueError("Metric-depth frame is too large")
        if not self.can_attempt():
            raise WorkerUnavailable("Waiting to restart the metric-depth worker")
        process = self.open()
        response = self._request(process, {"pixels": pixels}, WORKER_INFERENCE_TIMEOUT_SEC, "inference",
                                 frame=frame)
        if response.get("status") == "inference_error":
            raise WorkerUnavailable("Metric-depth inference failed")
        points = response.get("points")
        if not isinstance(points, list) or len(points) != len(pixels):
            self._failure(process)
            raise WorkerUnavailable("Metric-depth worker returned invalid points")
        with self._lock:
            if self._process is process:
                self._retry_at = 0.0
                self._delay = WORKER_RETRY_MIN_SEC
        return points

    def _request(self, process, data, timeout, operation, *, frame=None):
        # Native code can stall with the protocol thread blocked in a pipe read
        # or write. The timer terminates the exact child and releases the pipe.
        gate = Lock()
        finished = False
        expired = False

        def terminate_stall():
            nonlocal expired
            with gate:
                if not finished:
                    expired = True
                    self._kill(process)

        watchdog = Timer(timeout, terminate_stall)
        watchdog.daemon = True
        watchdog.start()
        try:
            _write_message(process.stdin, data)
            if frame is not None:
                process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
            process.stdin.flush()
            response = _read_message(process.stdout)
        except (OSError, EOFError, ValueError):
            response = None
        finally:
            with gate:
                finished = True
                watchdog.cancel()
        if expired or response is None:
            self._failure(process, timed_out=expired)
            detail = f"Metric-depth worker {operation} stalled" if expired else "Metric-depth worker disconnected"
            raise WorkerUnavailable(detail)
        return response

    def _failure(self, process, *, timed_out=False):
        if process is not None and not self._detach(process):
            return
        with self._lock:
            if not self._closed:
                self._failures += 1
                self._timeouts += int(timed_out)
                self._retry_at = monotonic() + self._delay
                self._delay = min(self._delay * 2, WORKER_RETRY_MAX_SEC)

    @staticmethod
    def _kill(process):
        if process.poll() is None:
            try:
                process.kill()
            except OSError:
                if process.poll() is None:
                    raise

    def _detach(self, process):
        with self._lock:
            if self._process is not process:
                return False
            self._process = None
            self._retired = process
        self._kill(process)
        try:
            process.wait(timeout=WORKER_STOP_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            # Leave the pipes alone until the process exits. A blocked pipe
            # operation can hold a Python I/O lock while the child still lives.
            return True
        self._close_pipes(process)
        with self._lock:
            if self._retired is process:
                self._retired = None
        return True

    @staticmethod
    def _close_pipes(process):
        for stream in (process.stdin, process.stdout):
            try:
                stream.close()
            except OSError:
                pass
    def close(self):
        with self._lock:
            self._closed = True
            self._retry_at = 0.0
            process = self._process
        if process is not None:
            self._detach(process)


def _run_child(commands, replies):
    from .aggregator import VisionAggregator
    from .calibration import CameraCalibration
    from .metric_depth import MetricDepth

    settings = _read_message(commands)
    width, height = settings["frame_size"]
    if not 0 < width * height * 3 <= MAX_FRAME_BYTES:
        raise ValueError("Metric-depth frame is too large")
    calibration = CameraCalibration(settings["camera_id"], (width, height), tuple(map(tuple, settings["coverage"])),
                                    settings["revision"], None, VisionAggregator(*settings["grid_size"]))
    walls = set(map(tuple, settings["walls"]))
    try:
        runtime = MetricDepth.from_file(settings["config"], calibration, device=settings["device"])
        runtime.check_model()
    except (OSError, ValueError) as exc:
        _write_message(replies, {"status": "invalid_config", "detail": str(exc)[:300]})
        replies.flush()
        return
    metadata = {key: getattr(runtime, key) for key in (
        "device", "requested_device", "device_timings_ms", "cuda_unavailable_reason", "model_sha256",
    ) if hasattr(runtime, key)}
    _write_message(replies, {"status": "ready", **metadata})
    replies.flush()
    while True:
        message = _read_message(commands)
        frame = np.frombuffer(_read_exact(commands, width * height * 3), dtype=np.uint8).reshape(height, width, 3)
        try:
            depth = runtime.predict(frame)
            points = [runtime.point(depth, pixel, calibration, walls=walls) for pixel in message["pixels"]]
            _write_message(replies, {"status": "sampled", "points": points})
        except Exception:
            _write_message(replies, {"status": "inference_error"})
        replies.flush()


if __name__ == "__main__":
    # Reserve stdout for the protocol, even if an inference extension logs to
    # the underlying descriptor. The launcher discards stderr.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            _run_child(sys.stdin.buffer, replies)
        except (EOFError, BrokenPipeError):
            pass
