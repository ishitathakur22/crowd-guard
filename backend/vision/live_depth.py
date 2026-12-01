"""Apply optional, same-frame metric-depth evidence to calibrated people."""

import asyncio
from concurrent.futures import Future
from math import hypot, isfinite
from threading import Lock, Thread
from time import monotonic

from .depth_worker import DepthWorker, WorkerUnavailable


DEPTH_MODES = ("compare", "screen", "fuse")
DEPTH_INTERVAL_SEC = 0.5
DEPTH_TIMEOUT_SEC = 0.15
MIN_DEPTH_TIMEOUT_SEC = 0.01
MAX_DEPTH_TIMEOUT_SEC = 1.0
MAX_DEPTH_SHIFT_M = 1.0

_COUNTERS = (
    "frames_attempted", "frames_sampled", "frames_failed", "frames_timed_out", "frames_skipped_busy",
    "people_evaluated", "people_projected", "people_missing_depth", "people_off_floor",
    "people_rejected", "people_fused", "people_fallback",
)


def depth_timeout(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        seconds = 0
    if not MIN_DEPTH_TIMEOUT_SEC <= seconds <= MAX_DEPTH_TIMEOUT_SEC:
        raise ValueError("Metric-depth timeout must be between 0.01 and 1 second")
    return seconds


class LiveDepth:
    """Keep one native inference in flight and never use a map on a different frame."""

    def __init__(self, config=None, *, mode="compare", timeout=DEPTH_TIMEOUT_SEC, allowed=True, walls=(), device="auto"):
        self.configured = config is not None
        self.mode = mode if mode in DEPTH_MODES else None
        self.timeout = None
        self._walls = frozenset(walls)
        self._config = config
        self.requested_device = device
        self._setup_error = None
        self._state = "disabled"
        self._detail = None
        self._runtime = None
        self._runtime_lock = Lock()
        self._last_worker_status = {}
        self._job = None
        self._generation = 0
        self.reset()
        if self.configured:
            if not allowed:
                self._setup_error = "Live metric depth requires a shadow-pilot deployment"
            elif self.mode is None:
                self._setup_error = "Metric-depth mode must be compare, screen, or fuse"
            else:
                try:
                    self.timeout = depth_timeout(timeout)
                except ValueError as exc:
                    self._setup_error = str(exc)
            self._state = "unavailable" if self._setup_error else "pending"
            self._detail = self._setup_error

    def invalidate_session(self):
        self._generation += 1
        self._next_attempt = 0.0

    def reset(self):
        self.invalidate_session()
        self._stats = dict.fromkeys(_COUNTERS, 0)
        self._shift_sum = 0.0
        self._last_worker_status = {}

    @staticmethod
    def _binding(calibration):
        return (calibration.camera_id, calibration.frame_size, calibration.revision)

    def _matches(self, calibration):
        runtime = self._runtime
        return (calibration is not None and runtime is not None and self._binding(calibration) == (
            runtime.camera_id, runtime.frame_size, runtime.calibration_revision,
        ))

    def prepare(self, camera_id, calibration):
        """Validate an explicit live configuration before opening its camera."""
        if not self.configured:
            return True
        if self._setup_error:
            return False
        if calibration is None or camera_id != calibration.camera_id:
            self._state = "unavailable"
            self._detail = "Metric depth requires a measured calibration for this camera ID"
            return False
        previous = None
        with self._runtime_lock:
            if not self._matches(calibration):
                previous = self._runtime
                self._runtime = DepthWorker(self._config, calibration, self._walls, self.requested_device)
            runtime = self._runtime
        if previous is not None:
            previous.close()
        try:
            runtime.open()
        except ValueError as exc:
            if self._runtime is runtime:
                self.close()
                self._state = "unavailable"
                self._detail = str(exc)[:300]
            return False
        except WorkerUnavailable as exc:
            if self._runtime is not runtime:
                return False
            # A native startup stall should not block homography observations
            # indefinitely. The same binding will be retried on a later sample.
            self._state = "degraded"
            self._detail = str(exc)
            return True
        if self._runtime is not runtime:
            return False
        self._state = "ready"
        self._detail = None
        return True

    def close(self):
        self.invalidate_session()
        with self._runtime_lock:
            runtime, self._runtime = self._runtime, None
        if runtime is not None:
            runtime.close()
            self._last_worker_status = runtime.status()

    def status(self, calibration, *, replay=False):
        state, detail = self._state, self._detail
        if self.configured and replay:
            state, detail = "skipped_replay", None
        elif self._runtime is not None and state != "unavailable" and not self._matches(calibration):
            state, detail = "unavailable", "Camera calibration no longer matches the metric-depth configuration"
        projected = self._stats["people_projected"]
        runtime = self._runtime
        worker = runtime.status() if runtime is not None else self._last_worker_status
        if state == "ready" and worker.get("worker_retry_in_sec", 0) > 0:
            state, detail = "degraded", "Waiting to restart the metric-depth worker"
        return {
            "configured": self.configured,
            "mode": self.mode if self.configured else None,
            "status": state,
            "detail": detail,
            "interval_sec": DEPTH_INTERVAL_SEC if self.configured else None,
            "timeout_sec": self.timeout if self.mode != "compare" else None,
            "max_shift_m": MAX_DEPTH_SHIFT_M if self.configured else None,
            "requested_device": self.requested_device if self.configured else None,
            "mean_projected_shift_m": round(self._shift_sum / projected, 4) if projected else None,
            **self._stats,
            **worker,
        }

    def _run(self, job, runtime, frame, people):
        try:
            points = runtime.predict_points(frame, [person["pixel"] for person in people])
        except Exception as exc:
            job.set_exception(exc)
        else:
            job.set_result(points)

    def _start(self, frame, people):
        job = self._job = Future()
        Thread(target=self._run, args=(job, self._runtime, frame, people),
               name="metric-depth", daemon=True).start()
        return asyncio.wrap_future(job)

    async def apply(self, frame, calibration, people):
        if not self._matches(calibration):
            self._state = "unavailable"
            self._detail = "Decoded frame or calibration does not match the metric-depth configuration"
            return people
        if not people:
            return people
        now = monotonic()
        if now < self._next_attempt:
            return people
        if self._job is not None and not self._job.done():
            self._stats["frames_skipped_busy"] += 1
            return people
        if not self._runtime.can_attempt():
            return people
        self._next_attempt = now + DEPTH_INTERVAL_SEC
        self._stats["frames_attempted"] += 1
        generation = self._generation
        try:
            future = self._start(frame, people)
        except RuntimeError:
            self._job = None
            self._record_failure("Metric-depth worker could not start", len(people))
            return people
        if self.mode == "compare":
            future.add_done_callback(lambda done: self._compare(done, calibration, people, generation))
            return people

        # Consume failures even when the native call finishes after a timeout.
        future.add_done_callback(_consume_failure)
        try:
            points = await asyncio.wait_for(asyncio.shield(future), timeout=self.timeout)
        except TimeoutError:
            if generation == self._generation:
                self._stats["frames_timed_out"] += 1
                self._record_failure("Metric-depth inference exceeded its deadline", len(people))
            return people
        except Exception as exc:
            if generation == self._generation:
                detail = str(exc) if isinstance(exc, WorkerUnavailable) else "Metric-depth inference failed"
                self._record_failure(detail, len(people))
            return people
        return self._record_sample(calibration, people, points) if generation == self._generation else people

    def _compare(self, future, calibration, people, generation):
        if future.cancelled():
            return
        error = future.exception()
        if generation != self._generation:
            return
        if error is not None:
            detail = str(error) if isinstance(error, WorkerUnavailable) else "Metric-depth inference failed"
            self._record_failure(detail, len(people))
            return
        self._record_sample(calibration, people, future.result())

    def _record_failure(self, detail, number_of_people):
        self._state, self._detail = "degraded", detail
        self._stats["frames_failed"] += 1
        self._stats["people_fallback"] += number_of_people

    def _record_sample(self, calibration, people, points):
        self._state, self._detail = "ready", None
        self._stats["frames_sampled"] += 1
        self._stats["people_evaluated"] += len(people)
        output = []
        for person, (status, point) in zip(people, points, strict=True):
            if status == "outside_floor_tolerance":
                self._stats["people_off_floor"] += 1
                if self.mode != "compare":
                    self._stats["people_rejected"] += 1
                    continue
            elif status == "projected":
                x, y = point
                shift = hypot(x - person["x"], y - person["y"])
                walkable = (0 <= x < calibration.aggregator.grid_width
                            and 0 <= y < calibration.aggregator.grid_height
                            and (int(x), int(y)) not in self._walls and calibration.contains(x, y))
                if isfinite(shift) and walkable:
                    self._stats["people_projected"] += 1
                    self._shift_sum += shift
                    if self.mode == "fuse" and shift <= MAX_DEPTH_SHIFT_M:
                        self._stats["people_fused"] += 1
                        output.append({**person, "x": x, "y": y})
                        continue
                if self.mode == "fuse":
                    self._stats["people_fallback"] += 1
            else:
                if status == "missing_depth":
                    self._stats["people_missing_depth"] += 1
                self._stats["people_fallback"] += 1
            output.append(person)
        return output


def _consume_failure(future):
    if not future.cancelled():
        future.exception()
