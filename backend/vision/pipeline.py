"""Person detection and replay adapters for the shared observation stream."""

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import ceil, isfinite
from pathlib import Path
from uuid import uuid4

import cv2

from ..model_checkpoints import (
    CROWD_MODEL_SPECS,
    SURVEILLANCE_SHA256,
    WEIGHTS_DIR,
    crowd_worker_options,
    get_crowd_model_spec,
    infer_crowd_model_mode,
    verify_checkpoint,
)
from ..observations import ObservationFrame, ObservationPerson
from .aggregator import VisionAggregator
from .calibration import CameraCalibration
from .capture import LiveCapture
from .live_depth import DEPTH_TIMEOUT_SEC, LiveDepth
from .model_manager import model_manager
from .models import YOLOWorker
from .vlm import LiveSceneVLM, VLM_ENABLED_FILE

logger = logging.getLogger("VisionPipeline")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm"}
LIVE_RETRY_SEC = 0.5
SCENE_DESCRIPTION_INTERVAL_SEC = 15
CAPTURE_LATENCY_WINDOW = 120


def _is_replay_source(source):
    return isinstance(source, (str, os.PathLike)) and "://" not in os.fspath(source) and Path(source).is_file()


def _open_replay(source):
    cap = cv2.VideoCapture(os.fspath(source))
    if cap.isOpened():
        return cap
    cap.release()
    return None


async def _close_capture(cap):
    if isinstance(cap, LiveCapture):
        await cap.close()
    else:
        await asyncio.to_thread(cap.release)


async def _read_replay_frame(cap):
    read = asyncio.create_task(asyncio.to_thread(cap.read))
    try:
        return await asyncio.shield(read)
    except asyncio.CancelledError:
        # A caller cancelling replay must still wait before releasing the handle.
        await asyncio.gather(read, return_exceptions=True)
        raise


async def _verify_unknown_length_replay(path, processed, stop):
    """Require an independent strict decode when capture has no frame count."""
    ffmpeg = os.environ.get("CROWDGUARD_FFMPEG") or shutil.which("ffmpeg")
    if not ffmpeg or path is None:
        return "Cannot verify this video's ending without a frame count. Set CROWDGUARD_FFMPEG to FFmpeg's executable."
    try:
        process = subprocess.Popen(
            [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
             "-i", str(Path(path).resolve()), "-map", "0:v:0", "-fps_mode", "passthrough",
             "-stats_period", "3600", "-progress", "pipe:1", "-f", "null", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        return "Could not start FFmpeg to verify the video ending. Check CROWDGUARD_FFMPEG."
    output = asyncio.create_task(asyncio.to_thread(process.communicate))
    stopped = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait((output, stopped), return_when=asyncio.FIRST_COMPLETED)
        if stop.is_set():
            return None
        stdout, _ = await output
        counts = re.findall(rb"^frame=\s*(\d+)\s*$", stdout, re.MULTILINE)
        if process.returncode != 0 or not counts or b"progress=end" not in stdout:
            return "FFmpeg could not verify the complete video. The recording may be damaged."
        if int(counts[-1]) != processed:
            return f"Video scan processed {processed} frames, but FFmpeg decoded {int(counts[-1])}."
        return None
    finally:
        stopped.cancel()
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await asyncio.gather(output, stopped, return_exceptions=True)


class VisionPipeline:
    """Read a fixed camera or replay and publish one observation per decoded frame."""

    CALIBRATION_FILE = Path(__file__).resolve().parents[1] / "data" / "vision_calibration.json"

    def __init__(self, source=0, grid_width=100.0, grid_height=100.0, *,
                 calibration_path=None, person_weights=None, crowd_model="default",
                 include_traffic=True, surveillance_weights=None,
                 include_scene_descriptions=True, metric_depth_config=None, metric_depth_mode="compare",
                 metric_depth_timeout=DEPTH_TIMEOUT_SEC, metric_depth_allowed=True, metric_depth_walls=(),
                 metric_depth_device="auto"):
        if calibration_path is not None:
            self.CALIBRATION_FILE = Path(calibration_path)
        self.source = source
        self.grid_size = (grid_width, grid_height)
        self.running = False
        self.mode = "idle"
        self.stream_status = "idle"
        self.cap = None
        self.calibration = None
        self.aggregator = VisionAggregator(grid_width, grid_height)
        self._init_lock = threading.Lock()
        self._stop_requested = asyncio.Event()
        self._calibration_epoch = 0
        self._metric_depth = LiveDepth(metric_depth_config, mode=metric_depth_mode, timeout=metric_depth_timeout,
                                      allowed=metric_depth_allowed, walls=metric_depth_walls, device=metric_depth_device)

        crowd_worker, self.crowd_model = self._make_crowd_worker(crowd_model, person_weights)
        self.workers = {"crowd": crowd_worker}
        if include_traffic:
            self.workers["traffic"] = YOLOWorker(
                str(WEIGHTS_DIR / "yolov8s.pt"), "traffic", classes=[2, 3, 5, 7],
            )
        self._surveillance_error = None
        if surveillance_weights is not None:
            self.workers["surveillance"] = YOLOWorker(
                str(surveillance_weights), "surveillance", classes=[0], image_size=640,
            )
        self.executor = ThreadPoolExecutor(max_workers=len(self.workers))
        self.pilot_runtime = None
        self.on_observation = None
        self.on_observation_lost = None
        self.on_vision_update = None
        self.on_scene_description = None
        self.fps = 0.0
        self.frame_count = 0
        self.total_frames = 0
        self._reset_capture_health()
        self.last_vlm_analysis = None
        self._scene_model = None
        try:
            if include_scene_descriptions and VLM_ENABLED_FILE.is_file():
                self._scene_model = LiveSceneVLM()
        except (OSError, ValueError) as exc:
            logger.warning("Scene descriptions unavailable: %s", exc)
        self._scene_task = None
        self._scene_session = None
        self._next_scene_time = 0.0
        self.load_calibration()

    def _make_crowd_worker(self, crowd_model="default", person_weights=None):
        if person_weights is not None:
            inferred = infer_crowd_model_mode(person_weights)
            options = crowd_worker_options(person_weights)
            worker = YOLOWorker(str(person_weights), "crowd", classes=[0], track=True, **options)
            return worker, inferred or "custom"
        spec = get_crowd_model_spec(crowd_model, weights_dir=WEIGHTS_DIR)
        worker = YOLOWorker(str(spec["path"]), "crowd", classes=[0], track=True, **crowd_worker_options(spec["mode"]))
        return worker, spec["mode"]

    def crowd_model_status(self):
        """Describe the active crowd detector mode and readiness of each built-in mode."""
        modes = []
        for mode in CROWD_MODEL_SPECS:
            spec = get_crowd_model_spec(mode, weights_dir=WEIGHTS_DIR)
            path = spec["path"]
            available = path.is_file()
            verified = False
            error = None
            try:
                verify_checkpoint(path, spec["sha256"])
                verified = True
            except (OSError, ValueError) as exc:
                error = (
                    f"{path.name} is missing. Run: python download_models.py --with-crowdhuman"
                    if mode == "crowdhuman" and not available
                    else str(exc)
                )
            modes.append({
                "mode": spec["mode"],
                "label": spec["label"],
                "architecture": spec["architecture"],
                "license": spec["license"],
                "non_commercial": spec["non_commercial"],
                "filename": spec["filename"],
                "image_size": spec["image_size"],
                "iou": spec["iou"],
                "max_det": spec["max_det"],
                "available": available,
                "verified": verified,
                "error": error,
            })
        crowd = self.workers.get("crowd")
        return {
            "mode": self.crowd_model,
            "weights": Path(crowd.model_path).name if crowd is not None else None,
            "loaded": bool(crowd is not None and crowd.loaded),
            "pilot_override": bool(self.pilot_runtime is not None and self.pilot_runtime.detector is not None),
            "running": self.running,
            "modes": modes,
        }

    def set_crowd_model(self, mode):
        """Switch the primary crowd detector mode while capture is stopped."""
        if self.running:
            raise RuntimeError("Stop local capture or replay before changing the crowd detector")
        spec = get_crowd_model_spec(mode, weights_dir=WEIGHTS_DIR)
        path = spec["path"]
        if not path.is_file() and spec["mode"] == "crowdhuman":
            raise ValueError(
                f"{path.name} is missing. Run: python download_models.py --with-crowdhuman"
            )
        verify_checkpoint(path, spec["sha256"])

        previous = self.workers.get("crowd")
        if (
            self.crowd_model == spec["mode"]
            and previous is not None
            and Path(previous.model_path).resolve() == path.resolve()
        ):
            return self.crowd_model_status()

        if previous is not None and hasattr(previous, "unload"):
            previous.unload()
        worker, effective_mode = self._make_crowd_worker(spec["mode"], None)
        self.workers["crowd"] = worker
        self.crowd_model = effective_mode
        return self.crowd_model_status()

    def initialize(self):
        """Load only the detection workers. Narrative models are optional."""
        with self._init_lock:
            loaded, unavailable = [], {}
            for name, worker in self._selected_workers().items():
                if name == "surveillance":
                    self._surveillance_error = None
                    if not worker.loaded:
                        try:
                            verify_checkpoint(Path(worker.model_path), SURVEILLANCE_SHA256)
                        except (OSError, ValueError) as exc:
                            self._surveillance_error = str(exc)
                            unavailable[name] = self._surveillance_error
                            logger.warning("Supplemental surveillance detector unavailable: %s", exc)
                            continue
                if worker.loaded or worker.load():
                    loaded.append(name)
                else:
                    unavailable[name] = worker.load_error or "model could not be loaded"
                    if name == "surveillance":
                        self._surveillance_error = unavailable[name]
            return {
                "loaded": "crowd" in loaded,
                "models": sorted(loaded),
                "unavailable": unavailable,
                "device": model_manager.device,
            }

    def warm_cuda_scene_model(self):
        """Run a private startup probe without publishing a synthetic scene."""
        import numpy as np

        if self._scene_model is None or self._scene_model.device != "cuda":
            raise RuntimeError("CUDA scene descriptions required. Run setup.bat --private.")
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        image[48:176, 48:176] = (0, 0, 255)
        self._scene_model.describe(image)

    def _selected_workers(self):
        if self.pilot_runtime is not None and self.pilot_runtime.detector is not None:
            return {**self.workers, "crowd": self.pilot_runtime.detector}
        return self.workers

    def _predict_surveillance(self, worker, frame):
        if self._surveillance_error is not None:
            return None
        try:
            return worker.predict(frame)
        except Exception:
            self._surveillance_error = "Supplemental detection failed during capture."
            logger.exception("Supplemental surveillance detection failed")
            return None

    def load_calibration(self):
        try:
            data = json.loads(Path(self.CALIBRATION_FILE).read_text(encoding="utf-8-sig"))
            if (data.get("grid_width"), data.get("grid_height")) != self.grid_size:
                return False
        except (OSError, ValueError, AttributeError):
            return False
        calibration = CameraCalibration.from_data(data, self.grid_size)
        if calibration is not None:
            self.calibration = calibration
            self.aggregator = calibration.aggregator
            return True
        # Older calibration files may still be opened for inspection. They lack a
        # camera identity, resolution and measured coverage, so only bound files fuse.
        if any(key in data for key in ("camera_id", "frame_size", "coverage_polygon_grid")):
            return False
        return self.aggregator.calibrate(
            data.get("reference_points_img"), data.get("reference_points_grid")
        )

    def save_calibration(self, reference_points_img, reference_points_grid, *,
                         camera_id=None, frame_size=None, coverage_polygon_grid=None,
                         check_points_img=None, check_points_grid=None):
        data = {
            "reference_points_img": reference_points_img,
            "reference_points_grid": reference_points_grid,
            "grid_width": self.grid_size[0],
            "grid_height": self.grid_size[1],
        }
        if camera_id is None and frame_size is None and coverage_polygon_grid is None:
            if check_points_img is not None or check_points_grid is not None:
                return False
            calibration = None
            aggregator = VisionAggregator(*self.grid_size)
            if not aggregator.calibrate(reference_points_img, reference_points_grid):
                return False
        else:
            data.update(
                camera_id=camera_id, frame_size=frame_size,
                coverage_polygon_grid=coverage_polygon_grid,
                check_points_img=check_points_img, check_points_grid=check_points_grid,
            )
            calibration = CameraCalibration.from_data(data, self.grid_size)
            if calibration is None:
                return False
            aggregator = calibration.aggregator

        path = Path(self.CALIBRATION_FILE)
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(data, output, indent=2, allow_nan=False)
            temporary.replace(path)
        except (OSError, ValueError) as exc:
            logger.warning("Calibration could not be saved: %s", exc)
            return False
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self.calibration = calibration
        self.aggregator = aggregator
        self._calibration_epoch += 1
        return True

    def calibration_status(self):
        calibration = self.calibration
        return {
            "calibrated": self.aggregator.is_calibrated,
            "proper_homography": self.aggregator.is_proper_homography,
            "fusion_ready": calibration is not None,
            "camera_id": calibration.camera_id if calibration else None,
            "frame_size": calibration.frame_size if calibration else None,
            "coverage_polygon_grid": calibration.coverage if calibration else None,
            "calibration_revision": calibration.revision if calibration else None,
            "check_rmse_m": calibration.check_rmse_m if calibration else None,
            "saved_file": Path(self.CALIBRATION_FILE).exists(),
            "grid_width": self.grid_size[0],
            "grid_height": self.grid_size[1],
        }

    def matching_calibration(self, camera_id, frame_size):
        calibration = self.calibration
        if calibration and (calibration.camera_id, calibration.frame_size) == (camera_id, frame_size):
            return calibration
        return None

    def set_source(self, source):
        self.source = source

    def _reset_capture_health(self, source=None):
        self._capture_source = source
        self._processed_frames = 0
        self._read_failures = 0
        self._replay_error = None
        self._reconnect_attempts = 0
        self._reconnect_successes = 0
        self._latest_capture_monotonic = None
        self._capture_latency_ms = deque(maxlen=CAPTURE_LATENCY_WINDOW)
        self._metric_depth.reset()

    def prepare_metric_depth(self, camera_id):
        """Validate an opt-in depth model before opening a live camera."""
        self._capture_source = "camera"
        return self._metric_depth.prepare(camera_id, self.calibration)

    async def close_metric_depth(self):
        """Release a potentially stalled depth process without blocking the capture loop."""
        if self._metric_depth.configured:
            await asyncio.to_thread(self._metric_depth.close)

    def metric_depth_status(self):
        return self._metric_depth.status(self.calibration, replay=self._capture_source == "replay")

    def capture_health(self):
        """Snapshot one local capture or replay, including time since the latest observation."""
        latest = self._latest_capture_monotonic
        age = None if latest is None else round(max(0.0, time.monotonic() - latest), 3)
        samples = sorted(self._capture_latency_ms)
        p95 = round(samples[ceil(0.95 * len(samples)) - 1], 1) if samples else None
        surveillance = self.workers.get("surveillance")
        scene = self._scene_model
        return {
            "source": self._capture_source,
            "scene_model": {"device": scene.device, "loaded": scene.loaded}
            if isinstance(scene, LiveSceneVLM) else None,
            "processed_frames": self._processed_frames,
            "read_failures": self._read_failures,
            "replay_error": self._replay_error,
            "reconnect_attempts": self._reconnect_attempts,
            "reconnect_successes": self._reconnect_successes,
            "latest_frame_age_sec": age,
            "capture_to_observation_p95_ms": p95,
            "latency_sample_count": len(samples),
            "hardware_dropped_frames": None,
            "metric_depth": self.metric_depth_status(),
            "surveillance": {"loaded": surveillance.loaded, "error": self._surveillance_error}
            if surveillance is not None else None,
        }

    async def open_capture(self, source):
        if _is_replay_source(source):
            return await asyncio.to_thread(_open_replay, source)
        return await LiveCapture.open(source, self._stop_requested if self.running else None)

    def _status(self, status, session_id=None):
        self.stream_status = status
        if status != "streaming":
            self.fps = 0.0
            if status != "ended" or (self.last_vlm_analysis or {}).get("source") != "replay":
                self.last_vlm_analysis = None
            self._scene_session = None
            self._metric_depth.invalidate_session()
            if session_id is not None and self.on_observation_lost is not None:
                self.on_observation_lost(session_id)
            if self.on_vision_update is not None:
                self.on_vision_update({
                    "stream_status": status, "mode": self.mode, "fps": 0,
                    "frame": self.frame_count, "total_frames": self.total_frames,
                    "vlm_analysis": self.last_vlm_analysis,
                    "pilot_models": self.pilot_runtime.latest if status == "ended" and self.pilot_runtime else None,
                })

    def _schedule_scene_description(self, frame, observation):
        if self._scene_model is None or observation.source != "camera":
            return
        if self._scene_session != observation.session_id:
            self._scene_session = observation.session_id
            self._next_scene_time = 0.0
        if observation.received_at < self._next_scene_time:
            return
        if self._scene_task is not None and not self._scene_task.done():
            return
        self._scene_task = asyncio.create_task(self._describe_scene(frame.copy(), observation))

    async def _sample_replay_scene(self, frame, observation):
        if self._scene_model is None:
            return
        if self._scene_session != observation.session_id:
            self._scene_session = observation.session_id
            self._next_scene_time = 0.0
        if observation.captured_at >= self._next_scene_time:
            # Keep replay samples on the media timeline even when decoding
            # runs faster than playback or the model needs to warm up.
            if self._scene_task is not None:
                await asyncio.shield(self._scene_task)
            if not self._stop_requested.is_set():
                self._scene_task = asyncio.create_task(self._describe_scene(frame.copy(), observation))
                await asyncio.shield(self._scene_task)

    async def _describe_scene(self, frame, observation):
        try:
            summary = await asyncio.to_thread(self._scene_model.describe, frame)
        except Exception as exc:
            if self._scene_session == observation.session_id:
                self.last_vlm_analysis = None
                self._next_scene_time = float("inf")
                logger.warning("Scene descriptions paused for this capture session: %s", exc)
            return
        if self._scene_session == observation.session_id and not self._stop_requested.is_set():
            is_replay = observation.source == "replay"
            clock = observation.captured_at if is_replay else time.monotonic()
            self._next_scene_time = clock + SCENE_DESCRIPTION_INTERVAL_SEC
            self.last_vlm_analysis = {
                "summary": summary, "captured_at": observation.captured_at, "camera_id": observation.camera_id,
            }
            if is_replay:
                self.last_vlm_analysis["source"] = "replay"
            elif self.on_scene_description is not None:
                await self.on_scene_description(self.last_vlm_analysis)

    async def start(self):
        """Process the configured source. Kept for direct callers."""
        self.prepare()
        replay = _is_replay_source(self.source)
        self._capture_source = "replay" if replay else "camera"
        camera_id = "unbound-replay" if replay else f"webcam:{self.source}"
        if not replay and self._metric_depth.configured and self.calibration is not None:
            camera_id = self.calibration.camera_id
        try:
            if not replay and not await asyncio.to_thread(self.prepare_metric_depth, camera_id):
                self._status("unavailable")
                return
            cap = await self.open_capture(self.source)
        except BaseException:
            await self.close_metric_depth()
            raise
        if cap is None:
            await self.close_metric_depth()
            self._status("unavailable")
            return
        await self.run_capture(cap, "replay" if replay else "camera", camera_id,
                               replay_path=self.source if replay else None)

    async def run_capture(self, cap, source, camera_id, *, realtime=True, require_calibration=False,
                          replay_path=None):
        """Process an open source. Capture time and inference completion use distinct clocks."""
        self.cap = cap
        self.running = True
        self.mode = "video" if source == "replay" else "live"
        self.frame_count = 0
        self.total_frames = 0
        self._reset_capture_health(source)
        session_id = uuid4().hex
        previous_media_time = None
        playback_started = time.monotonic()
        fps_started, fps_frames = playback_started, 0
        preview = VisionAggregator(*self.grid_size)
        preview_size = None
        previous_mapping = None
        end_status = "ended"

        try:
            native_fps = 30
            runtime = self.pilot_runtime
            workers = self._selected_workers()
            if runtime is not None:
                runtime.reset()
            if source == "replay":
                total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                if isfinite(total_frames) and total_frames > 0:
                    self.total_frames = int(total_frames)
                reported_fps = cap.get(cv2.CAP_PROP_FPS)
                if 0 < reported_fps < 1000:
                    native_fps = reported_fps
            workers["crowd"].reset_tracking()
            self._status("connecting")
            while not self._stop_requested.is_set():
                if isinstance(cap, LiveCapture):
                    ok, frame = await cap.read(self._stop_requested)
                else:
                    ok, frame = await _read_replay_frame(cap)
                if self._stop_requested.is_set():
                    break
                if not ok or frame is None:
                    if source == "replay":
                        if self.frame_count == 0 or self.frame_count < self.total_frames:
                            self._read_failures += 1
                            self._replay_error = (
                                f"Video stopped after {self.frame_count} of {self.total_frames} expected frames."
                                if self.total_frames else "Video contains no readable frames."
                            )
                        elif not self.total_frames:
                            self._replay_error = await _verify_unknown_length_replay(
                                replay_path, self.frame_count, self._stop_requested,
                            )
                            if self._replay_error:
                                self._read_failures += 1
                            elif not self._stop_requested.is_set():
                                end_status = "unverified"
                                self._replay_error = (
                                    f"Decoded {self.frame_count} frames. The recording has no declared length, "
                                    "so completion cannot be verified."
                                )
                        if self._replay_error:
                            logger.warning("%s", self._replay_error)
                            if end_status != "unverified":
                                end_status = "error"
                        break
                    self._read_failures += 1
                    self._status("disconnected", session_id)
                    self.cap = None
                    await _close_capture(cap)
                    cap = None
                    while cap is None and not self._stop_requested.is_set():
                        try:
                            await asyncio.wait_for(self._stop_requested.wait(), timeout=LIVE_RETRY_SEC)
                        except TimeoutError:
                            pass
                        if not self._stop_requested.is_set():
                            self._reconnect_attempts += 1
                            cap = await self.open_capture(self.source)
                    self.cap = cap
                    if cap is not None:
                        self._reconnect_successes += 1
                        fps_started, fps_frames = time.monotonic(), 0
                        session_id = uuid4().hex
                        workers["crowd"].reset_tracking()
                        if runtime is not None:
                            runtime.reset_window()
                    continue

                if source == "replay":
                    media_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if (not isfinite(media_time) or media_time < 0
                            or (previous_media_time is not None and media_time <= previous_media_time)):
                        media_time = 0 if previous_media_time is None else previous_media_time + 1 / native_fps
                    if previous_media_time is None:
                        playback_started -= media_time
                    previous_media_time = media_time
                    capture_monotonic = time.monotonic()
                    # Keep the API's calibrated replay timeline meaningful to the engine.
                    # Unbound scans remain as fast as inference allows.
                    if realtime and self.calibration and self.calibration.camera_id == camera_id:
                        capture_monotonic = playback_started + media_time
                        delay = capture_monotonic - time.monotonic()
                        if delay > 0:
                            try:
                                await asyncio.wait_for(self._stop_requested.wait(), timeout=delay)
                            except TimeoutError:
                                pass
                    captured_at = media_time
                else:
                    captured_at = time.time()
                    capture_monotonic = time.monotonic()
                if self._stop_requested.is_set():
                    break

                height, width = frame.shape[:2]
                size = (width, height)
                calibration = self.matching_calibration(camera_id, size)
                if require_calibration and calibration is None:
                    raise ValueError(f"Capture {camera_id} at {size} has no matching calibration")
                mapping = self._calibration_epoch, size
                if runtime is not None and previous_mapping != mapping:
                    runtime.validate_source(camera_id, size, calibration is not None)
                if previous_mapping is not None and previous_mapping != mapping:
                    self._status("connecting", session_id)
                    session_id = uuid4().hex
                    workers["crowd"].reset_tracking()
                    if runtime is not None:
                        runtime.reset_window()
                previous_mapping = mapping

                self.frame_count += 1
                fps_frames += 1
                loop = asyncio.get_running_loop()
                results = await asyncio.gather(*(
                    loop.run_in_executor(self.executor, self._predict_surveillance, worker, frame)
                    if name == "surveillance" else loop.run_in_executor(self.executor, worker.predict, frame)
                    for name, worker in workers.items()
                ))
                if self._stop_requested.is_set():
                    break
                if mapping[0] != self._calibration_epoch:
                    continue

                if calibration is None and preview_size != size:
                    preview.calibrate_from_corners(*size)
                    preview_size = size
                aggregator = calibration.aggregator if calibration else preview
                # Only the person detector contributes. Its NMS and tracking
                # resolve boxes, including distinct pedestrians that overlap.
                metric_depth = source == "camera" and self._metric_depth.configured
                agents = aggregator.aggregate(self.frame_count, results[0], deduplicate=False,
                                              include_pixels=metric_depth)
                agents = [det for det in agents if det["class_id"] == 0
                          and (calibration is None or calibration.contains(det["x"], det["y"]))]
                if metric_depth:
                    agents = await self._metric_depth.apply(frame, calibration, agents)
                    if self._stop_requested.is_set():
                        break
                    if mapping[0] != self._calibration_epoch:
                        self._metric_depth.invalidate_session()
                        continue
                people = tuple(
                    ObservationPerson(det["x"], det["y"], det["id"] if det["tracked"] else None, det["conf"])
                    for det in agents
                )
                now = time.monotonic()
                observation = ObservationFrame(
                    source=source, camera_id=camera_id, session_id=session_id, sequence=self.frame_count,
                    captured_at=captured_at, received_at=now, capture_monotonic=capture_monotonic,
                    people=people, calibration_revision=calibration.revision if calibration else None,
                    coverage=calibration.coverage if calibration else None,
                )
                pilot_result = None
                if runtime is not None:
                    pilot_result = await loop.run_in_executor(self.executor, runtime.predict, frame, observation)
                    if self._stop_requested.is_set():
                        break
                    now = time.monotonic()
                self._processed_frames += 1
                self._latest_capture_monotonic = capture_monotonic
                latency_ms = max(0.0, (now - capture_monotonic) * 1000)
                self._capture_latency_ms.append(latency_ms)
                if self.on_observation is not None:
                    self.on_observation(observation)
                if now - fps_started >= 1:
                    self.fps = round(fps_frames / (now - fps_started), 1)
                    fps_started, fps_frames = now, 0
                self._status("streaming")
                if source == "replay":
                    await self._sample_replay_scene(frame, observation)
                    if self._stop_requested.is_set():
                        break
                else:
                    self._schedule_scene_description(frame, observation)
                if self.on_vision_update is not None:
                    counts = {name: len(detections) for name, detections in zip(workers, results)
                              if detections is not None}
                    self.on_vision_update({
                        "stream_status": "streaming", "mode": self.mode, "crowd_model": self.crowd_model,
                        "fps": self.fps, "latency_ms": round(latency_ms, 1),
                        "frame": self.frame_count, "total_frames": self.total_frames,
                        "detections": counts, "total_detections": sum(counts.values()) - counts.get("surveillance", 0),
                        "model_manager": model_manager.get_status(),
                        "vlm_analysis": self.last_vlm_analysis, "pilot_models": pilot_result,
                    })

        except Exception:
            end_status = "error"
            logger.exception("Vision capture failed")
        finally:
            try:
                if cap is not None:
                    await _close_capture(cap)
            finally:
                self.cap = None
                self.running = False
                self.mode = "idle"
                try:
                    self._status("stopped" if self._stop_requested.is_set() else end_status, session_id)
                finally:
                    if source == "camera":
                        await self.close_metric_depth()

    @staticmethod
    def video_paths(paths):
        videos = []
        for path in map(Path, paths):
            if path.is_dir():
                videos.extend(sorted(child for child in path.iterdir()
                                     if child.is_file() and child.suffix.lower() in VIDEO_EXTENSIONS))
            elif path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                videos.append(path)
        return list(dict.fromkeys(videos))

    async def scan_videos(self, paths, camera_id=None):
        for path in paths:
            if self._stop_requested.is_set():
                break
            self._reset_capture_health("replay")
            cap = await self.open_capture(str(path))
            if cap is None:
                self.frame_count = self.total_frames = 0
                self._replay_error = "Could not open the selected video."
                self._status("unavailable")
                break
            await self.run_capture(cap, "replay", camera_id or "unbound-replay", replay_path=path)
            if self.stream_status != "ended":
                break

    def prepare(self):
        self._stop_requested = asyncio.Event()
        self._reset_capture_health()

    def stop(self):
        """Request shutdown; the capture task releases its device after the last read."""
        self._stop_requested.set()
        self._metric_depth.invalidate_session()
