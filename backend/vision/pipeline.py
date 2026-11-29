"""Person detection and replay adapters for the shared observation stream."""

import asyncio
import json
import logging
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path
from uuid import uuid4

import cv2

from ..observations import ObservationFrame, ObservationPerson
from .aggregator import VisionAggregator
from .calibration import CameraCalibration
from .model_manager import model_manager
from .models import YOLOWorker

logger = logging.getLogger("VisionPipeline")
WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm"}
LIVE_RETRY_SEC = 0.5


class VisionPipeline:
    """Read a fixed camera or replay and publish one observation per decoded frame."""

    CALIBRATION_FILE = Path(__file__).resolve().parents[1] / "data" / "vision_calibration.json"

    def __init__(self, source=0, grid_width=100.0, grid_height=100.0, *,
                 calibration_path=None, person_weights=None, include_traffic=True):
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

        self.workers = {
            "crowd": YOLOWorker(str(person_weights or WEIGHTS_DIR / "yolov8n.pt"),
                                "crowd", classes=[0], track=True),
        }
        if include_traffic:
            self.workers["traffic"] = YOLOWorker(
                str(WEIGHTS_DIR / "yolov8s.pt"), "traffic", classes=[2, 3, 5, 7],
            )
        self.executor = ThreadPoolExecutor(max_workers=len(self.workers))
        self.on_observation = None
        self.on_observation_lost = None
        self.on_vision_update = None
        self.fps = 0.0
        self.frame_count = 0
        self.total_frames = 0
        self.last_vlm_analysis = None
        self.load_calibration()

    def initialize(self):
        """Load only the detection workers. Narrative models are optional."""
        with self._init_lock:
            loaded, unavailable = [], {}
            for name, worker in self.workers.items():
                if worker.loaded or worker.load():
                    loaded.append(name)
                else:
                    unavailable[name] = worker.load_error or "model could not be loaded"
            return {
                "loaded": "crowd" in loaded,
                "models": sorted(loaded),
                "unavailable": unavailable,
                "device": model_manager.device,
            }

    def load_calibration(self):
        try:
            data = json.loads(Path(self.CALIBRATION_FILE).read_text(encoding="utf-8"))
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

    @staticmethod
    async def open_capture(source):
        cap = await asyncio.to_thread(cv2.VideoCapture, source)
        if cap.isOpened():
            return cap
        cap.release()
        return None

    def _status(self, status, session_id=None):
        self.stream_status = status
        if status != "streaming":
            self.fps = 0.0
            if session_id is not None and self.on_observation_lost is not None:
                self.on_observation_lost(session_id)
            if self.on_vision_update is not None:
                self.on_vision_update({
                    "stream_status": status, "mode": self.mode, "fps": 0,
                    "frame": self.frame_count, "total_frames": self.total_frames,
                })

    async def start(self):
        """Process the configured source. Kept for direct callers."""
        self.prepare()
        replay = isinstance(self.source, (str, os.PathLike)) and Path(self.source).is_file()
        cap = await self.open_capture(self.source)
        if cap is None:
            self._status("unavailable")
            return
        await self.run_capture(cap, "replay" if replay else "camera",
                               "unbound-replay" if replay else f"webcam:{self.source}")

    async def run_capture(self, cap, source, camera_id, *, realtime=True, require_calibration=False):
        """Process an open source. Capture time and inference completion use distinct clocks."""
        self.cap = cap
        self.running = True
        self.mode = "video" if source == "replay" else "live"
        self.frame_count = 0
        self.total_frames = 0
        session_id = uuid4().hex
        previous_media_time = None
        playback_started = time.monotonic()
        fps_started, fps_frames = playback_started, 0
        preview = VisionAggregator(*self.grid_size)
        preview_size = None
        previous_mapping = None
        end_status = "ended"

        try:
            if source == "replay":
                total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                if isfinite(total_frames) and total_frames > 0:
                    self.total_frames = int(total_frames)
            native_fps = cap.get(cv2.CAP_PROP_FPS)
            if not 0 < native_fps < 1000:
                native_fps = 30
            self.workers["crowd"].reset_tracking()
            self._status("connecting")
            while not self._stop_requested.is_set():
                ok, frame = await asyncio.to_thread(cap.read)
                if self._stop_requested.is_set():
                    break
                if not ok:
                    if source == "replay":
                        break
                    self._status("disconnected", session_id)
                    cap.release()
                    cap = None
                    while cap is None and not self._stop_requested.is_set():
                        await asyncio.sleep(LIVE_RETRY_SEC)
                        if not self._stop_requested.is_set():
                            cap = await self.open_capture(self.source)
                    self.cap = cap
                    if cap is not None:
                        session_id = uuid4().hex
                        self.workers["crowd"].reset_tracking()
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
                if previous_mapping is not None and previous_mapping != mapping:
                    self._status("connecting", session_id)
                    session_id = uuid4().hex
                    self.workers["crowd"].reset_tracking()
                previous_mapping = mapping

                self.frame_count += 1
                fps_frames += 1
                loop = asyncio.get_running_loop()
                results = await asyncio.gather(*(
                    loop.run_in_executor(self.executor, worker.predict, frame)
                    for worker in self.workers.values()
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
                agents = aggregator.aggregate(self.frame_count, results[0], deduplicate=False)
                people = tuple(
                    ObservationPerson(det["x"], det["y"], det["id"] if det["tracked"] else None, det["conf"])
                    for det in agents
                    if det["class_id"] == 0 and (not calibration or calibration.contains(det["x"], det["y"]))
                )
                now = time.monotonic()
                observation = ObservationFrame(
                    source=source, camera_id=camera_id, session_id=session_id, sequence=self.frame_count,
                    captured_at=captured_at, received_at=now, capture_monotonic=capture_monotonic,
                    people=people, calibration_revision=calibration.revision if calibration else None,
                    coverage=calibration.coverage if calibration else None,
                )
                if self.on_observation is not None:
                    self.on_observation(observation)
                if now - fps_started >= 1:
                    self.fps = round(fps_frames / (now - fps_started), 1)
                    fps_started, fps_frames = now, 0
                self._status("streaming")
                if self.on_vision_update is not None:
                    counts = {name: len(detections) for name, detections in zip(self.workers, results)}
                    self.on_vision_update({
                        "stream_status": "streaming", "mode": self.mode,
                        "fps": self.fps, "latency_ms": round((now - capture_monotonic) * 1000, 1),
                        "frame": self.frame_count, "total_frames": self.total_frames,
                        "detections": counts, "total_detections": sum(counts.values()),
                        "model_manager": model_manager.get_status(),
                    })

        except Exception:
            end_status = "error"
            logger.exception("Vision capture failed")
        finally:
            if cap is not None:
                cap.release()
            self.cap = None
            self.running = False
            self.mode = "idle"
            self._status("stopped" if self._stop_requested.is_set() else end_status, session_id)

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
            cap = await self.open_capture(str(path))
            if cap is None:
                self._status("unavailable")
                continue
            await self.run_capture(cap, "replay", camera_id or "unbound-replay")

    def prepare(self):
        self._stop_requested = asyncio.Event()

    def stop(self):
        """Request shutdown; the capture task releases its device after the last read."""
        self._stop_requested.set()
