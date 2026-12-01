import asyncio
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision import capture, pipeline as vision


@pytest.fixture
def capture_worker(tmp_path, monkeypatch):
    # Override the native decoder in the child only. The real subprocess,
    # command pipe, framing, deadlines, and process cleanup still run.
    (tmp_path / "cv2.py").write_text('''
from pathlib import Path
import threading

import numpy as np


class VideoCapture:
    def __init__(self, source):
        self.source = source
        self.reads = 0
        if source == "fixture-stall-open":
            Path(__file__).with_name("open-started").touch()
            threading.Event().wait()

    def isOpened(self):
        return True

    def read(self):
        self.reads += 1
        if self.source == "fixture-stall-read" and self.reads == 2:
            Path(__file__).with_name("read-started").touch()
            threading.Event().wait()
        if self.reads == 1:
            return True, np.arange(24, dtype=np.uint8).reshape(2, 4, 3)[:, ::-1]
        if self.reads == 2:
            return True, np.arange(8, dtype=np.uint8).reshape(2, 4)
        return False, None

    def release(self):
        Path(__file__).with_name("released").touch()
''', encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    launched = []
    popen = capture.subprocess.Popen

    def track_process(command, **options):
        assert len(command) == 2
        assert all(process.poll() is not None for process in launched)
        process = popen(command, **options)
        launched.append(process)
        return process

    monkeypatch.setattr(capture.subprocess, "Popen", track_process)
    yield launched
    for process in launched:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_live_capture_subprocess_preserves_color_grayscale_and_eof(capture_worker, tmp_path):
    async def exercise():
        live = await capture.LiveCapture.open("fixture")
        assert live is not None
        stop = asyncio.Event()
        try:
            color_ok, color = await live.read(stop)
            gray_ok, gray = await live.read(stop)
            assert color_ok and gray_ok
            np.testing.assert_array_equal(color, np.arange(24).reshape(2, 4, 3)[:, ::-1])
            np.testing.assert_array_equal(gray, np.arange(8).reshape(2, 4))
            assert await live.read(stop) == (False, None)
        finally:
            await live.close()

    asyncio.run(exercise())
    assert capture_worker[0].poll() == 0
    assert (tmp_path / "released").is_file()


@pytest.mark.parametrize("dimensions", [(2, 2, 5), (32768, 32768, 3), (0, 10, 3)])
def test_invalid_dimensions_are_rejected_before_reading_payload(dimensions):
    header = capture.FRAME_HEADER.pack(*dimensions)
    stdout = BytesIO(header)
    live = capture.LiveCapture(SimpleNamespace(stdin=BytesIO(), stdout=stdout))
    with pytest.raises(ValueError, match="Invalid frame dimensions"):
        live._read()


def test_stalled_open_is_terminated_before_returning(capture_worker, tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "OPEN_TIMEOUT_SEC", 4.0)
    assert asyncio.run(capture.LiveCapture.open("fixture-stall-open")) is None
    assert (tmp_path / "open-started").is_file()
    assert capture_worker[0].poll() is not None
    assert not (tmp_path / "released").exists()


def test_stalled_read_clears_observation_and_recovers_with_a_new_session(capture_worker, tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "READ_TIMEOUT_SEC", 0.5)
    monkeypatch.setattr(vision, "LIVE_RETRY_SEC", 0)
    monkeypatch.setattr(vision.model_manager, "get_status", lambda: {})
    camera = vision.VisionPipeline(source="fixture", calibration_path=tmp_path / "calibration.json",
                                   include_traffic=False, include_scene_descriptions=False)
    resets, observations, lost, statuses = [], [], [], []
    camera.workers = {"crowd": SimpleNamespace(reset_tracking=lambda: resets.append(True), predict=lambda _: [])}
    camera.on_observation_lost = lost.append
    camera.on_vision_update = lambda health: statuses.append(health["stream_status"])

    def observe(frame):
        observations.append(frame)
        if len(observations) == 2:
            camera.stop()

    camera.on_observation = observe

    async def exercise():
        first = await camera.open_capture("fixture-stall-read")
        assert first is not None
        await camera.run_capture(first, "camera", "camera-test")

    try:
        asyncio.run(exercise())
    finally:
        camera.executor.shutdown()
    assert (tmp_path / "read-started").is_file()
    assert len(capture_worker) == 2 and all(process.poll() is not None for process in capture_worker)
    assert resets == [True, True]
    assert len(observations) == 2
    assert observations[0].session_id != observations[1].session_id
    assert lost == [frame.session_id for frame in observations]
    assert statuses == ["connecting", "streaming", "disconnected", "streaming", "stopped"]
    assert camera.capture_health()["read_failures"] == camera.capture_health()["reconnect_successes"] == 1


def test_stopping_interrupts_a_pending_native_read(capture_worker, tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "READ_TIMEOUT_SEC", 30)

    async def exercise():
        live = await capture.LiveCapture.open("fixture-stall-read")
        assert live is not None
        stop = asyncio.Event()
        try:
            assert (await live.read(stop))[0]
            read = asyncio.create_task(live.read(stop))
            async with asyncio.timeout(5):
                while not (tmp_path / "read-started").is_file():
                    await asyncio.sleep(0.01)
            stop.set()
            assert await asyncio.wait_for(read, timeout=2) == (False, None)
        finally:
            await live.close()

    asyncio.run(exercise())
    assert capture_worker[0].poll() is not None
    assert not (tmp_path / "released").exists()
