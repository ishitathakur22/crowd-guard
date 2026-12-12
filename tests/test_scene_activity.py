import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")

from backend import main
from backend.autopilot import Autopilot
from backend.vision.pipeline import VisionPipeline


def test_scene_activity_is_opt_in(monkeypatch):
    record = Mock()
    monkeypatch.setattr(main, "LOG_SCENE_NOTES", False)
    monkeypatch.setattr(main, "sim_engine", SimpleNamespace(autopilot=SimpleNamespace(record=record)))

    asyncio.run(main._record_scene_description({
        "camera_id": "north", "captured_at": 134.5, "summary": "A queue is visible.",
    }))

    record.assert_not_called()


def test_replay_scene_notes_follow_media_time_and_survive_completion(tmp_path):
    pipeline = VisionPipeline(calibration_path=tmp_path / "calibration.json", include_scene_descriptions=False)
    describe = Mock(return_value="People are crossing.")
    pipeline._scene_model = SimpleNamespace(describe=describe)
    updates = []
    pipeline.on_vision_update = updates.append
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    async def exercise():
        for timestamp in (0, 14.9, 15, 29.9, 30):
            await pipeline._sample_replay_scene(frame, SimpleNamespace(
                source="replay", camera_id="clip", session_id="replay", captured_at=timestamp,
            ))
        pipeline._status("ended")
        assert updates[-1]["vlm_analysis"] == {
            "source": "replay", "captured_at": 30, "camera_id": "clip", "summary": "People are crossing.",
        }
        pipeline._status("connecting")
        assert updates[-1]["vlm_analysis"] is None

    asyncio.run(exercise())
    assert describe.call_count == 3


@pytest.mark.parametrize("patch", [{"camera_id": "rtsp://camera"}, {"camera_id": ""},
                                    {"captured_at": float("nan")}, {"captured_at": True}, {"summary": "  "}])
def test_scene_activity_rejects_invalid_metadata(monkeypatch, patch):
    record = Mock()
    monkeypatch.setattr(main, "LOG_SCENE_NOTES", True)
    monkeypatch.setattr(main, "sim_engine", SimpleNamespace(autopilot=SimpleNamespace(record=record)))
    scene = {"camera_id": "north", "captured_at": 134.5, "summary": "A queue is visible."}

    asyncio.run(main._record_scene_description({**scene, **patch}))

    record.assert_not_called()


def test_scene_activity_records_one_completed_live_result(tmp_path, monkeypatch):
    log_path = tmp_path / "autopilot_log.jsonl"
    autopilot = Autopilot(log_path=log_path)
    monkeypatch.setattr(main, "LOG_SCENE_NOTES", True)
    monkeypatch.setattr(main, "sim_engine", SimpleNamespace(autopilot=autopilot, sim_time=17.5))
    pipeline = VisionPipeline(calibration_path=tmp_path / "calibration.json", include_scene_descriptions=False)
    pipeline.on_scene_description = main._record_scene_description
    pipeline._scene_model = SimpleNamespace(describe=lambda _frame: "People stand at the entrance.")
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    observation = SimpleNamespace(camera_id="north", captured_at=134.5, received_at=20.0,
                                  source="replay", session_id="first")

    async def exercise():
        pipeline._schedule_scene_description(frame, observation)
        assert pipeline._scene_task is None
        observation.source = "camera"
        pipeline._schedule_scene_description(frame, observation)
        pipeline._status("disconnected")
        await pipeline._scene_task
        assert not log_path.exists()

        observation.session_id = "second"
        pipeline._schedule_scene_description(frame, observation)
        current = pipeline._scene_task
        pipeline._schedule_scene_description(frame, observation)
        assert pipeline._scene_task is current
        await current

    try:
        asyncio.run(exercise())
    finally:
        pipeline.executor.shutdown()

    assert pipeline.last_vlm_analysis == {
        "camera_id": "north", "captured_at": 134.5, "summary": "People stand at the entrance.",
    }
    entry, = autopilot.recent()
    assert entry["kind"] == "scene_description" and entry["source"] == "system"
    assert entry["message"] == "Machine-generated scene note for north. People stand at the entrance."
    assert entry["details"] == {"camera_id": "north", "captured_at_unix_sec": 134.5, "machine_generated": True}
    assert entry["sim_time_sec"] == 17.5
    assert json.loads(log_path.read_text(encoding="utf-8")) == entry
    assert not autopilot.enabled and not autopilot.pending
