import asyncio
import json
from threading import Event
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")

from backend.vision import live_depth
from scripts import publish_camera


@pytest.fixture
def calibration():
    return SimpleNamespace(camera_id="north", frame_size=(100, 60), revision="current",
                           aggregator=SimpleNamespace(grid_width=10, grid_height=6),
                           contains=lambda x, y: 0 <= x < 8 and 0 <= y < 6)


def prepare(monkeypatch, calibration, runtime, **options):
    runtime.camera_id = calibration.camera_id
    runtime.frame_size = calibration.frame_size
    runtime.calibration_revision = calibration.revision
    def worker(_path, bound_camera, walls, _device):
        def predict_points(frame, pixels):
            prediction = runtime.predict(frame)
            return [runtime.point(prediction, pixel, bound_camera, walls=walls) for pixel in pixels]

        runtime.open = lambda: None
        runtime.close = lambda: None
        runtime.can_attempt = lambda: True
        runtime.status = dict
        runtime.predict_points = predict_points
        return runtime

    monkeypatch.setattr(live_depth, "DepthWorker", worker)
    depth = live_depth.LiveDepth("fixture.json", **options)
    assert depth.prepare(calibration.camera_id, calibration)
    return depth


def person(name, *, x=2, y=3):
    return {"id": name, "pixel": name, "x": x, "y": y}


async def complete_job(depth):
    await asyncio.wait_for(asyncio.wrap_future(depth._job), 5)
    await asyncio.sleep(0)


@pytest.mark.parametrize("invalidated", [False, True])
def test_compare_preserves_observations_while_sampling_and_discards_old_session(monkeypatch, calibration, invalidated):
    release = Event()
    frame = object()
    people = [person("tracks")]

    def predict(image):
        assert image is frame
        assert release.wait(5)
        return image

    runtime = SimpleNamespace(predict=predict, point=lambda *_args, **_options: ("projected", (2.5, 3)))
    depth = prepare(monkeypatch, calibration, runtime, mode="compare")

    async def exercise():
        try:
            assert await depth.apply(frame, calibration, people) is people
            assert depth.status(calibration)["frames_sampled"] == 0
            if invalidated:
                depth.invalidate_session()
        finally:
            release.set()
            await complete_job(depth)

    asyncio.run(exercise())
    status = depth.status(calibration)
    assert status["frames_attempted"] == 1
    assert status["frames_sampled"] == (0 if invalidated else 1)
    assert status["mean_projected_shift_m"] == (None if invalidated else 0.5)
    assert status["people_rejected"] == status["people_fused"] == 0


@pytest.mark.parametrize("mode", ["screen", "fuse"])
def test_active_modes_screen_only_off_floor_and_bound_position_changes(monkeypatch, calibration, mode):
    projections = {
        "verified": ("projected", (2.25, 3)),
        "off-floor": ("outside_floor_tolerance", None),
        "missing": ("missing_depth", None),
        "large-shift": ("projected", (4, 3)),
        "wall": ("projected", (3, 3)),
        "outside": ("outside_walkable_coverage", None),
    }
    runtime = SimpleNamespace(predict=lambda image: image,
                              point=lambda _image, pixel, _cal, *, walls: projections[pixel])
    depth = prepare(monkeypatch, calibration, runtime, mode=mode, timeout=1, walls={(3, 3)})
    observations = [person(name) for name in projections]

    result = asyncio.run(depth.apply(object(), calibration, observations))

    assert [sample["id"] for sample in result] == ["verified", "missing", "large-shift", "wall", "outside"]
    assert [sample["x"] for sample in result] == [2.25 if mode == "fuse" else 2, 2, 2, 2, 2]
    assert all(sample["x"] == 2 for sample in observations)
    status = depth.status(calibration)
    assert status["frames_sampled"] == 1
    assert status["people_rejected"] == status["people_off_floor"] == status["people_missing_depth"] == 1
    assert status["people_fused"] == (1 if mode == "fuse" else 0)


def test_timed_out_depth_falls_back_and_keeps_only_one_job_across_session_reset(monkeypatch, calibration):
    release = Event()
    slow, next_frame = object(), object()
    inputs = []

    def predict(image):
        inputs.append(image)
        if image is slow:
            assert release.wait(5)
        return image

    runtime = SimpleNamespace(predict=predict, point=lambda *_args, **_options: ("projected", (2.5, 3)))
    depth = prepare(monkeypatch, calibration, runtime, mode="fuse", timeout=0.01)
    people = [person("tracks")]

    async def exercise():
        try:
            assert await depth.apply(slow, calibration, people) is people
            assert depth.status(calibration)["frames_timed_out"] == 1
            depth.invalidate_session()
            assert await depth.apply(next_frame, calibration, people) is people
            assert depth.status(calibration)["frames_skipped_busy"] == 1
        finally:
            release.set()
            await complete_job(depth)
        assert inputs == [slow]
        assert depth.status(calibration)["people_fused"] == 0
        depth.timeout = 1
        assert (await depth.apply(next_frame, calibration, people))[0]["x"] == 2.5

    asyncio.run(exercise())
    assert inputs == [slow, next_frame]


def test_changed_calibration_never_reuses_loaded_model(monkeypatch, calibration):
    def unexpected_call(_image):
        pytest.fail("inference attempted after calibration changed")

    depth = prepare(monkeypatch, calibration, SimpleNamespace(predict=unexpected_call), mode="fuse")
    moved = SimpleNamespace(**{**vars(calibration), "revision": "camera-moved"})
    people = [person("tracks")]
    assert asyncio.run(depth.apply(object(), moved, people)) is people
    assert depth.status(moved)["status"] == "unavailable"
    assert depth.status(moved, replay=True)["status"] == "skipped_replay"
    assert depth.status(moved)["frames_attempted"] == 0


def test_active_result_is_discarded_when_session_ends_during_inference(monkeypatch, calibration):
    started, release = Event(), Event()

    def predict(image):
        started.set()
        assert release.wait(5)
        return image

    runtime = SimpleNamespace(predict=predict, point=lambda *_args, **_options: ("projected", (2.5, 3)))
    depth = prepare(monkeypatch, calibration, runtime, mode="fuse", timeout=1)
    people = [person("tracked")]

    async def exercise():
        pending = asyncio.create_task(depth.apply(object(), calibration, people))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            depth.invalidate_session()
        finally:
            release.set()
        assert await pending is people

    asyncio.run(exercise())
    status = depth.status(calibration)
    assert status["frames_sampled"] == status["people_fused"] == status["frames_timed_out"] == 0


@pytest.mark.parametrize("mode", ["screen", "fuse"])
@pytest.mark.parametrize("has_venue", [False, True])
def test_active_publisher_depth_needs_matching_venue_before_starting_capture(tmp_path, monkeypatch, has_venue, mode):
    calibration = tmp_path / "north.json"
    calibration.write_text('{"grid_width":10,"grid_height":6}', encoding="utf-8")
    weights = tmp_path / "fixture.pt"
    weights.touch()
    venue = None
    if has_venue:
        venue = tmp_path / "venue.json"
        venue.write_text(json.dumps({"width": 8, "height": 6, "exits": [[7, 5]],
                                     "gates": [{"id": "gate", "position": [1, 1], "line": [[1, 0], [1, 2]],
                                                "inward": [1, 0]}]}), encoding="utf-8")
    monkeypatch.setattr(publish_camera, "ObservationPublisher", lambda *_: pytest.fail("started the publisher"))
    message = "does not match the camera calibration" if has_venue else "requires --metric-depth-venue"

    with pytest.raises(ValueError, match=message):
        asyncio.run(publish_camera.publish_camera(2, calibration, weights, "http://localhost:8001", "fixture-token",
                                                   metric_depth_config=tmp_path / "depth.json", metric_depth_mode=mode,
                                                   metric_depth_venue=venue))
