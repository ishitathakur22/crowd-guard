import asyncio
from io import StringIO
import hashlib
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision import pipeline
from backend.vision import vlm
from scripts import setup_vlm


@pytest.mark.parametrize("device,wheel", [("cpu", setup_vlm.WINDOWS_CPU_WHEEL), ("cuda", setup_vlm.WINDOWS_CUDA_WHEEL)])
def test_setup_enables_descriptions_only_after_image_inference(tmp_path, monkeypatch, device, wheel):
    marker = tmp_path / ".live-vlm"
    steps = []
    monkeypatch.setattr(setup_vlm, "VLM_ENABLED_FILE", marker)

    def record_command(command, check):
        steps.append(command)

    monkeypatch.setattr(setup_vlm.subprocess, "run", record_command)
    monkeypatch.setattr(setup_vlm, "download_vlm", lambda: steps.append("download"))

    class TestWorker:
        def __init__(self, *, device):
            steps.append(device)

        def describe(self, image):
            assert not marker.exists()
            assert image.shape == (224, 224, 3)
            steps.append("inference")
            return "A red square on black."

    monkeypatch.setattr(setup_vlm, "LiveSceneVLM", TestWorker)
    setup_vlm.install(device)

    install, dependencies, check, initialize, *setup_steps = steps
    assert install[-1] == wheel and "--force-reinstall" in install
    assert dependencies[-1] == "diskcache==5.6.3" and check[-1] == "check"
    assert (initialize[-1] == "--check-cuda") == (device == "cuda")
    assert setup_steps == ["download", device, "inference"]
    assert marker.read_text(encoding="ascii").strip() == device


def test_saved_vlm_device_supports_legacy_cpu_marker(tmp_path):
    worker = pipeline.LiveSceneVLM
    marker = tmp_path / ".live-vlm"
    marker.touch()
    assert worker(tmp_path).device == "cpu"
    marker.write_text("cuda\n", encoding="ascii")
    assert worker(tmp_path).device == "cuda"


@pytest.mark.parametrize("use_gpu", [False, True])
def test_vlm_load_disables_prompt_cache(tmp_path, monkeypatch, use_gpu):
    cache_settings = []
    model = SimpleNamespace(set_cache=cache_settings.append, close=lambda: None)
    checkpoints = {}
    for filename in vlm.VLM_CHECKPOINTS:
        data = filename.encode("ascii")
        (tmp_path / filename).write_bytes(data)
        checkpoints[filename] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(vlm, "VLM_CHECKPOINTS", checkpoints)
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(
        Llama=lambda **kwargs: model, llama_supports_gpu_offload=lambda: True,
    ))
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_chat_format", SimpleNamespace(
        MTMDChatHandler=lambda **kwargs: object(),
    ))
    monkeypatch.setattr(vlm, "atexit", SimpleNamespace(register=lambda close: None))

    assert vlm._load_model(tmp_path, use_gpu) is model
    assert cache_settings == [None]


def test_vlm_rejects_modified_checkpoint_before_loading(tmp_path, monkeypatch):
    filename = next(iter(vlm.VLM_CHECKPOINTS))
    (tmp_path / filename).write_bytes(b"invalid model")
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(
        Llama=lambda **kwargs: pytest.fail("unverified model reached the native loader"),
        llama_supports_gpu_offload=lambda: True,
    ))
    with pytest.raises(ValueError, match="published SHA-256"):
        vlm._load_model(tmp_path, use_gpu=False)


def test_vlm_download_uses_pinned_revision(tmp_path, monkeypatch):
    calls = []

    def download(*, repo_id, filename, revision, local_dir):
        calls.append((repo_id, filename, revision, local_dir))
        return str(local_dir / filename)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setattr(vlm, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(vlm, "verify_checkpoint", lambda path, digest: calls.append((path, digest)))

    vlm.download_vlm()

    expected = []
    for filename, digest in vlm.VLM_CHECKPOINTS.items():
        expected.extend([(vlm.VLM_REPO, filename, vlm.VLM_REVISION, tmp_path), (tmp_path / filename, digest)])
    assert calls == expected


def test_vlm_requests_structured_scene_description():
    def complete(**options):
        format_ = options["response_format"]
        assert format_["type"] == "json_object"
        assert format_["schema"]["required"] == ["summary"]
        assert format_["schema"]["additionalProperties"] is False
        return {"choices": [{"message": {"content": '{"summary":" A crowd  queues. "}'}}]}

    assert vlm._describe_image(SimpleNamespace(create_chat_completion=complete), "data:image/jpeg;base64,") == (
        "A crowd queues."
    )


@pytest.mark.parametrize("content", [None, "A crowd queues.", '{"summary":"  "}', '{"summary":7}',
                                    '{"summary":"A crowd queues.","risk":"high"}'])
def test_vlm_rejects_invalid_structured_scene_description(content):
    model = SimpleNamespace(create_chat_completion=lambda **options: {"choices": [{"message": {"content": content}}]})
    with pytest.raises(RuntimeError, match="invalid scene description"):
        vlm._describe_image(model, "data:image/jpeg;base64,")


def test_windows_vlm_uses_project_cuda_dlls(tmp_path, monkeypatch):
    libraries = tmp_path / "torch" / "lib"
    libraries.mkdir(parents=True)
    monkeypatch.setattr(vlm, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(vlm, "find_spec", lambda name: SimpleNamespace(origin=str(libraries.parent / "__init__.py")))
    registered = []
    monkeypatch.setattr(vlm.os, "add_dll_directory", lambda uri: SimpleNamespace(close=lambda: registered.append(uri)),
                        raising=False)
    monkeypatch.setattr(vlm, "atexit", SimpleNamespace(register=lambda close: close()))
    monkeypatch.setenv("CUDA_PATH", "toolkit")
    monkeypatch.setenv("PATH", "baseline")

    with pytest.raises(RuntimeError, match="lacks CUDA DLLs"):
        vlm._configure_cuda_libraries()
    for name in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"):
        (libraries / name).touch()
    vlm._configure_cuda_libraries()

    assert os.environ["PATH"].split(os.pathsep) == [str(libraries), "baseline"]
    assert "CUDA_PATH" not in os.environ
    assert registered == [str(libraries)]


def test_cuda_vlm_reuses_a_local_worker(tmp_path, monkeypatch):
    requests = StringIO()
    responses = StringIO('{"summary": "First description"}\n{"summary": "Second description"}\n')
    launches = []
    process = SimpleNamespace(stdin=requests, stdout=responses, wait=lambda timeout: 0, poll=lambda: None)

    def spawn(command, **options):
        launches.append(command)
        return process

    monkeypatch.setattr(vlm.subprocess, "Popen", spawn)
    worker = vlm.LiveSceneVLM(tmp_path, device="cuda")
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    assert not worker.loaded
    assert worker.describe(image) == "First description"
    assert worker.loaded
    assert worker.describe(image) == "Second description"
    assert len(launches) == 1 and launches[0][-1] == str(tmp_path)
    assert requests.getvalue().count("data:image/jpeg;base64,") == 2
    worker._close_worker()
    assert not worker.loaded
    assert requests.closed


def test_setup_stops_before_download_if_runtime_install_fails(tmp_path, monkeypatch):
    marker = tmp_path / ".live-vlm"
    monkeypatch.setattr(setup_vlm, "VLM_ENABLED_FILE", marker)

    def failed_install(command, check):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(setup_vlm.subprocess, "run", failed_install)
    monkeypatch.setattr(setup_vlm, "download_vlm", lambda: pytest.fail("unexpected model download"))
    with pytest.raises(subprocess.CalledProcessError):
        setup_vlm.install()

    assert not marker.exists()


def test_live_scene_descriptions_skip_replays_and_discard_results_after_disconnect(tmp_path, monkeypatch):
    marker = tmp_path / ".live-vlm"
    monkeypatch.setattr(pipeline, "VLM_ENABLED_FILE", marker)
    assert pipeline.VisionPipeline(calibration_path=tmp_path / "camera.json")._scene_model is None
    marker.touch()
    finished = threading.Event()
    calls = []

    class TestWorker:
        def describe(self, frame):
            calls.append(frame)
            assert finished.wait(5)
            return "A red square."

    monkeypatch.setattr(pipeline, "LiveSceneVLM", TestWorker)
    capture = pipeline.VisionPipeline(calibration_path=tmp_path / "camera.json")
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    async def run():
        observation = SimpleNamespace(source="replay", session_id="replay", camera_id="test",
                                      captured_at=1000.0, received_at=20.0)
        capture._schedule_scene_description(frame, observation)
        assert capture._scene_task is None

        observation.source = "camera"
        observation.session_id = "first-camera-session"
        capture._status("streaming")
        capture._schedule_scene_description(frame, observation)
        first_task = capture._scene_task
        capture._schedule_scene_description(frame, observation)
        assert capture._scene_task is first_task
        capture._status("disconnected")
        finished.set()
        await first_task
        assert capture.last_vlm_analysis is None

        observation.session_id = "second-camera-session"
        capture._status("streaming")
        capture._schedule_scene_description(frame, observation)
        await capture._scene_task
        assert capture.last_vlm_analysis == {
            "summary": "A red square.", "camera_id": "test", "captured_at": 1000.0,
        }
        capture._status("stopped")
        assert capture.last_vlm_analysis is None

    asyncio.run(run())
    assert len(calls) == 2
