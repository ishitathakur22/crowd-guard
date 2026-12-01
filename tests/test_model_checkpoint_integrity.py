from hashlib import sha256
from io import BytesIO
import sys
from types import SimpleNamespace

import pytest

import download_models
from backend.model_checkpoints import YOLO_RELEASE_URL


def test_setup_reuses_and_verifies_cached_weights(tmp_path, monkeypatch):
    path = tmp_path / "yolov8n.pt"
    path.write_bytes(b"verified fixture")

    def unexpected_download(*args, **kwargs):
        pytest.fail("Opened a connection for an existing checkpoint")

    monkeypatch.setattr(download_models, "urlopen", unexpected_download)
    download_models.download_checkpoint(path, sha256(b"verified fixture").hexdigest())
    with pytest.raises(ValueError, match="published SHA-256"):
        download_models.download_checkpoint(path, sha256(b"different fixture").hexdigest())
    assert path.read_bytes() == b"verified fixture"


@pytest.mark.parametrize("verified", [True, False])
def test_setup_publishes_only_verified_downloads(tmp_path, monkeypatch, verified):
    path = tmp_path / "yolov8s.pt"
    payload = b"verified fixture"
    expected = sha256(payload if verified else b"wrong fixture").hexdigest()

    def fixture_response(url, *, timeout):
        assert url == f"{YOLO_RELEASE_URL}/yolov8s.pt"
        assert timeout > 0
        return BytesIO(payload)

    monkeypatch.setattr(download_models, "urlopen", fixture_response)
    if verified:
        download_models.download_checkpoint(path, expected)
        assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == payload
    else:
        with pytest.raises(ValueError, match="published SHA-256"):
            download_models.download_checkpoint(path, expected)
        assert not list(tmp_path.iterdir())


def test_runtime_rejects_mismatched_default_weights_before_loading(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from backend.vision import models

    def unexpected_load(*args):
        pytest.fail("Attempted to deserialize a mismatched default checkpoint")

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=unexpected_load))
    monkeypatch.setattr(models.model_manager, "_models", {})
    monkeypatch.setattr(models, "WEIGHTS_DIR", tmp_path)
    path = tmp_path / "yolov8n.pt"
    path.write_bytes(b"unverified fixture")
    worker = models.YOLOWorker(str(path), "checkpoint_test", device="cpu")

    assert worker.load() is False
    assert worker.load_error == "Could not verify the default model checkpoint yolov8n.pt"
