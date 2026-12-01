from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import pytest

from scripts import edge_release


@pytest.fixture
def local_release(tmp_path, monkeypatch):
    config_root = tmp_path / "configs"
    model_root = tmp_path / "models"
    config_root.mkdir()
    model_root.mkdir()
    (config_root / "venue.json").write_bytes(b'{"source": "rtsp://not-a-real-host", "secret": "test-secret"}')
    (model_root / "person.pt").write_bytes(b"fixture checkpoint")
    monkeypatch.setattr(edge_release, "git_info", lambda: {"revision": "b" * 40, "worktree_clean": True})
    monkeypatch.setattr(edge_release, "runtime_versions", lambda: {
        "interpreter": {"version": "3.13.14", "system": "Windows"},
        "dependencies": {"fastapi": "0.165.0", "torch": "2.11.0+cu128", "llama-cpp-python": None},
    })
    return config_root, ["venue=venue.json"], model_root, ["person=person.pt"]


def test_release_records_fingerprints_without_values_filenames_or_absolute_paths(local_release):
    saved = edge_release.capture_release(*local_release)
    config_root, _, model_root, _ = local_release
    model = (model_root / "person.pt").read_bytes()
    assert saved["models"]["person"] == {"size_bytes": len(model), "sha256": sha256(model).hexdigest()}
    assert saved["code"] == {"revision": "b" * 40, "worktree_clean": True}
    assert saved["runtime"]["dependencies"]["torch"] == "2.11.0+cu128"
    serialized = json.dumps(saved)
    for removed in ("venue.json", "person.pt", "rtsp://", "test-secret", str(config_root), "fixture checkpoint"):
        assert removed not in serialized
    assert edge_release.verify_release(saved, edge_release.capture_release(*local_release)) == {
        "status": "match", "differences": [],
    }


def test_verification_compares_code_runtime_missing_and_changed_files(local_release):
    saved = edge_release.capture_release(*local_release)
    config_root, configs, model_root, models = local_release
    (model_root / "person.pt").write_bytes(b"changed checkpoint")
    actual = edge_release.capture_release(config_root, configs, model_root, models + ["secondary=absent.pt"],
                                          allow_missing=True)
    actual["configs"]["venue"] = None
    actual["code"]["revision"] = "c" * 40
    actual["runtime"]["dependencies"]["torch"] = "2.11.0+cpu"
    result = edge_release.verify_release(saved, actual)
    assert result["status"] == "mismatch"
    assert {item["field"]: item["reason"] for item in result["differences"]} == {
        "code.revision": "changed",
        "runtime.dependencies.torch": "changed",
        "configs.venue": "file missing",
        "models.person": "changed",
        "models.secondary": "unexpected entry",
    }


def test_same_dirty_revision_cannot_verify(local_release):
    saved = edge_release.capture_release(*local_release)
    saved["code"]["worktree_clean"] = False
    assert edge_release.verify_release(saved, saved) == {"status": "mismatch", "differences": [
        {"field": "code.worktree_clean", "reason": "release or restore has local changes"},
    ]}


def test_fingerprint_checks_the_open_file_before_reading(tmp_path, monkeypatch):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"fixture")
    listed = path.stat()
    actual = SimpleNamespace(**{field: getattr(listed, field) for field in (
        "st_dev", "st_mode", "st_size", "st_mtime_ns",
    )}, st_ino=listed.st_ino + 1)
    monkeypatch.setattr(edge_release, "fstat", lambda _: actual)

    def unexpected_read(*args):
        pytest.fail("Started hashing a file whose identity changed")

    monkeypatch.setattr(edge_release, "file_digest", unexpected_read)
    with pytest.raises(ValueError, match="file changed before hashing"):
        edge_release.fingerprint(path)


@pytest.mark.parametrize("specs,message", [
    (["foo=/var/venue.json"], "local path relative"),
    ([r"foo=C:\pilot\venue.json"], "local path relative"),
    (["foo=rtsp://device/calibration"], "local path relative"),
    (["foo=../venue.json"], "outside its declared root"),
    (["foo=missing.json"], "Input file foo is missing"),
    (["foo=venue.json", "foo=venue.json"], "Duplicate input label"),
])
def test_local_artifact_specs_reject_wrong_paths_and_labels(local_release, specs, message):
    config_root, _, _, _ = local_release
    with pytest.raises(ValueError, match=message):
        edge_release.collect_files(config_root, specs, allow_missing=False)


def test_cli_output_is_exclusive_and_verification_exit_codes(local_release, tmp_path, monkeypatch, capsys):
    config_root, configs, model_root, models = local_release
    output = tmp_path / "release.json"
    args = ["--config-root", str(config_root), "--model-root", str(model_root),
            "--config", configs[0], "--model", models[0]]
    capture = ["edge_release.py", "capture", "--out", str(output), *args]
    monkeypatch.setattr(sys, "argv", capture)
    edge_release.main()
    saved = output.read_bytes()
    with pytest.raises(SystemExit) as exc:
        edge_release.main()
    assert exc.value.code == 2 and output.read_bytes() == saved
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["edge_release.py", "verify", "--manifest", str(output), *args])
    with pytest.raises(SystemExit) as exc:
        edge_release.main()
    assert exc.value.code == 0 and json.loads(capsys.readouterr().out)["status"] == "match"

    monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], "person=missing.pt"])
    with pytest.raises(SystemExit) as exc:
        edge_release.main()
    assert exc.value.code == 1 and json.loads(capsys.readouterr().out)["differences"] == [
        {"field": "models.person", "reason": "file missing"},
    ]


def test_malformed_manifest_is_rejected(local_release):
    saved = edge_release.capture_release(*local_release)
    saved["configs"]["venue"]["sha256"] = "unknown"
    with pytest.raises(ValueError, match="invalid configs fingerprints"):
        edge_release.verify_release(saved, edge_release.capture_release(*local_release))
