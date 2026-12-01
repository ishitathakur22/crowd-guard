import json
from pathlib import Path

import pytest

from scripts.check_pilot_retention import check_retention, main, timestamp


REVIEW_TIME = "2026-12-01T12:00:00Z"


def artifact(path, started="2026-11-21T12:00:00Z", category="observations"):
    return {"category": category, "path": path, "retention_started_at": started}


def manifest(*artifacts, rules=None):
    return {"format_version": 1, "retention_days": {"observations": 10} if rules is None else rules,
            "artifacts": list(artifacts)}


def review(root, data, days=7):
    return check_retention(root, data, as_of=timestamp(REVIEW_TIME, "review time"), due_within_days=days)


def test_retention_uses_explicit_starts_and_reads_only_artifact_metadata(tmp_path, monkeypatch):
    for name in ("recording.mp4", "due.jsonl", "retained.jsonl"):
        (tmp_path / name).write_text("private fixture data", encoding="utf-8")
    read = Path.open

    def reject_artifact_read(path, *args, **kwargs):
        if path.parent == tmp_path:
            pytest.fail("checking retention opened an artifact")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_artifact_read)
    result = review(tmp_path, manifest(
        artifact("recording.mp4", "2026-11-21T17:30:00+05:30", "footage"),
        artifact("due.jsonl", "2026-11-28T12:00:00Z"),
        artifact("retained.jsonl", "2026-11-28T12:00:01Z"),
        artifact("still-missing.jsonl", "2026-11-21T12:00:00Z"),
        rules={"footage": 10, "observations": 10, "staff_notes": 21},
    ))

    assert result["status"] == "review_needed"
    assert result["as_of_utc"] == REVIEW_TIME
    assert result["totals"] == {"retained": 1, "due_soon": 1, "expired": 1, "missing": 1}
    assert result["unlisted_categories"] == ["staff_notes"]
    assert result["categories"]["footage"] == {
        "retention_days": 10, "retained": 0, "due_soon": 0, "expired": 1, "missing": 0,
    }
    assert result["artifacts"] == [
        {"manifest_position": 1, "category": "footage", "expires_at": REVIEW_TIME, "status": "expired"},
        {"manifest_position": 2, "category": "observations", "expires_at": "2026-12-08T12:00:00Z", "status": "due_soon"},
        {"manifest_position": 3, "category": "observations", "expires_at": "2026-12-08T12:00:01Z", "status": "retained"},
        {"manifest_position": 4, "category": "observations", "expires_at": REVIEW_TIME, "status": "missing"},
    ]
    serialized = json.dumps(result)
    assert str(tmp_path) not in serialized
    assert not any(value in serialized for value in ("recording.mp4", "retained.jsonl", "private fixture data"))


def test_valid_current_inventory_has_clear_status(tmp_path):
    folder = tmp_path / "capture"
    folder.mkdir()
    (folder / "fixture.jsonl").touch()
    result = review(tmp_path, manifest(artifact(r"capture\fixture.jsonl", "2026-11-22T12:00:00Z")), days=0)
    assert result["status"] == "clear"
    assert result["totals"]["retained"] == 1
    assert result["unlisted_categories"] == []


@pytest.mark.parametrize("path", ["../external.jsonl", "/absolute.jsonl", r"C:\absolute.jsonl",
                                  r"\\example\share\absolute.jsonl", ".", "file.txt:alternate"])
def test_artifact_paths_are_relative_to_declared_root(tmp_path, path):
    with pytest.raises(ValueError, match="relative to the approved root"):
        review(tmp_path, manifest(artifact(path)))


def test_rejects_an_artifact_that_resolves_outside_the_approved_root(tmp_path, monkeypatch):
    inventory = tmp_path / "inventory"
    inventory.mkdir()
    other = tmp_path / "other.jsonl"
    other.touch()
    link = inventory.resolve() / "link.jsonl"
    resolve = Path.resolve

    def resolve_link(path, *args, **kwargs):
        return other if path == link else resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_link)
    with pytest.raises(ValueError, match="outside the approved root"):
        review(inventory, manifest(artifact("link.jsonl")))


@pytest.mark.parametrize(("data", "message"), [
    (manifest(artifact("same"), artifact("./same")), "repeats an earlier path"),
    (manifest(artifact("data", "2026-11-21T12:00:00")), "with a UTC offset"),
    (manifest(artifact("data", category="unknown")), "category with a retention rule"),
    (manifest(rules={"observations": True}), "nonnegative whole retention days"),
])
def test_manifest_validation(tmp_path, data, message):
    with pytest.raises(ValueError, match=message):
        review(tmp_path, data)


def test_cli_writes_review_items_and_preserves_existing_reports(tmp_path, monkeypatch, capsys):
    inventory = tmp_path / "inventory"
    inventory.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest(artifact("unlisted-file.jsonl"))), encoding="utf-8")
    output = tmp_path / "report.json"
    args = ["check_pilot_retention.py", "--root", str(inventory), "--manifest", str(manifest_path),
            "--as-of", REVIEW_TIME, "--out", str(output)]
    monkeypatch.setattr("sys.argv", args)

    with pytest.raises(SystemExit) as review_exit:
        main()
    assert review_exit.value.code == 1
    original = output.read_text(encoding="utf-8")
    assert json.loads(original)["totals"]["missing"] == 1
    assert len(json.loads(original)["inputs_sha256"]["manifest"]) == 64
    assert "unlisted-file.jsonl" not in original

    with pytest.raises(SystemExit) as output_exit:
        main()
    assert output_exit.value.code == 2
    assert output.read_text(encoding="utf-8") == original
    assert str(output) not in capsys.readouterr().err
