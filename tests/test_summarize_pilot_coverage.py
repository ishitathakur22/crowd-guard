from hashlib import sha256
import json

import pytest

from scripts import summarize_pilot_coverage as coverage


def camera(camera_id, status, owned_cells=None):
    return {"camera_id": camera_id, "status": status, "owned_cells": owned_cells}


def snapshot(elapsed, status="fresh", footprint="a" * 64, cameras=()):
    return {
        "elapsed_sec": elapsed,
        "recorded_at_unix_sec": 1_780_000_000 + elapsed,
        "observation": {
            "status": status,
            "covered_cells": 5 if footprint else None,
            "coverage_sha256": footprint,
            "cameras": list(cameras),
        },
    }


def test_coverage_and_per_camera_changes_exclude_recording_gaps():
    north_fresh = camera("north", "fresh", 4)
    north_stale = camera("north", "stale")
    south_fresh = camera("south", "fresh", 1)
    south_stale = camera("south", "stale")
    south_down = camera("south", "unavailable")
    events = [
        snapshot(0.5, cameras=(north_fresh, south_fresh)),
        snapshot(1.5, footprint="b" * 64, cameras=(north_stale, camera("south", "fresh", 5))),
        snapshot(2.5, "stale", None, (north_stale, south_stale)),
        snapshot(7.5, "unavailable", None, (south_down,)),
        snapshot(8.0, "unavailable", None, (south_down,)),
        snapshot(8.5, cameras=(north_fresh, south_fresh)),
        snapshot(9.5, cameras=(north_fresh, south_fresh)),
    ]
    report = coverage.summarize_coverage(events, max_gap=1)

    assert report["status"] == "summarized"
    assert report["first_elapsed_sec"] == 0.5 and report["last_elapsed_sec"] == 9.5
    assert report["span_sec"] == 9
    assert report["attributed_sec"] == 4
    assert report["unobserved_sec"] == 5
    assert report["status_seconds"] == {"fresh": 3, "unavailable": 1}
    assert report["snapshots_by_status"] == {"fresh": 4, "stale": 1, "unavailable": 2}
    assert report["unobserved_intervals"] == [{"from_elapsed_sec": 2.5, "to_elapsed_sec": 7.5,
                                              "reason": "snapshot_gap"}]
    first, _, across_gap, _ = report["changes"]
    assert first["elapsed_sec"] == 1.5 and first["interval_attributed"]
    assert first["from"]["covered_cells"] == first["to"]["covered_cells"] == 5
    assert first["from"]["coverage_sha256"] != first["to"]["coverage_sha256"]
    assert across_gap["to"]["status"] == "unavailable" and across_gap["interval_attributed"] is False

    north, south = report["cameras"]["north"], report["cameras"]["south"]
    assert north["status_seconds"] == {"fresh": 2, "stale": 1}
    assert north["unobserved_sec"] == 6
    assert [row["reason"] for row in north["unobserved_intervals"]] == [
        "snapshot_gap", "camera_missing", "camera_missing",
    ]
    assert south["changes"][0]["to"]["owned_cells"] == 5
    assert south["attributed_sec"] == report["attributed_sec"]


@pytest.mark.parametrize("timestamps,span", [([], 0), ([2], 0), ([2, 6], 4)])
def test_empty_or_unspanned_log_has_insufficient_data(timestamps, span):
    report = coverage.summarize_coverage([snapshot(stamp) for stamp in timestamps], max_gap=1)
    assert report["status"] == "insufficient_data"
    assert report["span_sec"] == report["unobserved_sec"] == span
    assert report["attributed_sec"] == 0 and report["status_seconds"] == {}


def test_elapsed_time_handles_wall_clock_change_and_checks_snapshot_order():
    first, second = snapshot(1), snapshot(1.25, "uncalibrated", None)
    second["recorded_at_unix_sec"] = first["recorded_at_unix_sec"] - 10
    report = coverage.summarize_coverage([first, second], max_gap=0.25)
    assert report["status_seconds"] == {"fresh": 0.25}
    assert report["changes"][0]["to"]["status"] == "uncalibrated"
    with pytest.raises(ValueError, match="Elapsed timestamps must increase"):
        coverage.summarize_coverage([second, first], max_gap=1)


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), True])
def test_invalid_gap_is_rejected(limit):
    with pytest.raises(ValueError, match="maximum snapshot gap"):
        coverage.summarize_coverage([], max_gap=limit)


def test_cli_preserves_existing_reports_and_validates_camera_rows(tmp_path, monkeypatch, capsys):
    source = tmp_path / "events.jsonl"
    source.write_bytes((json.dumps(snapshot(1, cameras=(camera("north", "fresh", 0),))) + "\r\n").encode())
    report = tmp_path / "coverage.json"
    monkeypatch.setattr("sys.argv", ["summarize_pilot_coverage.py", "--events", str(source),
                                     "--max-gap-sec", "2", "--out", str(report)])
    coverage.main()
    saved = report.read_bytes()
    assert json.loads(saved)["inputs_sha256"] == {"events": sha256(source.read_bytes()).hexdigest()}

    with pytest.raises(SystemExit) as existing:
        coverage.main()
    assert existing.value.code == 2 and report.read_bytes() == saved

    event = snapshot(1, cameras=(camera("north", "fresh", 0), camera("north", "stale")))
    source.write_text(json.dumps(event) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as malformed:
        coverage.main()
    assert malformed.value.code == 2 and report.read_bytes() == saved
    assert "distinct camera IDs" in capsys.readouterr().err
