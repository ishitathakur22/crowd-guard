from hashlib import sha256
import json

import pytest

from scripts.record_pilot_events import extract_pilot_state
from scripts.review_pilot_events import main, review_headcounts


def event(stamp, count, *, captured_at=None, coverage=None, status="fresh"):
    if coverage is None:
        coverage = [[True, False]]
    captured = stamp - 0.25 if captured_at is None else captured_at
    state = extract_pilot_state({"type": "state_update", "state": {"observation": {
        "shadow_mode": True,
        "status": status,
        "source": "camera",
        "coverage": coverage if status == "fresh" else None,
        "observed_count": count,
        "captured_at": captured,
        "age_sec": stamp - captured,
    }}})
    return {"recorded_at_unix_sec": stamp, **state}


def staff(stamp, count, snapshot):
    return {"observed_at_unix_sec": stamp, "people": count,
            "coverage_sha256": snapshot["observation"]["coverage_sha256"]}


def test_matches_fresh_counts_and_reports_signed_error_and_reused_capture():
    events = [event(100, 0), event(102, 7), event(104, 2)]
    staff_rows = [staff(104.25, 5, events[2]), staff(99.75, 0, events[0]),
                  staff(102, 5, events[1]), staff(100, 0, events[0])]
    report = review_headcounts(events, staff_rows, tolerance=0.5, max_age=0.25)
    assert report["status"] == "compared"
    assert report["paired_samples"] == 4
    assert report["distinct_capture_timestamps"] == 3
    assert report["mean_absolute_error_people"] == 1.25
    assert report["mean_signed_error_people"] == -0.25
    assert [(row["observed_at_unix_sec"], row["count_error_people"]) for row in report["samples"]] == [
        (99.75, 0), (100, 0), (102, 2), (104.25, -3),
    ]
    assert report["unmatched_by_reason"] == {}


def test_no_substitution_for_stale_or_differently_covered_nearest_snapshot():
    old = event(100, 0)
    stale = event(100.5, None, status="stale")
    shifted = event(102, 4, coverage=[[False, True]])
    rows = [staff(100.5, 0, old), staff(102, 4, old), staff(104, 1, old)]
    report = review_headcounts([old, stale, shifted], rows, tolerance=0.75, max_age=1)
    assert report["status"] == "insufficient_data"
    assert report["unmatched_by_reason"] == {
        "snapshot_not_fresh": 1, "coverage_mismatch": 1, "no_snapshot_within_tolerance": 1,
    }
    assert report["paired_samples"] == 0
    assert report["mean_absolute_error_people"] is report["mean_signed_error_people"] is None
    assert "observed_people" not in report["samples"][0]
    assert shifted["observation"]["covered_cells"] == old["observation"]["covered_cells"]


@pytest.mark.parametrize(("changes", "reason"), [
    ({"source": "replay", "captured_at": 2.5}, "not_live_camera"),
    ({"coverage_sha256": None}, "missing_coverage"),
    ({"observed_count": None}, "missing_observation_metadata"),
    ({"age_sec": 1.25}, "snapshot_too_old"),
    ({"captured_at": 99.25, "age_sec": 0.75}, "capture_outside_tolerance"),
])
def test_fresh_label_alone_is_not_adequate_evidence(changes, reason):
    snapshot = event(100, 4)
    reference = staff(100, 4, snapshot)
    snapshot["observation"].update(changes)
    report = review_headcounts([snapshot], [reference], tolerance=0.5, max_age=1)
    assert report["samples"][0]["reason"] == reason
    if reason == "not_live_camera":
        assert report["samples"][0]["captured_at_unix_sec"] is None
    assert report["paired_samples"] == 0


def test_empty_inputs_and_duplicate_timestamps():
    snapshot = event(100, 0)
    reference = staff(100, 0, snapshot)
    assert review_headcounts([], [reference], tolerance=1, max_age=1)["paired_samples"] == 0
    assert review_headcounts([], [], tolerance=1, max_age=1)["status"] == "insufficient_data"
    with pytest.raises(ValueError, match="Staff counts must have distinct timestamps"):
        review_headcounts([snapshot], [reference, reference], tolerance=1, max_age=1)
    with pytest.raises(ValueError, match="Pilot event timestamps must increase"):
        review_headcounts([snapshot, snapshot], [reference], tolerance=1, max_age=1)


def test_cli_hashes_inputs_and_keeps_previous_report(tmp_path, monkeypatch, capsys):
    snapshot = event(100, 2)
    events = tmp_path / "events.jsonl"
    references = tmp_path / "staff.jsonl"
    output = tmp_path / "review.json"
    events.write_bytes((json.dumps(snapshot) + "\r\n").encode("utf-8"))
    references.write_text(json.dumps(staff(100, 2, snapshot)) + "\n", encoding="utf-8-sig")
    monkeypatch.setattr("sys.argv", ["review_pilot_events.py", "--events", str(events), "--staff", str(references),
                                     "--tolerance-sec", "0.5", "--max-frame-age-sec", "1", "--out", str(output)])
    main()
    saved = output.read_bytes()
    assert json.loads(saved)["inputs_sha256"] == {
        "events": sha256(events.read_bytes()).hexdigest(), "staff": sha256(references.read_bytes()).hexdigest(),
    }
    with pytest.raises(SystemExit) as exists:
        main()
    assert exists.value.code == 2
    assert output.read_bytes() == saved

    references.write_text(json.dumps({**staff(100, 2, snapshot), "people": True}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as malformed:
        main()
    assert malformed.value.code == 2
    assert "staff.jsonl line 1" in capsys.readouterr().err
