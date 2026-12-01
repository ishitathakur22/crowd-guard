from hashlib import sha256
import json

import pytest

from scripts.record_pilot_events import extract_pilot_state
from scripts.review_pilot_advisories import main, review_advisories, validate_staff_window


WARNING_ID = "pileup_1_0"


def event(stamp, *, warning=False, coverage=None, status="fresh", source="camera",
          forecast="observed", warning_source="observed", current_breach=False):
    state = extract_pilot_state({"type": "state_update", "state": {
        "observation": {"shadow_mode": True, "status": status, "source": source,
                        "coverage": [[True, True, False]] if coverage is None else coverage},
        "forecast_source": forecast,
        "predictions": [{}] if forecast else [],
        "forecast_warnings": [{"warning_id": WARNING_ID, "source": warning_source,
                               "current_breach": current_breach, "eta_sec": 5}] if warning else [],
    }})
    return {"recorded_at_unix_sec": stamp, **state}


def staff(snapshot, start, end, onset=None):
    return {"warning_id": WARNING_ID, "coverage_sha256": snapshot["observation"]["coverage_sha256"],
            "start_unix_sec": start, "end_unix_sec": end, "congestion_at_unix_sec": onset}


def test_deduplicates_warning_snapshots_and_uses_each_independent_onset_once():
    initial = event(100)
    events = [initial, event(101, warning=True), event(102, warning=True), event(103), event(104, warning=True),
              event(105, warning=True, current_breach=True)]
    report = review_advisories(events, [staff(initial, 99, 106, 105)], horizon=10, max_gap=2)

    assert report["status"] == "compared"
    assert report["outcomes"] == {"confirmed_onset": 1, "repeat_for_onset": 1}
    assert report["lead_time_at_first_seen_sec"] == {"min": 4, "median": 4, "max": 4}
    matched, repeated = report["episodes"]
    assert matched["first_seen_unix_sec"] == 101 and matched["snapshots"] == 2
    assert matched["congestion_at_unix_sec"] == repeated["congestion_at_unix_sec"] == 105
    assert repeated["snapshots"] == 1


@pytest.mark.parametrize(("staff_watching", "expected", "reason"), [
    ([(100, 106, None), (106, 111, None)], "verified_clear_in_window", None),
    ([(100, 106, None), (107, 112, None)], "unverified", "incomplete_staff_window"),
    ([(100, 112, 111)], "verified_clear_in_window", None),
    ([(99, 112, 100)], "unverified", "congestion_already_observed"),
    ([], "unverified", "no_matching_staff_window"),
])
def test_clear_outcome_requires_staff_to_watch_the_entire_lookahead(staff_watching, expected, reason):
    initial = event(100)
    report = review_advisories([initial, event(101, warning=True)],
                               [staff(initial, *window) for window in staff_watching], horizon=10, max_gap=2)
    assert report["outcomes"] == {expected: 1}
    assert report["episodes"][0].get("reason") == reason
    assert report["lead_time_at_first_seen_sec"] is None


def test_missing_snapshots_and_ineligible_sources_do_not_create_a_known_warning_appearance():
    initial = event(100)
    events = [event(99, warning=True), initial, event(105, warning=True),
              event(106, warning=True, status="stale"), event(107, warning=True),
              event(108, warning=True, source="replay"), event(109, warning=True),
              event(110, warning=True, forecast="simulation"), event(111, warning=True),
              event(112, warning=True, warning_source="mixed"), event(113, warning=True)]
    report = review_advisories(events, [staff(initial, 90, 130)], horizon=5, max_gap=2)

    assert report["status"] == "insufficient_data"
    assert report["outcomes"] == {"unverified": 6}
    assert all(row["reason"] == "warning_appearance_unknown" for row in report["episodes"])


def test_coverage_must_match_both_previous_snapshot_and_staff_window():
    original = event(100)
    moved = [[False, True, True]]
    events = [original, event(101, warning=True, coverage=moved), event(102, coverage=moved),
              event(103, warning=True, coverage=moved, forecast="mixed")]
    report = review_advisories(events, [staff(original, 90, 130)], horizon=5, max_gap=2)
    assert [row["reason"] for row in report["episodes"]] == ["warning_appearance_unknown", "no_matching_staff_window"]


def test_rejects_invalid_review_windows_and_timestamps():
    first = event(100)
    with pytest.raises(ValueError, match="must not overlap"):
        review_advisories([first], [staff(first, 100, 110), staff(first, 105, 120)], horizon=5, max_gap=2)
    with pytest.raises(ValueError, match="timestamps must increase"):
        review_advisories([first, first], [], horizon=5, max_gap=2)
    with pytest.raises(ValueError, match="finite and positive"):
        review_advisories([first], [], horizon=5, max_gap=0)
    with pytest.raises(ValueError, match="onset must be inside"):
        validate_staff_window(staff(first, 100, 110, 110))
    row = staff(first, 100, 110)
    del row["congestion_at_unix_sec"]
    with pytest.raises(ValueError, match="explicit congestion time or null"):
        validate_staff_window(row)


def test_cli_hashes_inputs_and_keeps_an_existing_report(tmp_path, monkeypatch):
    first = event(100)
    events = tmp_path / "events.jsonl"
    notes = tmp_path / "staff.jsonl"
    output = tmp_path / "advisory.json"
    events.write_text("\n".join(map(json.dumps, [first, event(101, warning=True)])), encoding="utf-8-sig")
    notes.write_text(json.dumps(staff(first, 100, 106, 104)), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["review_pilot_advisories.py", "--events", str(events), "--staff", str(notes),
                                     "--horizon-sec", "5", "--max-event-gap-sec", "2", "--out", str(output)])
    main()
    saved = output.read_bytes()
    report = json.loads(saved)
    assert report["outcomes"] == {"confirmed_onset": 1}
    assert report["inputs_sha256"] == {"events": sha256(events.read_bytes()).hexdigest(),
                                       "staff": sha256(notes.read_bytes()).hexdigest()}
    with pytest.raises(SystemExit) as exists:
        main()
    assert exists.value.code == 2
    assert output.read_bytes() == saved
