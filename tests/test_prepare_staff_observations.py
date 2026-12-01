from hashlib import sha256
import json

import pytest

from scripts.prepare_staff_observations import convert_observations, main, read_coverage_hash
from scripts.review_pilot_advisories import validate_staff_window
from scripts.review_pilot_events import read_jsonl, validate_staff


FINGERPRINT = sha256(b"[[true,false]]").hexdigest()
ADVISORY_HEADER = "warning_id,start,end,outcome,congestion_at\n"


@pytest.fixture
def footprint(tmp_path):
    path = tmp_path / "staff-coverage.json"
    path.write_text(json.dumps({"format_version": 1, "coverage": [[True, False]],
                                "coverage_sha256": FINGERPRINT}), encoding="utf-8")
    return path


def run_intake(monkeypatch, mode, csv_path, footprint, output):
    monkeypatch.setattr("sys.argv", ["prepare_staff_observations.py", mode, "--csv", str(csv_path),
                                     "--footprint", str(footprint), "--out", str(output)])
    main()


def test_intake_writes_timezone_normalized_headcounts_for_review(tmp_path, monkeypatch, footprint):
    counts = tmp_path / "staff-headcounts.csv"
    counts.write_text("observed_at,people\r\n1970-01-01T05:30:00.5+05:30,0\r\n1970-01-01T00:00:02Z,14\r\n",
                      encoding="utf-8-sig", newline="")
    output = tmp_path / "staff-headcounts.jsonl"

    run_intake(monkeypatch, "headcounts", counts, footprint, output)

    rows, _ = read_jsonl(output, validate_staff)
    assert rows == [{"observed_at_unix_sec": stamp, "people": people, "coverage_sha256": FINGERPRINT}
                    for stamp, people in ((0.5, 0), (2.0, 14))]

    before = output.read_bytes()
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert output.read_bytes() == before


def test_intake_writes_explicit_clear_and_congestion_windows(tmp_path, monkeypatch, footprint):
    advisory = tmp_path / "staff-congestion.csv"
    advisory.write_text(ADVISORY_HEADER
                        + "pileup_0_0,1970-01-01T00:00:00Z,1970-01-01T00:00:05Z,clear,\n"
                        + "pileup_0_0,1970-01-01T05:30:05+05:30,1970-01-01T05:30:10+05:30,"
                        "congestion,1970-01-01T05:30:08+05:30\n", encoding="utf-8")
    output = tmp_path / "staff-congestion.jsonl"

    run_intake(monkeypatch, "advisories", advisory, footprint, output)

    rows, _ = read_jsonl(output, validate_staff_window)
    assert rows == [{"warning_id": "pileup_0_0", "coverage_sha256": FINGERPRINT, "start_unix_sec": start,
                     "end_unix_sec": end, "congestion_at_unix_sec": onset}
                    for start, end, onset in ((0.0, 5.0, None), (5.0, 10.0, 8.0))]


@pytest.mark.parametrize(("record", "reason"), [
    ("1970-01-01T00:00:02Z,", "people must be a nonnegative whole number"),
    ("1970-01-01T00:00:02,3", "observed_at must be an ISO date and time with a UTC offset"),
    ("1970-01-01T00:00:02Z,3,extra", "Expected one value per column"),
    ("1970-01-01T00:00:02Z,3\n1970-01-01T05:30:02+05:30,4", "Staff counts must have distinct timestamps"),
])
def test_headcount_intake_rejects_invalid_observations(tmp_path, record, reason):
    counts = tmp_path / "counts.csv"
    counts.write_text(f"observed_at,people\n{record}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        convert_observations(counts, FINGERPRINT, "headcounts")


@pytest.mark.parametrize(("outcome", "reason"), [
    (",", "Use clear with an empty congestion_at"),
    ("congestion,", "Use clear with an empty congestion_at"),
    ("clear,1970-01-01T00:00:01Z", "Use clear with an empty congestion_at"),
    ("congestion,1970-01-01T00:00:05Z", "congestion onset must be inside its watched window"),
    ("clear,\npileup_0_0,1970-01-01T00:00:04Z,1970-01-01T00:00:07Z,clear,", "must not overlap"),
])
def test_advisory_intake_rejects_ambiguous_evidence(tmp_path, outcome, reason):
    windows = tmp_path / "windows.csv"
    windows.write_text(ADVISORY_HEADER + f"pileup_0_0,1970-01-01T00:00:00Z,1970-01-01T00:00:05Z,{outcome}\n",
                       encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        convert_observations(windows, FINGERPRINT, "advisories")


def test_preparation_requires_the_footprint_hash_to_match_the_mask(footprint):
    altered = json.loads(footprint.read_text(encoding="utf-8"))
    altered["coverage"] = [[False, True]]
    footprint.write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(ValueError, match="match its coverage_sha256"):
        read_coverage_hash(footprint)


def test_prepare_validates_all_rows_before_creating_output(tmp_path, monkeypatch, footprint):
    counts = tmp_path / "staff-headcounts.csv"
    counts.write_text("observed_at,people\n1970-01-01T00:00:01Z,3\n1970-01-01T00:00:02Z,\n", encoding="utf-8")
    output = tmp_path / "staff-headcounts.jsonl"
    with pytest.raises(SystemExit) as error:
        run_intake(monkeypatch, "headcounts", counts, footprint, output)
    assert error.value.code == 2
    assert not output.exists()
