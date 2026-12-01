"""Compare shadow-pilot warnings with independently watched congestion windows."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import median

if __package__:
    from .review_pilot_events import nonnegative_number, read_jsonl, valid_coverage, validate_event
else:
    from review_pilot_events import nonnegative_number, read_jsonl, valid_coverage, validate_event


@dataclass(frozen=True)
class StaffWindow:
    start_unix_sec: float
    end_unix_sec: float
    congestion_at_unix_sec: float | None


@dataclass
class WarningEpisode:
    warning_id: str
    coverage_sha256: str
    first_seen_unix_sec: float
    forecast_eta_sec: float | None
    appearance_recorded: bool
    snapshots: int = 1


def valid_warning_id(value):
    return isinstance(value, str) and bool(value.strip())


def validate_advisory_event(row):
    validate_event(row)
    if type(row.get("forecast_available")) is not bool or not isinstance(row.get("forecast_warnings"), list):
        raise ValueError("Expected forecast availability and warnings in the pilot event")
    ids = set()
    for warning in row["forecast_warnings"]:
        if (not isinstance(warning, dict) or not valid_warning_id(warning.get("warning_id"))
                or type(warning.get("current_breach")) is not bool):
            raise ValueError("Expected a warning ID and current breach flag")
        warning_id = warning["warning_id"]
        if warning_id in ids:
            raise ValueError("Warning IDs must be distinct within a forecast snapshot")
        ids.add(warning_id)
        eta = warning.get("eta_sec")
        if eta is not None and not nonnegative_number(eta):
            raise ValueError("Invalid forecast warning ETA")


def validate_staff_window(row):
    if (not isinstance(row, dict) or not valid_warning_id(row.get("warning_id"))
            or not valid_coverage(row.get("coverage_sha256"))
            or any(not nonnegative_number(row.get(key)) for key in ("start_unix_sec", "end_unix_sec"))
            or "congestion_at_unix_sec" not in row):
        raise ValueError("Expected warning ID, coverage hash, watched start and end, and explicit congestion time or null")
    if row["start_unix_sec"] >= row["end_unix_sec"]:
        raise ValueError("Staff windows must have positive duration")
    onset = row["congestion_at_unix_sec"]
    if onset is not None and (not nonnegative_number(onset)
                              or not row["start_unix_sec"] <= onset < row["end_unix_sec"]):
        raise ValueError("Staff congestion onset must be inside its watched window")


def staff_windows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["coverage_sha256"], row["warning_id"])].append(StaffWindow(
            row["start_unix_sec"], row["end_unix_sec"], row["congestion_at_unix_sec"],
        ))
    for key, windows in grouped.items():
        contiguous = []
        for window in sorted(windows, key=lambda item: item.start_unix_sec):
            if contiguous:
                previous = contiguous[-1]
                if window.start_unix_sec < previous.end_unix_sec:
                    raise ValueError("Staff windows for one warning ID and coverage must not overlap")
                if window.start_unix_sec == previous.end_unix_sec and previous.congestion_at_unix_sec is None:
                    contiguous.pop()
                    window = StaffWindow(previous.start_unix_sec, window.end_unix_sec, window.congestion_at_unix_sec)
            contiguous.append(window)
        grouped[key] = contiguous
    return grouped


def warning_episodes(events, max_gap):
    episodes = []
    active = {}
    previous_ids = set()
    previous_time = previous_coverage = None
    for event in events:
        stamp = event["recorded_at_unix_sec"]
        if previous_time is not None and stamp <= previous_time:
            raise ValueError("Pilot event timestamps must increase within one recording")
        observation = event["observation"]
        eligible = (observation["status"] == "fresh" and observation.get("source") == "camera"
                    and event["forecast_available"] and event.get("forecast_source") in {"observed", "mixed"})
        coverage = observation.get("coverage_sha256") if eligible else None
        continuous = (coverage is not None and coverage == previous_coverage and previous_time is not None
                      and stamp - previous_time <= max_gap)
        warnings = {warning["warning_id"]: warning for warning in event["forecast_warnings"]} if coverage else {}
        continuing = {}
        for warning_id, warning in warnings.items():
            if warning["current_breach"] or warning.get("source") != "observed":
                continue
            episode = active.get(warning_id) if continuous else None
            if episode is None:
                episode = WarningEpisode(warning_id, coverage, stamp, warning.get("eta_sec"),
                                         continuous and warning_id not in previous_ids)
                episodes.append(episode)
            else:
                episode.snapshots += 1
            continuing[warning_id] = episode
        active = continuing
        previous_time, previous_coverage, previous_ids = stamp, coverage, warnings.keys()
    return episodes


def review_episode(episode, windows, horizon, matched_onsets):
    if not episode.appearance_recorded:
        return {"outcome": "unverified", "reason": "warning_appearance_unknown"}
    issue = episode.first_seen_unix_sec
    key = episode.coverage_sha256, episode.warning_id
    watched = windows.get(key, ())
    index = bisect_right(watched, issue, key=lambda window: window.start_unix_sec) - 1
    if index < 0 or issue >= watched[index].end_unix_sec:
        return {"outcome": "unverified", "reason": "no_matching_staff_window"}
    window = watched[index]
    onset = window.congestion_at_unix_sec
    if onset is not None and onset < issue:
        return {"outcome": "unverified", "reason": "congestion_already_observed"}
    if onset is not None and onset - issue < horizon:
        match = (*key, onset)
        if match in matched_onsets:
            return {"outcome": "repeat_for_onset", "congestion_at_unix_sec": onset}
        matched_onsets.add(match)
        return {"outcome": "confirmed_onset", "congestion_at_unix_sec": onset,
                "lead_time_at_first_seen_sec": onset - issue}
    if window.end_unix_sec - issue >= horizon:
        return {"outcome": "verified_clear_in_window"}
    return {"outcome": "unverified", "reason": "incomplete_staff_window"}


def review_advisories(events, staff, *, horizon, max_gap):
    if any(not nonnegative_number(value) or value == 0 for value in (horizon, max_gap)):
        raise ValueError("Review horizon and event gap must be finite and positive")
    windows = staff_windows(staff)
    matched_onsets = set()
    rows = []
    for episode in warning_episodes(events, max_gap):
        rows.append({**asdict(episode), **review_episode(episode, windows, horizon, matched_onsets)})
    outcomes = Counter(row["outcome"] for row in rows)
    leads = [row["lead_time_at_first_seen_sec"] for row in rows if row["outcome"] == "confirmed_onset"]
    compared = outcomes["confirmed_onset"] or outcomes["verified_clear_in_window"]
    return {
        "format_version": 1,
        "status": "compared" if compared else "insufficient_data",
        "horizon_sec": horizon,
        "max_event_gap_sec": max_gap,
        "event_snapshots": len(events),
        "staff_windows": len(staff),
        "outcomes": dict(outcomes),
        "lead_time_at_first_seen_sec": {"min": min(leads), "median": median(leads), "max": max(leads)} if leads else None,
        "episodes": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path, help="JSONL from record_pilot_events.py")
    parser.add_argument("--staff", required=True, type=Path, help="independently watched congestion windows as JSONL")
    parser.add_argument("--horizon-sec", required=True, type=float, help="agreed forward review window in seconds")
    parser.add_argument("--max-event-gap-sec", required=True, type=float, help="largest event gap treated as continuous")
    parser.add_argument("--out", type=Path, help="new JSON report path, defaults to stdout")
    args = parser.parse_args()
    try:
        events, event_hash = read_jsonl(args.events, validate_advisory_event)
        staff, staff_hash = read_jsonl(args.staff, validate_staff_window)
        report = review_advisories(events, staff, horizon=args.horizon_sec, max_gap=args.max_event_gap_sec)
        report["inputs_sha256"] = {"events": event_hash, "staff": staff_hash}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(output, end="")
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Pilot advisory review failed. {exc}\n")


if __name__ == "__main__":
    main()
