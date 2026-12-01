"""Check pilot data retention dates from an explicit local inventory."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path, PureWindowsPath
from stat import S_ISREG
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_pilot_report import read_json_file


CATEGORIES = {"footage", "calibration", "observations", "staff_notes", "reports", "logs"}
STATES = ("retained", "due_soon", "expired", "missing")


def timestamp(value, field):
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.utcoffset() is not None:
                return parsed.astimezone(timezone.utc)
        except (ValueError, OverflowError):
            pass
    raise ValueError(f"{field} must be an ISO date and time with a UTC offset")


def utc_text(value):
    return value.isoformat().replace("+00:00", "Z")


def inventory_path(root, value, ordinal):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Artifact {ordinal} needs a path relative to the approved root")
    relative = PureWindowsPath(value)
    if relative.anchor or ".." in relative.parts or ":" in value or not relative.parts:
        raise ValueError(f"Artifact {ordinal} needs a path relative to the approved root")
    try:
        path = root.joinpath(*relative.parts).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Could not resolve artifact {ordinal}") from exc
    if not path.is_relative_to(root):
        raise ValueError(f"Artifact {ordinal} resolves outside the approved root")
    return path


def artifact_state(path, ordinal, expiry, as_of, due_window):
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return "missing"
    except OSError as exc:
        raise ValueError(f"Could not check artifact {ordinal}") from exc
    if not S_ISREG(mode):
        raise ValueError(f"Artifact {ordinal} must identify a regular file")
    if expiry <= as_of:
        return "expired"
    if expiry - as_of <= due_window:
        return "due_soon"
    return "retained"


def check_retention(root, manifest, *, as_of, due_within_days):
    if (not isinstance(manifest, dict) or set(manifest) != {"format_version", "retention_days", "artifacts"}
            or type(manifest["format_version"]) is not int or manifest["format_version"] != 1):
        raise ValueError("Expected a version 1 manifest with retention_days and artifacts")
    rules, artifacts = manifest["retention_days"], manifest["artifacts"]
    if (not isinstance(rules, dict) or not rules or rules.keys() - CATEGORIES
            or any(type(days) is not int or days < 0 for days in rules.values())):
        raise ValueError("Set nonnegative whole retention days for the expected data categories")
    if not isinstance(artifacts, list):
        raise ValueError("Expected artifacts to be a list")
    if type(due_within_days) is not int or due_within_days < 0:
        raise ValueError("The due window must be a nonnegative number of whole days")

    try:
        root = root.resolve(strict=True)
        is_directory = root.is_dir()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("Could not resolve the approved pilot root") from exc
    if not is_directory:
        raise ValueError("The approved pilot root must be a directory")

    due_window = timedelta(days=due_within_days)
    summary = {category: {"retention_days": days, **dict.fromkeys(STATES, 0)} for category, days in rules.items()}
    totals = dict.fromkeys(STATES, 0)
    entries = []
    seen_paths = set()
    for ordinal, artifact in enumerate(artifacts, start=1):
        if not isinstance(artifact, dict) or set(artifact) != {"category", "path", "retention_started_at"}:
            raise ValueError(f"Artifact {ordinal} needs category, path and retention_started_at")
        category = artifact["category"]
        if not isinstance(category, str) or category not in rules:
            raise ValueError(f"Artifact {ordinal} needs a category with a retention rule")
        path = inventory_path(root, artifact["path"], ordinal)
        if path in seen_paths:
            raise ValueError(f"Artifact {ordinal} repeats an earlier path")
        seen_paths.add(path)

        started = timestamp(artifact["retention_started_at"], f"Artifact {ordinal} retention_started_at")
        expiry = started + timedelta(days=rules[category])
        state = artifact_state(path, ordinal, expiry, as_of, due_window)
        entries.append({"manifest_position": ordinal, "category": category, "expires_at": utc_text(expiry),
                        "status": state})
        summary[category][state] += 1
        totals[state] += 1

    unlisted = [category for category, counts in summary.items() if not any(counts[state] for state in STATES)]
    review_needed = bool(unlisted) or any(totals[state] for state in ("expired", "due_soon", "missing"))
    return {
        "format_version": 1,
        "status": "review_needed" if review_needed else "clear",
        "as_of_utc": utc_text(as_of),
        "due_within_days": due_within_days,
        "totals": totals,
        "categories": summary,
        "unlisted_categories": unlisted,
        "artifacts": entries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="approved local pilot data directory")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON inventory and retention rules")
    parser.add_argument("--as-of", help="ISO time for evaluating deadlines, defaults to current UTC")
    parser.add_argument("--due-within-days", type=int, default=7, help="flag deadlines within this many days")
    parser.add_argument("--out", type=Path, help="new report path, defaults to stdout")
    args = parser.parse_args()
    try:
        try:
            manifest, manifest_hash = read_json_file(args.manifest)
        except (OSError, ValueError) as exc:
            raise ValueError("Could not read a valid retention manifest as JSON") from exc
        as_of = timestamp(args.as_of, "--as-of") if args.as_of is not None else datetime.now(timezone.utc)
        report = check_retention(args.root, manifest, as_of=as_of, due_within_days=args.due_within_days)
        report["inputs_sha256"] = {"manifest": manifest_hash}
        document = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(document, end="")
        else:
            try:
                with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(document)
            except OSError as exc:
                raise ValueError("Could not write a new retention report at the chosen output path") from exc
    except (OSError, OverflowError, ValueError) as exc:
        parser.exit(2, f"Pilot retention check failed. {exc}\n")
    raise SystemExit(0 if report["status"] == "clear" else 1)


if __name__ == "__main__":
    main()
