# Review pilot data retention

Agree on the expected artifacts, retention start times, and retention periods with the venue owner. Use an approved local directory for pilot data and its inventory. The checker reads the inventory and checks file presence and deadlines using filesystem metadata. Review and disposal follow the venue's agreed procedure. [Edge pilot runbook](edge-pilot.md#local-shadow-pilot)

## List the expected artifacts

Use one retention rule per expected category. Supported categories are `footage`, `calibration`, `observations`, `staff_notes`, `reports`, and `logs`. Choose the categories that apply to your pilot. Each artifact uses a path relative to the approved root and a recorded retention start time with a UTC offset. Retention days are whole 24-hour periods from that time. The example illustrates the manifest format. Use your agreed periods for the actual inventory.

```json
{
  "format_version": 1,
  "retention_days": {
    "footage": 30,
    "observations": 14
  },
  "artifacts": [
    {
      "category": "footage",
      "path": "clips/session.mp4",
      "retention_started_at": "2026-12-01T17:00:00+05:30"
    },
    {
      "category": "observations",
      "path": "derived/headcounts.jsonl",
      "retention_started_at": "2026-12-01T18:00:00+05:30"
    }
  ]
}
```

## Check the inventory

Run from the repository root. This example uses a synthetic manifest under `study/` and a new report under `reports/`. Both directories are ignored by Git. Pass the approved manifest path for venue data.

```powershell
New-Item -ItemType Directory -Force reports
python scripts/check_pilot_retention.py --root 'C:\approved-pilot' --manifest study/retention-manifest.json --due-within-days 7 --out reports/pilot-retention.json
```

Omit `--out` to print the report. The review clock defaults to current UTC. Pass `--as-of` with a timezone offset to evaluate deadlines at a particular time. File presence always reflects the filesystem at the time of the check.

The report counts existing artifacts as `retained`, `due_soon`, or `expired`, and lists absent files as `missing`. A deadline becomes expired at the exact expiry time. A future deadline at the due-window boundary is `due_soon`. Categories with an agreed rule and zero inventory entries appear in `unlisted_categories`.

Use `manifest_position` to find the original entry by its one-based position. The report includes allowed category names, UTC deadlines, counts, and a SHA-256 fingerprint of the source manifest. Exit code `0` indicates a clear inventory, `1` indicates review items, and `2` indicates invalid input or an unusable output path.
