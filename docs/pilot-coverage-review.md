# Review recorded pilot coverage continuity

Record dashboard updates during the shadow pilot with `--heartbeat-interval-sec` to capture fresh, stale, and unavailable snapshots during unchanged periods. Review one completed event log at a time. Set `--max-gap-sec` to the longest interval you want to attribute to a recorded state. [Pilot event recording](pilot-event-recording.md)

```powershell
New-Item -ItemType Directory -Path reports -Force
python scripts/summarize_pilot_coverage.py --events study/pilot-events.jsonl --max-gap-sec 2 --out reports/pilot-coverage.json
```

The report uses the recorder's monotonic `elapsed_sec` field. The span starts at the first snapshot and ends at the last. When two consecutive snapshots are within the configured gap limit, the report attributes the interval to the earlier snapshot's status. Longer intervals are unobserved in full. The camera section also marks an interval unobserved when that camera is missing from either endpoint. Use a short heartbeat interval and review the reported gaps before interpreting duration totals.

`snapshots_by_status` counts all recorded statuses, including transitions at the last snapshot. `status_seconds` totals the intervals attributed to each status. The change records show aggregate coverage fingerprints and cell counts, as well as per-camera status and owned-cell changes. `interval_attributed` describes the interval immediately before a change. A change across an unobserved interval shows only the states at its endpoints. Single-camera logs without a camera list still contribute to the aggregate summary.

Treat these durations as a reconstruction of recorded dashboard states. Use the field trial to measure hardware uptime and throughput. The report includes the input log's SHA-256 and returns `insufficient_data` when no interval can be attributed. Omit `--out` to print the report to standard output. Choose a new path for each saved report.
