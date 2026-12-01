# Record shadow-pilot events for operator review

With CrowdGuard running in shadow mode, open an edge-environment terminal on the same machine. Choose a duration in seconds and a new path in the approved study directory.

```powershell
New-Item -ItemType Directory -Path study -Force
python scripts/record_pilot_events.py --duration-sec 120 --out study/pilot-events.jsonl
```

The recorder connects to the loopback dashboard on port 8001. Pass `--port` if the server uses a different port. It exits when the duration elapses or the connection closes. Keep the file alongside timestamped staff observations when reviewing a trial.

For headcount review, add `--sample-interval-sec 1` to save additional fresh counts at least one second apart from the previous row. A periodic row requires a new capture timestamp and measured coverage. Status and advisory changes are still written immediately. The recorder uses the next eligible dashboard update, so compare staff counts with the capture timestamps in the log.

For coverage continuity review, add `--heartbeat-interval-sec 1` to save received status updates at regular intervals, including during stale or unavailable periods. Status transitions are still saved immediately. Each heartbeat comes from the next dashboard update after the interval, so a silent feed leaves a gap in the log. [Coverage review](pilot-coverage-review.md)

## Read the event log

Each JSONL row contains the initial shadow snapshot, a change in status, coverage or advisories, or a periodic sample. Use `recorded_at_unix_sec` to align the row with operator notes and `elapsed_sec` to locate it relative to the start of the recording.

- `observation` records freshness, the fallback reason, aggregate count and capture time, and camera status and owned-cell counts when available. `covered_cells` counts covered floor cells. `coverage_sha256` changes when their layout changes, including changes that keep the same count.
- `forecast_warnings` uses dashboard warning IDs. It records whether each warning concerns a current breach, its source, its predicted density and time, and any suggested diversion. `gate_advisories` records each current suggested gate action and its source. An empty list means that snapshot displays no advisories of that type. Check observation status and forecast availability before interpreting the empty list.
- Each row includes the metrics available when it was recorded. By default, frame age, count changes, capture times, warning countdowns and density readings alone do not generate extra rows.

The file contains only event metadata. Treat it as a record of dashboard state for comparison with independent staff notes. Follow the trial's local retention policy.

Use timestamped staff counts and the agreed coverage fingerprint to review headcount agreement. [Staff headcount review](pilot-staff-review.md)
