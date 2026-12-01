# Review shadow-pilot warnings against staff observations

Agree on the congestion criterion, venue cells, follow-up horizon, and clock synchronization before the pilot. Staff should record congestion independently of the dashboard warnings. Use the cell's `pileup_x_y` warning ID and confirm its watched area is within the matching camera coverage. Scope each review to one event recording. [Record pilot events](pilot-event-recording.md)

Save staff observations as JSONL under `study/`. Each row covers a continuously watched interval from `start_unix_sec` up to, but excluding, `end_unix_sec`. Fill in `congestion_at_unix_sec` with the independently observed onset within that interval, or `null` when staff verified the entire interval was clear. Leave gaps where staff observations were interrupted. Use the `coverage_sha256` of the agreed counting area. Use nonoverlapping intervals for the same warning ID and footprint.

```jsonl
{"warning_id":"pileup_1_0","coverage_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","start_unix_sec":1780000000,"end_unix_sec":1780000090,"congestion_at_unix_sec":1780000034}
{"warning_id":"pileup_2_0","coverage_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","start_unix_sec":1780000000,"end_unix_sec":1780000090,"congestion_at_unix_sec":null}
```

Specify the agreed review horizon and the longest gap between event snapshots you can treat as continuous. Record periodic snapshots during the run so that unchanged dashboard state still leaves evidence in the log. [Event sampling](pilot-event-recording.md)

```powershell
New-Item -ItemType Directory -Path reports -Force
python scripts/review_pilot_advisories.py --events study/pilot-events.jsonl --staff study/staff-congestion.jsonl --horizon-sec 60 --max-event-gap-sec 2 --out reports/pilot-advisory-review.json
```

The review combines repeated predictive warnings for the same covered cell into one episode while snapshots remain eligible and within the gap limit. Eligible snapshots have a fresh camera source and an available observed or mixed forecast. The warning itself must be marked observed and must predict a future breach. A preceding eligible snapshot of the same footprint without that warning ID is required to verify its appearance.

For each verified appearance, the review looks for independently observed congestion from first sight of the warning up to, but excluding, the end of the chosen horizon. `confirmed_onset` includes the observed time from that first snapshot to the staff onset. Another appearance before the same onset is `repeat_for_onset`. `verified_clear_in_window` requires explicit continuous staff coverage of the full horizon. The displayed ETA is included for context. Gaps, unmatched coverage and appearances already active when eligibility resumes are `unverified`.

The report includes the input hashes, episode outcomes and lead times for confirmed onsets. It returns `insufficient_data` when no appearance can be compared.
