# Compare pilot headcounts with staff observations

Use one shadow-pilot event log and independent staff counts from the same run. For each staff count, record the time in Unix seconds and the number of people on the agreed floor area. Record a zero only when staff observed an empty area. Use synchronized clocks for the cameras, dashboard, and staff notes. [Record shadow-pilot events](pilot-event-recording.md)

Save staff counts as JSONL with one object per timestamp. For a registry pilot, export the counting area's `coverage_sha256` from the planned venue and cameras before collection. For an existing recording, confirm that staff used the camera-covered area and copy its `observation.coverage_sha256` from the log. The hash identifies the covered cells in that venue grid. [Prepare the staff counting area](pilot-staff-coverage.md)

```jsonl
{"observed_at_unix_sec":1780000000.5,"people":14,"coverage_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}
```

From the repository root, create an ignored directory for the output if needed. Choose time limits appropriate for the agreed count protocol. Both limits are in seconds.

```powershell
New-Item -ItemType Directory -Path reports -Force
python scripts/review_pilot_events.py --events study/pilot-events.jsonl --staff study/staff-headcounts.jsonl --tolerance-sec 1 --max-frame-age-sec 1 --out reports/pilot-staff-review.json
```

The review checks the nearest recorded snapshot to each staff count. Both the snapshot time and the capture time must fall within the tolerance. For a fused multi-camera count, the capture time is the oldest contributing frame's timestamp. The snapshot must report a fresh camera count, frame age at or below the limit, and the same coverage hash. A nearer stale or differently covered snapshot leaves that staff count unmatched. The review scores only recorded rows, so gaps in a change-only log can leave counts unmatched.

The report shows matched and unmatched counts, the reason for each unmatched count, and file fingerprints. The signed error is the camera count minus the staff count. The report includes the mean absolute error and how many distinct capture timestamps contributed to it. A complete review with zero matches reports `insufficient_data` and null errors. This report measures count agreement on the paired samples from that run.

For congestion warning review, use independently watched intervals for the same venue cells and camera footprint. [Staff advisory review](pilot-advisory-review.md)

Staff can collect observations in CSV with local clock times and convert them to review JSONL using the agreed footprint. [Prepare staff observations from CSV](pilot-staff-intake.md)
