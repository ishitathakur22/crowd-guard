# Prepare staff observations from CSV

Use the counting footprint agreed before observation. Record staff counts and congestion observations independently of the dashboard. Enter synchronized clock times as ISO dates with a UTC offset, such as `2026-12-01T17:05:00+05:30` or `2026-12-01T11:35:00Z`. Each CSV covers one footprint. Create separate files when the agreed floor area changes. [Prepare the staff counting area](pilot-staff-coverage.md)

## Headcounts

Save one row per independently collected count in `study/staff-headcounts.csv`. Use `0` when staff observed an empty area and omit times without a count.

```csv
observed_at,people
2026-12-01T17:05:00+05:30,14
2026-12-01T17:06:00+05:30,0
```

```powershell
python scripts/prepare_staff_observations.py headcounts --csv study/staff-headcounts.csv --footprint study/staff-coverage.json --out study/staff-headcounts.jsonl
```

Pass the resulting JSONL as `--staff` to the headcount review. [Compare staff headcounts](pilot-staff-review.md)

## Congestion observations

Save continuously watched windows in `study/staff-congestion.csv`. Use the agreed venue cell's `pileup_x_y` warning ID. Enter `congestion` and its observed onset when congestion began during the window. Enter `clear` with an empty `congestion_at` cell when staff verified the whole window was clear. Omit intervals where staff coverage was absent. [Review shadow advisories](pilot-advisory-review.md)

```csv
warning_id,start,end,outcome,congestion_at
pileup_1_0,2026-12-01T17:05:00+05:30,2026-12-01T17:06:00+05:30,congestion,2026-12-01T17:05:30+05:30
pileup_2_0,2026-12-01T17:05:00+05:30,2026-12-01T17:06:00+05:30,clear,
```

```powershell
python scripts/prepare_staff_observations.py advisories --csv study/staff-congestion.csv --footprint study/staff-coverage.json --out study/staff-congestion.jsonl
```

Pass the resulting JSONL as `--staff` to the advisory review. The converter checks the footprint hash, validates the rows before writing, and requires a new output path. Keep the CSV and JSONL under `study/` or in approved local storage.
