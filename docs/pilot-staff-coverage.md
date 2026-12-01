# Prepare the staff counting area

Use the measured venue and camera registry intended for the shadow pilot. The tool exports the walkable cells covered by the chosen camera views and computes the same coverage fingerprint used by the event recorder. Agree on this area with staff before looking at camera counts. [Pilot setup check](pilot-setup-check.md)

```powershell
New-Item -ItemType Directory -Path study -Force
python scripts/prepare_staff_coverage.py --venue study/venue.json --registry study/cameras.json --out study/staff-coverage.json
```

By default the export uses all registered cameras. Repeat `--camera` with the IDs of the views to include if staff will count a smaller area that matches that set of views. The report lists the selected camera IDs and calibration revisions. Its `coverage` array lists venue rows from `y=0`, with columns from `x=0`. A `true` cell is in the staff counting area. Each cell spans one metre. Overlap counts once, and walls are excluded.

Copy `coverage_sha256` into staff records for the agreed area. Create a new export when the floor plan or calibrations change. If the cameras available during a count cover a different area, the staff review will report a coverage mismatch. Keep the export and staff observations in approved local storage. [Compare staff headcounts](pilot-staff-review.md)
