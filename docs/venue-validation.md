# Validate a CrowdGuard venue with recorded observations

## Measure the venue and camera

Use one fixed camera and a dimensioned floor plan. The engine uses a one-metre grid. All geometry, calibration ground points and person coordinates use the same local grid frame. When the measured plan has a different origin, subtract `origin_m` from world coordinates before entering them. Arrays use row `y`, column `x`.

Save a measured layout as JSON. This synthetic layout shows the fields and units.

```json
{
  "width": 8,
  "height": 5,
  "cell_size_m": 1,
  "origin_m": [100, 20],
  "walls": [[3, 0]],
  "gates": [
    {"id": "north", "position": [1, 1], "line": [[1, 0], [1, 3]], "inward": [1, 0]}
  ],
  "exits": [[7, 2]],
  "concessions": []
}
```

Point `CROWD_VENUE_LAYOUT` at that file when starting the edge server. The gate position identifies a spawn cell. The segment and inward vector determine which tracked crossings count as arrivals. Include visible floor on both sides of each counting line. For calibration, measure four or more distinct floor points and use independent check points to estimate projection error. Save the measured visible floor as a polygon in local grid coordinates. Record the calibration revision, camera ID and resolution used by both the replay and the reference measurements.

## Check arrivals with independent gate counts

Set `CROWD_GATE_ARRIVALS` to an optional profile of directional counts from separate training windows, projected onto a comparable evaluation period. Time is relative to the source session. Replay time starts at the beginning of the video. Rates contribute only inside their stated intervals.

```json
{
  "source": "training-day-north-gate",
  "gates": {
    "north": [{"start_sec": 0, "end_sec": 120, "count": 84}]
  }
}
```

Record held-out gate counts in a separate file with entries like `{"gate_id": "north", "start_sec": 120, "end_sec": 240, "count": 77}`. The evaluator compares those counts with tracked inward crossings and the configured expected count. A directional crossing needs consecutive positions with the same track ID and a sample gap within the configured limit.

## Score held-out forecasts against persistence

Prepare two JSONL files. One contains calibrated detector output and the other contains independently annotated ground positions. Both use media time in seconds with a separate JSON line for each frame.

```json
{"timestamp_sec": 0.0, "people": [{"x": 3.5, "y": 2.5, "track_id": 11}]}
```

Supply cuts that exactly match detector frame timestamps. Provide independent annotations near each cut for the headcount check and at the requested future horizons for the accuracy check. An explicit empty frame uses `"people": []`. Leave missing annotations out. Reuse the export's camera calibration as the coverage input, or supply the measured polygon as a JSON array of grid points such as `[[0,0],[8,0],[8,5],[0,5]]` for the synthetic layout.

```bash
python scripts/export_vision.py observations --video held-out.mp4 --calibration calibration.json --out detections.jsonl
python scripts/eval_venue.py --venue venue.json --camera detections.jsonl --truth annotations.jsonl --coverage calibration.json --reference-label held-out-session --cuts 60 180 --horizons 60 180 300 --out venue-report.json
```

Pass `--arrival-profile` and `--gate-counts` to add a gate-by-gate comparison. Forecast inputs use the detector frame at the cut and the configured arrival profile. Check that the arrival profile contains only data available before the evaluation. Persistence carries the cut frame forward. Both predictions use the same future annotations, coverage and density calculation. Reported lead times use sampled annotation times. Partial reference coverage limits the operator advisory scores.

## Fit and review the motion model

Use `python scripts/fit_sfm.py --help` to prepare a manifest of metre-space trajectory CSVs for distinct training and held-out scenes. The fit report compares the new parameters with the default physics and constant-velocity prediction on held-out trajectories. To evaluate an accepted profile locally, point `CROWD_SFM_PROFILE` at the fit report before starting the server. A short single-camera replay exercises the camera-to-forecast path and covers the measured time window. Pilot acceptance also requires operator review and recovery checks. [Edge pilot runbook](edge-pilot.md)
