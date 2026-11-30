# Prepare the fixed-camera pilot inputs

Start with one approved fixed-camera clip and manually count people in the calibrated visible floor area at several timestamps. Keep the footage and annotation files in an approved local directory. You can add gate counts and spatial annotations later as the pilot progresses.

| Input | What to provide |
| --- | --- |
| Venue layout | A dimensioned floor plan, with the local origin and the gates, exits, and walls marked. Convert it into a one-metre grid layout. |
| Calibration | The camera ID, frame size, at least four measured image-to-floor pairs, separate check points, and the visible floor polygon in local grid coordinates. |
| Footage | A fixed-camera clip from that calibration, with its original resolution and a known clip start. |
| Headcounts | Manually counted totals within the visible floor polygon, timed from the start of that clip. |
| Optional gate counts | Independent inward crossing totals per gate and clip time window. Each counted gate line needs visible floor on both sides so tracks can be measured crossing it. |
| Optional spatial annotations | Independently marked pedestrian foot positions in local grid metres at the forecast cuts and future horizons. |

The venue and calibration formats match the existing workflow. [Venue layout and spatial annotation examples](venue-validation.md) · [Camera calibration](edge-pilot.md#calibrate-a-fixed-camera)

## Create and check a manifest

Run these commands from the repository root in the edge environment. File paths inside the manifest can be relative to the manifest directory or absolute.

```bash
python scripts/prepare_pilot.py init pilot.json
python scripts/prepare_pilot.py check pilot.json
```

Set `reference_label` to a short identifier for the recording and edit the video, venue, calibration, and reference paths. Copy the verified calibration JSON produced by the camera calibration step. You can give `max_calibration_rmse_m` the projection error limit agreed for this study. The preflight always reports the independent check-point RMSE.

Save independent headcounts as a JSON array such as the example below. Zero is a valid count. Leave an uncounted time out.

```json
[
  {"timestamp_sec": 12.5, "people": 6},
  {"timestamp_sec": 30.0, "people": 0}
]
```

Set `annotations` to a spatial reference JSONL file when ready and enter the forecast `cuts` in clip seconds. The runner selects the nearest detector frame at or before each cut, within `tolerance` seconds. At a 60-second step, valid horizons include 60, 180, and 300 seconds. Choose cuts with future annotations available at the horizons you want to score. A headcount-only run can leave `cuts` empty.

```bash
python scripts/run_pilot.py pilot.json --out pilot-results
```

The preflight reports the available reference types, verifies the footage resolution, and checks recorded times against the clip duration when the container provides it. A headcount-only run measures occupancy against those counts. Spatial annotations are needed for comparing forecast density with persistence. Gate windows can be provided independently using the gate IDs in the venue layout. [Gate count format](venue-validation.md#check-arrivals-with-independent-gate-counts)

Gate windows with missing frames, untracked pedestrians, or a counting line outside the measured floor footprint get a separate status. Only fully scored windows get an absolute count error. Review the view on both sides of the line before collecting counts.

To reuse an export from another edge machine, run the same command with `--detections detections.jsonl`. The report requires that the camera ID, calibration hash, and video hash in the export match the manifest. Export older detections again from the exact clip with `scripts/export_vision.py observations`. By default the runner retains only the report. Use `--keep-detections` when the trial permits retaining individual coordinates.

`report.json` records input fingerprints, SHA-256 hashes of the replay and forecast source files, and relevant runtime versions. The venue grid and calibration sections record the cell size, origin, visible floor polygon, and locally resolved image-to-grid homography. Spatial evaluations record the model, integration step, evaluated snapshot offsets, forecast input and baseline, and whether future ingress uses a measured gate profile. Source hashes cover local detection export when the runner generates detections. Supplied detections have their own input fingerprint and verified camera, clip, and calibration provenance.

Check the report against agreed paired forecast and congestion-warning targets for each selected horizon. [Pilot acceptance targets](pilot-acceptance.md)
