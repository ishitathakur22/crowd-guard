# Compare metric depth with calibrated floor positions

Run this offline check for each fixed view you plan to evaluate. Use the existing measured venue and floor calibration. Prepare candidate metric depths and independently measured floor points for the same held-out pixels. Keep the pixels used to fit the homography or camera pose out of the evaluation set. Agree on the floor-height tolerance before reviewing the results. [Camera calibration](edge-pilot.md#calibrate-a-fixed-camera)

Save the camera model under `study/`. The intrinsics and sample pixels use the same undistorted image coordinates and the same image size as the floor calibration. `camera_to_grid_rotation` is the camera-to-venue rotation, with camera axes pointing right, down, and forward. The venue uses local metre coordinates with a right-handed basis and floor height `z=0`. `camera_origin_grid_m` gives the camera centre in that venue basis. This example represents an overhead camera. [OpenCV pinhole camera model](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

```json
{
  "format_version": 1,
  "camera_id": "north",
  "frame_size": [100, 60],
  "intrinsics_px": {"fx": 50, "fy": 50, "cx": 50, "cy": 30},
  "camera_to_grid_rotation": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
  "camera_origin_grid_m": [5, 3, 5]
}
```

In `study/depth-points.jsonl`, set `depth_m` to the distance along the camera's forward axis from the camera centre, in metres, or `null` when depth is missing. Use `reference_grid` for the independently measured floor position in local grid metres, or `null` when that reference is missing.

```jsonl
{"pixel":[65,40],"reference_grid":[6.5,2],"depth_m":5}
{"pixel":[40,28],"reference_grid":[4,3.2],"depth_m":null}
```

```powershell
New-Item -ItemType Directory -Path reports -Force
python scripts/eval_metric_depth.py --venue study/venue.json --calibration study/camera-calibration.json --camera-model study/metric-camera.json --samples study/depth-points.jsonl --floor-tolerance-m 0.25 --out reports/metric-depth.json
```

The report separates unusable references, missing or invalid candidate depths, out-of-coverage projections, and projections outside the chosen floor-height tolerance. Compare the paired mean error and RMSE together with the number of samples each method could score. A negative `mean_depth_minus_homography_error_m` means depth had a lower mean error on the shared sample set. The report includes input hashes and returns `insufficient_data` when there are no points scored by both methods. Choose a new output path for each report. Keep input measurements and reports in local study storage.
