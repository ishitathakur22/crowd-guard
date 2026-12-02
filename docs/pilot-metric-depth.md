# Use metric depth with calibrated floor positions

## Configure live comparison

Depth is optional in shadow mode. Provide a trusted local ONNX model and a measured camera pose for each camera that uses it. CrowdGuard binds the depth config to the exact floor calibration revision. Get the revision from the calibration response, `/api/vision/calibration`, or the pilot preflight.

Both the OpenCV CPU and ONNX Runtime CUDA providers expect one fixed-shape `float32` input `[1, 3, height, width]` and one `float32` output `[1, 1, height, width]` on the same pixel lattice. The input is RGB scaled to `[0, 1]` and resized to the configured input size. Put any further normalization in the ONNX graph. Each output value is depth along the camera's forward axis in metres. Package the model's tensors in the ONNX file and record its SHA-256 after export.

Depth defaults to `auto`. When both providers can run the exact model, the worker compares three warm synchronous runs on each and selects the lower median. Install the optional CUDA provider in the same Python environment as CrowdGuard on a Windows or Linux machine with a compatible NVIDIA driver. The provider has its own CUDA libraries. [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-depth-cuda.txt
```

Save a depth config in approved local storage. Resolve `camera_model` and `model_path` relative to this file, or use absolute paths. Use the actual camera revision, digest and model input dimensions in place of the example values.

```json
{
  "format_version": 1,
  "camera_model": "north-metric-camera.json",
  "model_path": "north-depth.onnx",
  "model_sha256": "<64 lowercase hex digits>",
  "input_size": [256, 256],
  "calibration_revision": "<exact floor calibration revision>",
  "floor_tolerance_m": 0.25
}
```

For a built-in camera, set the config before starting the shadow-pilot server. Start the webcam using the calibration's camera ID. For registry mode, set the policy on each applicable publisher. [Local shadow pilot](edge-pilot.md#local-shadow-pilot) · [Multi-camera publishers](multi-camera.md#start-publishers)

```powershell
$env:CROWDGUARD_METRIC_DEPTH_CONFIG = 'C:\pilot\north-depth.json'
$env:CROWDGUARD_METRIC_DEPTH_MODE = 'compare'
$env:CROWDGUARD_METRIC_DEPTH_DEVICE = 'auto'
```

On a publisher command, add `--metric-depth-config C:\pilot\north-depth.json --metric-depth-mode compare`. For publisher `screen` or `fuse`, also pass `--metric-depth-venue C:\pilot\venue.json` with the same measured layout used on the server. This lets the publisher check wall cells before screening a detection or submitting a depth position. Omit the camera's depth config to use the standard calibrated homography.

Use `CROWDGUARD_METRIC_DEPTH_DEVICE=cpu` or `--metric-depth-device cpu` on a publisher to select OpenCV. Use `cuda:0` or another visible CUDA ordinal to require that GPU. An explicit CUDA probe fails if the provider or model needs CPU operator fallback. In automatic mode, a model that cannot run on CUDA can still use OpenCV. Preflight shows candidate timings when both providers run and the CUDA failure reason when it uses the CPU path. [Pilot preflight](pilot-setup-check.md)

| Mode | Live observation policy |
| --- | --- |
| `compare` | Publish homography positions and report comparison counters. This is the default for a configured model. |
| `screen` | Exclude detections when a valid same-frame depth projects inside the camera footprint and outside the floor-height tolerance. |
| `fuse` | Apply screening and use eligible depth positions within the measured walkable footprint, at most 1 m from the homography estimate. |

The runtime starts at most one depth sample every 0.5 seconds. Compare inference runs in the background. Screen and fuse wait up to 0.15 seconds by default. Use `CROWDGUARD_METRIC_DEPTH_TIMEOUT_SEC` or the publisher's `--metric-depth-timeout-sec` to set a deadline from 0.01 to 1 second. Frames between depth attempts and frames with unavailable, invalid, or late depth use homography. Depth uses the same camera frame as the detection and the same measured footprint.

The local dashboard and `/api/vision/status` show the selected device, depth mode, and counters under capture health. External publishers emit aggregate status to standard error. Mean shift is the distance between the two estimates. Independent surveyed points provide the accuracy reference. Start in compare mode and score held-out floor points before enabling screening or fusion. [Pilot preflight](pilot-setup-check.md)

The native worker has a 45-second startup deadline and a separate five-second inference watchdog. A missed screen or fuse deadline falls back immediately for that frame. A stalled native request causes the worker process to be terminated, then a later sample starts a replacement with a 0.5–8 second retry backoff. The camera continues publishing homography observations while depth recovers. Check restart, timeout, and recovery counts in capture health.

## Score held-out floor positions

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

To generate the same format with the pinned depth model, write the held-out input rows to a JSONL file with only `pixel` and `reference_grid`. Use an image in the exact calibrated pixel orientation and dimensions. The sampler preserves each marked reference, reads the depth from that pixel and records the hashes of the image, reference file, calibration and model. Unusable depth is emitted as `null`.

```powershell
python scripts/sample_metric_depth.py --image study/held-out.png --references study/depth-reference.jsonl --calibration study/camera-calibration.json --depth-config study/north-depth.json --out study/depth-points.jsonl
```

```powershell
New-Item -ItemType Directory -Path reports -Force
python scripts/eval_metric_depth.py --venue study/venue.json --calibration study/camera-calibration.json --camera-model study/metric-camera.json --samples study/depth-points.jsonl --floor-tolerance-m 0.25 --out reports/metric-depth.json
```

The report separates unusable references, missing or invalid candidate depths, out-of-coverage projections, and projections outside the chosen floor-height tolerance. Compare the paired mean error and RMSE together with the number of samples each method could score. A negative `mean_depth_minus_homography_error_m` means depth had a lower mean error on the shared sample set. The report includes input hashes and returns `insufficient_data` when there are no points scored by both methods. Choose a new output path for each report. Keep input measurements and reports in local study storage.
