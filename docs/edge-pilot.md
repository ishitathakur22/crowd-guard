# CrowdGuard deployment and edge pilot

## Simulation-only release check

Use Python 3.12.16 to reproduce the Render runtime. Verify the selected interpreter's version, then create a fresh virtual environment from the repository root. [Python security release](https://www.python.org/downloads/release/python-31216/)

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv-deploy
.\.venv-deploy\Scripts\python.exe -m pip install -r requirements-deploy.txt
.\.venv-deploy\Scripts\python.exe -m pip check
.\.venv-deploy\Scripts\python.exe scripts/smoke_deploy.py
```

**macOS or Linux**

```bash
python3.12 -m venv .venv-deploy
./.venv-deploy/bin/python -m pip install -r requirements-deploy.txt
./.venv-deploy/bin/python -m pip check
./.venv-deploy/bin/python scripts/smoke_deploy.py
```

The smoke test starts the ASGI app on an ephemeral loopback port with vision disabled. It waits for `/ready` to confirm the simulation has completed a tick, then checks `/health`, configuration, state, and an advancing WebSocket stream. It stops the server at the end.

Use `/ready` for the Render health check. It returns HTTP 503 during startup, after a failed tick, when a core task has stopped, or after 15 seconds without a completed tick or paused-loop update. An intentional pause stays ready while the loop is responsive. `/health` remains available as a process check. Both endpoints omit venue and observation data.

## Local shadow pilot

For concurrent fixed cameras, configure a registry and run one calibrated publisher per view. [Multi-camera shadow mode](multi-camera.md)

Before starting a registry pilot, check the configured cameras against the agreed calibration error limit and review coverage at the gates where staff will count crossings. [Pilot setup check](pilot-setup-check.md)

1. Confirm the venue’s permission to process footage and record who can view clips, calibration files, observations, and logs. Set retention and deletion periods for each. Keep actual venue data in approved edge storage outside the checkout. Use a synthetic source to test startup and ingest until this is in place. [Pilot data retention](pilot-data-retention.md)
2. Provision the edge profile from the repository root. On Windows run `setup.bat --cuda` or `setup.bat --cpu`. On macOS or Linux run `./setup.sh --vision`, or use `./setup.sh --cuda` on Linux for the CUDA 12.6 profile. Keep a record of the device, resolved dependencies and detector checkpoint hashes. The default edge setup installs the two detectors. VLM experiments require separate provisioning.
3. Configure the measured floor plan and gate rates with `CROWD_VENUE_LAYOUT` and `CROWD_GATE_ARRIVALS`. Set `CROWDGUARD_CALIBRATION_PATH` to a JSON file in approved local storage. Use the calibration steps below before starting observation. [Measured gate arrivals](pilot-gate-arrivals.md)
4. Set `CROWDGUARD_PILOT=1`, `ENABLE_VISION=1`, and `YOLO_AUTOINSTALL=False`. Bind to `127.0.0.1` and use the dashboard on the same machine. If a separate capture service submits observations, provision `CROWDGUARD_VISION_TOKEN` via the approved secret store. The token is for posting observations and ending their sessions.

**Windows PowerShell**

```powershell
$env:CROWDGUARD_PILOT = '1'
$env:CROWDGUARD_CALIBRATION_PATH = '<approved-directory>\calibration.json'
$env:ENABLE_VISION = '1'
$env:YOLO_AUTOINSTALL = 'False'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --no-proxy-headers
```

**macOS or Linux**

```bash
CROWDGUARD_PILOT=1 ENABLE_VISION=1 YOLO_AUTOINSTALL=False \
  CROWDGUARD_CALIBRATION_PATH=/path/to/approved-directory/calibration.json \
  ./.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --no-proxy-headers
```

Open the local dashboard and record the camera ID, source, resolution, calibration revision, venue layout, model versions and measured coverage used during the trial. Check camera-backed operations in shadow mode. Record proposed gate actions alongside staff observations for later review.

If startup reports a missing or incompatible `lap` installation, provision the pinned edge dependencies in the Python environment that runs CrowdGuard. The tracked pipeline checks this dependency before it opens the camera. An external capture adapter with its own tracker can still submit calibrated observations.

After Windows edge setup verifies its dependencies, it asks whether to install live scene descriptions. Press **Y** to install the SmolVLM2 runtime in `.venv`, download about 2 GB of weights, and verify image inference before enabling the feature. The default `--cuda` profile installs the CUDA 12.4 SmolVLM2 runtime. Choose `--cpu` to install its CPU runtime. Press **N** to finish standard setup without changing the VLM installation. Simulation-only setup skips the prompt.

The CUDA worker uses the runtime DLLs supplied by the project's CUDA PyTorch wheel. The machine needs a compatible NVIDIA driver and the Windows Visual C++ runtime. Setup checks the CUDA backend before downloading the SmolVLM2 weights.

Setup checks the SmolVLM2 model and projector against published SHA-256 hashes. The worker verifies them again at model initialization. If a local asset fails verification, move it out of the weights directory and run setup again. [SmolVLM2 release](https://huggingface.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF/commit/dee053fcacd753963eb4997eef2c176ee8bb2bf7)

The optional SmolVLM2 runtime depends on DiskCache. CrowdGuard disables the model's prompt cache, which avoids reading serialized entries from disk. [DiskCache advisory](https://github.com/advisories/GHSA-w8v5-vhqr-4h9v)

SmolVLM2 periodically describes a frame from the live camera on the installed device. The dashboard displays each description with its capture time. The CUDA VLM runs in a separate local process from PyTorch. YOLO uses the first visible CUDA device when available and falls back to CPU when PyTorch cannot see CUDA. ByteTrack associates tracks on CPU. Set `CROWD_VISION_DEVICE` to `cpu` or a CUDA ordinal to override YOLO placement. If setup reports a VLM failure, rerun setup and choose **Y** to retry. To disable a previously enabled installation, remove `weights/.live-vlm` and restart the server.

Local video scans sample a scene description about every 15 seconds of video. The dashboard labels each description with elapsed video time and keeps the last description after a completed scan. The Activity Log setting applies to live-camera notes.

If the pilot uses scene descriptions, save timestamped notes locally for operator review. [Record scene notes](pilot-scene-notes.md)

To run the Stanford-trained person detector alongside the embedded camera models, copy the `best.pt` from export `job-1-9766cfd87174` to `weights/crowdguard-person.pt` and restart CrowdGuard. The server verifies this specific checkpoint and starts it automatically with capture. **Custom surveillance detector** shows its per-frame count. Crowd totals, tracks, and alerts continue to use the primary detector's observations. A failed supplemental detector leaves primary capture running.

To use the optional dense-crowd full-body detector (`wesjos/YOLO26n-Crowdhuman-FullBody-Detection`, YOLO26n-P2, `640×640`, `max_det=700`, `iou=0.7`), fetch its SHA-256-verified checkpoint and switch **Crowd detector** in **Vision Capture** (or set `CROWDGUARD_CROWD_MODEL=crowdhuman`, or pass `--crowd-model crowdhuman` to `scripts/check_edge.py`, `scripts/export_vision.py`, `scripts/publish_camera.py`, or `scripts/run_pilot.py`). Note that these weights inherit CrowdHuman's **CC BY-NC 4.0** non-commercial restriction alongside **AGPL-3.0**, so CrowdGuard keeps `yolov8n.pt` as the default.

```powershell
.\.venv\Scripts\python.exe download_models.py --with-crowdhuman
.\.venv\Scripts\python.exe scripts/check_edge.py --crowd-model crowdhuman --inference track --frames 20 --require-cuda
```

## Calibrate a fixed camera

Submit measured floor correspondences to `POST /api/vision/calibration` while capture is stopped. Send the source's `camera_id` and capture `frame_size` as `[width, height]`. Pair at least four `reference_points_img` in pixels with their `reference_points_grid` on the venue's one-metre grid. Set `coverage_polygon_grid` to the visible floor boundary, keeping all vertices inside the declared camera view.

Send independent `check_points_img` and `check_points_grid` to quantify projection error. Check `fusion_ready`, `calibration_revision` and `check_rmse_m` in the response, and compare the error with the trial's agreed threshold. Start the webcam via `POST /api/vision/start` with the same `camera_id`. For a clip from that fixed camera, send `camera_id` alongside `paths` to `POST /api/vision/scan-video`. The capture reports preview until camera identity and decoded resolution match the saved calibration.

To run a local metric-depth model, bind it to the measured camera calibration and start in compare mode. Score both methods against independent held-out floor points. [Live metric depth and evaluation](pilot-metric-depth.md)

An approved external capture adapter can send person foot positions in venue grid coordinates to `POST /ingest/vision`. Send the bearer token with `camera_id`, `session_id`, a rising `sequence`, capture `timestamp` in Unix seconds, the calibrated `frame_size`, `calibration_revision` and `detections`. Each detection carries `x`, `y`, `confidence` and optional `track_id`. An empty list represents a valid empty frame. End the session with `DELETE /ingest/vision/{session_id}` when capture stops.

## Export evaluation inputs

Use the Phase 2 manifest and replay runner for a single report with calibrated counts, gate coverage, forecast comparisons, and input hashes. Use the HERMES workflow when a measured venue clip is unavailable. [Pilot inputs and commands](phase2-inputs.md) · [Public benchmark](phase2-public.md) · [Edge readiness check](phase2-edge.md)

Run the export with the edge environment active. Keep input footage, tracking exports and independent annotations in the approved trial directory.

```bash
python scripts/export_vision.py observations --video venue.mp4 --calibration calibration.json --out detections.jsonl
python scripts/export_vision.py mot --images MOT-sequence/img1 --out tracks.txt
```

The observations command exports media timestamps and calibrated person positions for `scripts/eval_venue.py`. The MOT command exports bounding boxes, confidences and IDs for scoring against a fully annotated sequence. Record precision, recall, MOTA, IDF1 and per-frame latency for the default checkpoint. If those metrics miss the trial's targets, evaluate a larger local checkpoint on the same sequences via `--weights` and record the device and model versions. [Detection and tracking evaluation guide](vision-evaluation.md)

## Review trained models on recorded video

For the embedded pilot, set `CROWDGUARD_PILOT_MODELS` to a local directory such as
`runs/pilot-models`. Copy each export's `manifest.json` and `.pt` weights into a
child directory named exactly as the manifest's `version` value. Keep the
directory and its contents local. Use YOLO checkpoints from a trusted training
run.

The registry accepts Ultralytics YOLO detectors with class 0 for pedestrians,
the trainer's trajectory MLP with metre coordinates, and MC3-18 sequence
classifiers for queueing, congestion, and opposing flows. Trajectory replay
needs the same camera ID, frame size, and floor calibration as the recording.
Use a recording with enough tracked movement to build the model's history.

Condition recognition can report on the entire view. To include named zones,
set `CROWDGUARD_PILOT_ZONES` to a JSON file with camera IDs at the top level.
Each camera entry supplies `frame_size` and a `zones` object mapping zone names
to image polygons in source pixels. Use the same bounds and camera view as
the clip labels.

```json
{
  "west": {
    "frame_size": [1280, 720],
    "zones": {
      "Gate A": [[100, 100], [450, 100], [450, 530], [100, 530]]
    }
  }
}
```

1. In **Vision Capture**, select a held-out recording, enter its calibration
   camera ID, and select the export in **Pilot models**. Click **Replay**.
2. Review the model version, paths on the venue map, and condition labels in
   the capture panel. A completed replay records the exact bundle digest and
   recording digest. Incomplete replays cannot unlock activation.
3. With capture stopped, select **Activate** to use the reviewed version.
   CrowdGuard verifies the weights and loads the candidate before saving the
   selection. The selection persists in `pilot-state.json`.
4. After stopping capture, select **Roll back** for the task to restore the
   previous version. The first rollback for any task returns to the built-in
   pilot behavior.

Use replay data to verify the release flow. Measure accuracy and throughput
with live cameras during the final site check.

## Review and recovery

Record shadow advisories, coverage changes and camera fallback from the local dashboard and align them with staff notes. [Pilot event recording](pilot-event-recording.md)

Preview live or recorded shadow advisory payloads before connecting an approved receiver. [Shadow advisory delivery](pilot-alert-delivery.md)

The Vision Capture panel and `/api/vision/status` report processed frames, failed reads, reconnect attempts and successful reopens, and the age of the last processed frame. Counts accumulate across reconnects and reset for a new capture run or replay clip. Processing p95 uses up to 120 recent observations. For a live camera, the clock starts when the main process receives a decoded frame from the worker and ends when the observation is ready. For paced replay, it starts at the scheduled media time. Measure full camera-to-dashboard latency and hardware frame drops separately during the field test.

For recordings without a declared frame count, CrowdGuard checks the decoded frames with FFmpeg. Put `ffmpeg` on the server's PATH or set `CROWDGUARD_FFMPEG` to its executable path. If the check fails or cannot run, the dashboard reports an error. If both decoders agree, the replay is marked `unverified` because a recording cut at a valid frame boundary can still decode cleanly. Pilot verification requires a confirmed replay completion.

Live capture runs OpenCV in a local worker process. It allows up to eight seconds to open a source and two seconds for a frame. A stalled read disconnects the current session and clears its observations. CrowdGuard stops and reaps that worker before reopening the source with a fresh tracking session. An initial open that fails reports an error so the operator can retry. Local file replay keeps its decoded media clock.

| Situation | Operator and engineering check |
| --- | --- |
| Stream stops or freezes | Check that frame age rises and the dashboard marks fallback. Confirm predictions and warnings no longer present the old observation as current. Stop the capture if it fails to recover. |
| Camera is moved, resolution changes or calibration drifts | Withdraw that source from use. Repeat image-to-floor calibration and verification with independently measured check points, then start a new source session. |
| Replay is cancelled or ends | Check that prior frames expire and that restarting replay begins a new session. Confirm that elapsed wall time and video time are visible and interpreted consistently. |
| UI disagrees with staff | Record the timestamp, covered zone, observation age, relevant warning ID and staff count. Preserve only the data permitted by the trial policy. Review before any operational decisions rely on the system. |
| Edge process needs rollback | Stop capture and the server, restore the recorded code, models, and configuration, then verify the saved release fingerprint and rerun the smoke and recovery checks. [Edge release verification](edge-release.md) |

Compare held-out forecasts against persistence using the same observable area and horizon. Log missed events, false alerts, lead times, frame age, dropped frames, p95 frame-to-dashboard latency, peak VRAM and peak resident memory. Measure one camera first and repeat under realistic load before expanding. Set thresholds and decide how operators will compare current conditions with staff measurements before the trial. Connecting venue alerting or gate-control systems is a separate deployment step.
