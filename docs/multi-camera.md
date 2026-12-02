# Multi-camera shadow mode

Use one camera publisher per fixed view. Register each calibration against the same measured venue grid. Each calibration records a unique camera ID, image size, measured correspondences, and the visible floor polygon in that venue's coordinates. Use the same calibration file on the publisher and server so their revisions agree. [Camera calibration guide](edge-pilot.md#calibrate-a-fixed-camera)

## Configure the server

Save a registry JSON file with the calibration files listed in overlap priority order. Relative paths are resolved from the registry file. The server checks every calibration against the configured venue when it starts.

```json
{
  "cameras": ["north.json", "south.json"]
}
```

Set `CROWDGUARD_VISION_TOKEN` to the same bearer token in the server and publisher environments. Keep the token out of Git. Start the server with the venue layout and registry configured. This example keeps the server and both publishers on one machine.

```powershell
$env:ENABLE_VISION = '1'
$env:CROWD_VENUE_LAYOUT = 'C:\pilot\venue.json'
$env:CROWDGUARD_CAMERA_REGISTRY = 'C:\pilot\cameras.json'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --no-proxy-headers
```

Registry mode enables shadow mode and runs without loading detector weights on the server. Open `/static/index.html` from the server's machine. The Observation panel displays camera status and the combined measured floor coverage. `/api/vision/status` includes each configured camera's calibration revision, age, covered cells it owns, and people counted in those cells.

Publishers with metric depth enabled send the mode, selected device, and recovery counters with their observations. The dashboard shows a depth summary on each reporting camera's row. The API exposes the counters at `cameras[].observation.metric_depth`. The server ties depth health to the accepted camera session and removes it when that observation expires or disconnects. [Publisher depth configuration](pilot-metric-depth.md)

Check the registry geometry before starting the publishers. The command and `/api/vision/calibration` report covered and uncovered walkable cells, plus overlap or shared edges for each pair of views. Gaps in coverage describe the grid and guide where to place test crossings.

The `gates` list shows which cameras cover each counting line and the floor half a metre to either side. `union_covers_crossing` is true when the combined views cover all sampled points. An empty `cameras_covering_crossing` list with a covered union identifies a crossing that depends on a handoff. Confirm its count against independent tallies during the pilot.

```powershell
.\.venv\Scripts\python.exe scripts/check_camera_registry.py --venue C:\pilot\venue.json --registry C:\pilot\cameras.json
```

## Start publishers

Run these commands in separate terminals with the project edge environment and token available in each. Use the actual device index for each camera, or pass an RTSP or HTTP stream URL as `--source`.

```powershell
.\.venv\Scripts\python.exe scripts/publish_camera.py --calibration C:\pilot\north.json --source 0 --server http://127.0.0.1:8001
.\.venv\Scripts\python.exe scripts/publish_camera.py --calibration C:\pilot\south.json --source 1 --server http://127.0.0.1:8001
```

The publishers run person detection and ByteTrack and send calibrated positions and timestamps. Video decoding and inference stay with each publisher. When deploying on multiple machines, synchronize their clocks and use an HTTPS observation endpoint so that credentials and observations are encrypted in transit. The publisher accepts HTTP for loopback destinations on the same machine. For your own publisher, use the existing bearer-authenticated `POST /ingest/vision` frame format and send `DELETE /ingest/vision/{session_id}?camera_id={camera_id}` when that stream closes. [Observation request format](edge-pilot.md#calibrate-a-fixed-camera)

When delivery is temporarily unavailable, the publisher backs off from 0.5 seconds up to 8 seconds and resumes with a newly captured observation. The server can expire the last frame during the interruption. Check the publisher terminal if authentication, calibration, or certificate verification stops delivery.

## Review overlap and recovery

Each walkable floor cell is assigned to its highest-priority fresh camera. Only the owner's detections contribute in that cell, including an explicit empty detection frame. When an owner stops or expires, the next fresh camera covering that cell takes over. Cells with no fresh calibrated view fall back to the simulation.

Exercise the handoff, expiry, recovery, and shadow controls from a temporary server before connecting cameras. [Synthetic shadow-pilot rehearsal](pilot-rehearsal.md)

## Follow a track across views

The server associates camera-local ByteTrack IDs with venue IDs such as `venue_1`. Turn on **Labels** in the dashboard to see them. In the API, `real_agents[].track_id` is the venue ID, while `camera_id` and `camera_track_id` identify the current contributing detection. The same venue ID can transfer to another view, and two linked detections contribute a single person to occupancy.

Matching uses calibrated floor positions and capture times. Simultaneous matches need shared coverage evidence, positions within 0.55 m and timestamps within 0.25 seconds. A sequential handoff can link a recent track across a short gap of up to 1.5 seconds when the displacement is plausible. A wall on the direct segment or competing matches blocks the link. Venue IDs live in server memory and restart with the process.

Use synchronized, independently labeled footage to measure retention, identity switches and missed handoffs when the field study is ready. [Handoff validation](handoff-validation.md)

Use the single-camera server configuration without a registry to access the built-in webcam, video replay, and optional SmolVLM2 scene descriptions. Multi-camera shadow mode exercises the external publishers and the shared observation feed.
