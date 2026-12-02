# Rehearse the local shadow pilot

Run the rehearsal from the repo root with the edge Python environment selected. The registry uses OpenCV to resolve the synthetic calibrations. The rehearsal runs without camera devices, clips, or model downloads.

```powershell
python scripts/smoke_pilot.py --out reports/pilot-rehearsal.json
```

Omit `--out` to print the result only. Choose a new report path for each run. Run it after edge setup or a rollback to exercise the same checks on that code version.

The rehearsal starts a registry-mode server on a temporary loopback port and uses two synthetic observation publishers. It uses a temporary venue, token, and backend data directory so your pilot configuration and activity history stay local to the deployed pilot. It checks the following over the HTTP and WebSocket interfaces.

- Two views of the same pedestrian count once. The venue track ID persists when the south view takes over from the north view.
- After the last camera goes stale, the map drops the expired observation and its forecast. Fresh empty frames restore coverage and a measured count of zero.
- Publisher depth health reaches the dashboard stream and status API and clears when that camera disconnects.
- Gate close and diversion requests return shadow status, and an attempt to enable Autopilot leaves it disabled.

The rehearsal stops its server and removes the temporary files before it exits. The optional JSON includes the declared synthetic source and the checks that passed. A failed check exits with an error and leaves any earlier report intact. Use the measured pilot to establish tracking accuracy and sustained performance. [Edge pilot runbook](edge-pilot.md)
