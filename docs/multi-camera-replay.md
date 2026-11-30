# Replay synchronized camera observations

Use this workflow to exercise registry coverage, camera handoffs, and fallback with previously exported floor positions. The replay reads the JSONL exports into memory and publishes them at their aligned media times. It runs without opening the source clips or loading detector weights.

## Prepare one export per view

Use the registry’s exact calibration file for each export. `scripts/export_vision.py observations` records the camera ID and SHA-256 hashes of the calibration and clip. The replay verifies the calibration hash and checks that each export has a consistent clip fingerprint. Keep the exports and manifest in approved local storage. A `study` directory at the repository root is ignored by Git. [Export instructions](edge-pilot.md#export-evaluation-inputs)

Create `study/replay.json`. Observation paths are relative to the replay manifest. Add `offset_sec` to each view’s `timestamp_sec` to put it on the common timeline. A positive offset delays that view relative to the others, and a negative offset advances it. Playback starts at the earliest aligned observation. A registered camera left out of the manifest stays inactive.

```json
{
  "streams": {
    "north": {"observations": "north.jsonl", "offset_sec": 0},
    "south": {"observations": "south.jsonl", "offset_sec": 0.25}
  }
}
```

## Run on a dedicated local server

Start a fresh registry-mode shadow server with the matching venue and camera registry on `127.0.0.1`. Use a separate port from any live deployment and keep live publishers disconnected. Set `CROWDGUARD_VISION_TOKEN` to the same token in both terminals. [Registry startup](multi-camera.md#configure-the-server)

```powershell
python scripts/replay_cameras.py --venue study/venue.json --registry study/cameras.json --manifest study/replay.json --port 8002
```

The replay checks all input files, the server’s ordered camera IDs and calibration revisions, and that every registered source is idle before publishing. It opens a fresh session for each view and ends it after the final frame’s interval, capped at half a second. The other views continue on their own schedule. An interruption or failed upload closes the sessions already opened. Restart the server before comparing independent runs if the comparison needs clean forecast and tracking history.

Open the dashboard on the same port to see individual camera status and venue IDs. To collect a trace for comparison with independent annotations, start the handoff recorder on that port before playback. [Record and score handoffs](handoff-validation.md)

The replay prints its Unix start time and first aligned timestamp. To map a recorded capture time back to the original clip, subtract the printed Unix start, add the first aligned timestamp, then subtract the view’s `offset_sec`.
