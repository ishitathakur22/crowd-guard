# Record scene descriptions for shadow review

When the local dashboard is showing live SmolVLM2 descriptions, opt in to saving them for operator review. Use a bounded recording window and a new JSONL path. Run the command on the same machine as the dashboard. [Enable local scene descriptions](edge-pilot.md#local-shadow-pilot)

```powershell
New-Item -ItemType Directory -Path study -Force
python scripts/record_scene_notes.py --duration-sec 120 --out study/pilot-scene-notes.jsonl
```

The recorder connects to the loopback dashboard on port 8001. Use `--port` for a different local port. It saves one machine-generated note per camera and capture timestamp. SmolVLM2's response is constrained to a JSON object with a single summary. The recorder writes that text, a camera label, and `captured_at_unix_sec`. A recording without scene updates produces an empty file.

Use the capture time to compare a note with independently recorded staff observations. Keep the notes in approved local storage under the trial's retention policy. [Staff review](pilot-staff-review.md)

For an ongoing local record in the dashboard’s Activity log, set `CROWDGUARD_LOG_SCENE_NOTES=1` in the server environment before startup. This optional setting saves each completed live note once with its capture timestamp and marks it as machine-generated. It uses the existing `backend/data/autopilot_log.jsonl` file. Include that file in the pilot’s retention review when you enable the setting. [Pilot data retention](pilot-data-retention.md)
