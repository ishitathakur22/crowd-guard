# Score cross-camera handoffs offline

## Record predictions

Use synchronized observation exports to repeat a handoff with a local registry server. [Multi-camera replay](multi-camera-replay.md)

With the local CrowdGuard server running in camera registry mode, use the edge environment to record a bounded interval of fused tracking snapshots.

```powershell
New-Item -ItemType Directory -Path study -Force
python scripts/record_handoffs.py --duration-sec 60 --out study/fused.jsonl
```

The recorder reads the loopback dashboard feed on port 8001. Use `--port` if the local server uses a different port. Choose a new output path for each recording. The recorder saves one row per fresh aggregate sequence it receives. Each row contains the cameras' capture timestamps and the published camera IDs, venue track IDs, and floor positions.

`timestamp_sec` is the recorder timeline in seconds since its first exported snapshot. `camera_timestamps_sec` maps each fresh camera ID to the original Unix capture time for its contributing frame. Use those camera capture times to find the source frames in timestamped footage. Copy the recorder's exact `timestamp_sec` into the corresponding reference row.

## Annotate and score

Prepare independently annotated pedestrian foot positions in the common venue grid. Use one uninterrupted tracking run and record the same timeline in both files. Each line contains one snapshot in increasing `timestamp_sec` order. A reference person has one label per timestamp, including in overlap. Use the camera that owns their floor cell under the configured priority and freshness policy.

The reference uses a stable `person_id` across views. These two rows describe a handoff from north to east.

```jsonl
{"timestamp_sec":10.5,"people":[{"camera_id":"north","x":2.3,"y":1.0,"person_id":"ref-1"}]}
{"timestamp_sec":11.0,"people":[{"camera_id":"east","x":2.8,"y":1.2,"person_id":"ref-1"}]}
```

The prediction uses the venue-level `track_id` and the camera ID of the published observation. Use `null` for an untracked detection.

```jsonl
{"timestamp_sec":10.5,"people":[{"camera_id":"north","x":2.4,"y":1.1,"track_id":"venue_1"}]}
{"timestamp_sec":11.0,"people":[{"camera_id":"east","x":2.9,"y":1.3,"track_id":"venue_1"}]}
```

A labeled empty snapshot uses `"people":[]`. Omit timestamps without reference annotations. Store test clips, annotations, and output reports in your local study folder. Run the scorer using the project's edge environment.

```powershell
python scripts/eval_handoffs.py --reference study/reference.jsonl --predictions study/fused.jsonl --distance-m 0.5 --max-transition-gap-sec 2 --out study/handoffs.json
```

The scorer matches foot positions one-to-one within each camera and timestamp. A reference handoff occurs when successive labels for one person change cameras within the specified gap. It retains the ID when both predictions share an ID, records an identity switch when their IDs differ, and records a miss when either predicted ID is unavailable. The report includes retention by camera direction and counts predicted IDs associated with more than one reference person. Missing prediction snapshots contribute misses, and the report counts prediction timestamps outside the annotation timeline. The retention rate is `null` when the reference has no eligible handoffs.

Compare the scored report with agreed minimum sample counts and outcome targets for the pilot. [Handoff acceptance](pilot-handoff-acceptance.md)
