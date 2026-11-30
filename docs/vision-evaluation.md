# Evaluate detection and tracking on local footage

Use an independently annotated clip to measure person detection and track identity. Export every frame in order as images named `000001.jpg`, `000002.jpg`, and so on. Record the total number of frames and annotate all people in those frames using the same image coordinates. In the reference CSV, write `frame,id,left,top,width,height` with no header and with 1-based image coordinates. Give each person a stable positive ID across frames. A frame with no rows represents an annotated frame with no people.

The scorer also accepts the nine-column MOT reference layout when every supplied row is a marked pedestrian. Use TrackEval and the official protocol for public MOTChallenge scores with excluded annotations or distractors.

Run the commands with the edge environment active. This example uses a 300-frame clip.

```powershell
python scripts/export_vision.py mot --images study/img1 --detect-only --out study/detections.txt
python scripts/eval_vision.py --reference study/reference.txt --predictions study/detections.txt --frames 300 --detection-only --out study/detection-report.json
python scripts/export_vision.py mot --images study/img1 --out study/tracks.txt
python scripts/eval_vision.py --reference study/reference.txt --predictions study/tracks.txt --frames 300 --out study/tracking-report.json
```

Precision and recall use a one-to-one assignment in each frame at an intersection-over-union threshold of 0.5. Set `--iou` to change the threshold. IDF1 uses a single assignment of predicted track IDs to reference person IDs across the clip. A stationary person whose track is repeatedly assigned new IDs can have high detection recall and low IDF1. The report includes counts, SHA-256 input fingerprints, and `null` for rates with zero denominator.

The tracking report also includes `clear_mot` counts and MOTA. The frame assignment gives priority to continuing eligible track matches. An identity switch compares each match with the last match for that reference person, even after a gap. MOTA subtracts false positives, false negatives, and identity switches from the reference count and divides by that count. With zero reference boxes it is `null`. [TrackEval CLEAR implementation](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/clear.py)

For a model comparison, use the same fully annotated frames, threshold, and export mode for all checkpoints. Keep the reference and exports in the approved trial directory.
