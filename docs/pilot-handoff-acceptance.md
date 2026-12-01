# Check handoffs against pilot targets

Agree on the labeled sample count and outcome limits before scoring. Choose the camera directions where staff will collect handoff labels. The report uses handoffs counted under the scorer's distance and transition gap settings. [Handoff scoring](handoff-validation.md)

Save the targets as `study/handoff-targets.json`. This example shows an overall decision and a separate north-to-east decision. Each direction has its own minimum sample count and outcome targets.

```json
{
  "overall": {
    "min_reference_handoffs": 30,
    "min_retention_rate": 0.9,
    "max_missed_handoffs": 2,
    "max_identity_switches": 1
  },
  "by_camera_direction": [
    {
      "from_camera": "north",
      "to_camera": "east",
      "min_reference_handoffs": 10,
      "min_retention_rate": 0.8
    }
  ]
}
```

Include overall targets, directional targets, or both. Retention is the fraction of labeled handoffs that kept their ID. Miss and switch limits use counts. A scope with outcome targets and no explicit minimum requires at least one labeled handoff. Directions below the sample floor report `insufficient_data`, including directions absent from the scored report.

```powershell
New-Item -ItemType Directory -Force reports
python scripts/check_handoff_report.py --report study/handoffs.json --targets study/handoff-targets.json --out reports/handoff-acceptance.json
```

The output records observed counts, evidence requirements, each criterion's decision, and fingerprints of both inputs. All criteria are inclusive. A failed criterion determines the overall decision, including when another direction has insufficient evidence. The program exits with `0` for pass, `1` for fail, `3` for insufficient data, and `2` for invalid input or an unusable output path. Omit `--out` for standard output.
