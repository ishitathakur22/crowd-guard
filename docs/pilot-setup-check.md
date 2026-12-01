# Check the local shadow-pilot setup

Run the preflight in the edge environment using the venue layout and priority-ordered registry intended for the pilot. Agree on the maximum check-point RMSE for the site before running the check. Use `--count-gate` for each gate where the pilot will independently count crossings. [Registry configuration](multi-camera.md#configure-the-server)

```powershell
New-Item -ItemType Directory -Force reports
.\.venv\Scripts\python.exe scripts/check_pilot_setup.py --venue C:\pilot\venue.json --registry C:\pilot\cameras.json --max-calibration-rmse-m 0.25 --count-gate entry-west --out reports/pilot-setup.json
```

The command uses the venue and registry loaders from the running server. It checks calibration revisions, independent projection error, and walkable coverage for each camera. When the pilot configures measured arrivals or a fitted physics profile, pass the same files with `--arrival-profile` and `--physics-profile`. The arrival profile may name a subset of the venue's gates. Check the default or unconfigured status for any profile omitted from the command.

For a camera with metric depth, add `--metric-depth north C:\pilot\north-depth.json`. Repeat the option for other registry cameras, or use `--calibration C:\pilot\north.json` in place of `--registry` for one camera. Use `--metric-depth-device cuda:0` to require a working CUDA provider, or keep the default `auto` to compare devices. The same bounded worker used by live capture probes the pinned model with a synthetic tensor and confirms the calibration binding. The report records the camera ID, frame size, calibration revision, model digest, requested and selected device, and available warm timings. Use the held-out floor comparison to measure depth accuracy. [Metric depth configuration](pilot-metric-depth.md#configure-live-comparison)

The output distinguishes a crossing covered by one or more individual cameras from a crossing that depends on the combined coverage and a track handoff. An unrecognized or uncovered requested gate fails the check. Omit `--count-gate` to leave all gates unevaluated. [Independent gate counts](venue-validation.md#check-arrivals-with-independent-gate-counts)

Omit `--out` to read the JSON report from standard output. Choose a new report path for each run. A failed or incomplete check still writes the report when the configuration files can be evaluated.

| Exit code | Result |
| --- | --- |
| `0` | The selected configuration checks passed. |
| `1` | At least one camera exceeded the RMSE limit, had no walkable coverage, or a requested gate failed its coverage check. |
| `2` | The command, configuration files, or output path could not be used. |
| `3` | No check failed and at least one camera lacks independent check points. |

Use a passing report to proceed to the synthetic pilot rehearsal. Validate actual counting, handoff accuracy, and sustained capture performance during the field trial. [Synthetic rehearsal](pilot-rehearsal.md)

When staff will take headcounts, export the footprint from the same venue and camera registry before the trial. [Staff counting area](pilot-staff-coverage.md)
