# Check recorded pilot results against acceptance targets

Use the `report.json` from `scripts/run_pilot.py`. Agree on the targets before evaluating the held-out recording. The check covers the reported observations, annotation coverage, and selected forecast horizons from that run.

Save an explicit target file under `study/`. These example values illustrate the format. Choose the horizons and limits for your study.

```json
{
  "horizons_sec": {
    "60": {
      "forecast": {
        "min_paired_samples": 12,
        "min_density_skill_vs_persistence": 0.10,
        "min_occupancy_skill_vs_persistence": 0
      },
      "warnings": {
        "min_future_reference_cuts": 12,
        "min_fully_sampled_cuts": 10,
        "min_observed_breach_cells": 5,
        "min_matched_alert_cells": 3,
        "max_missed_alert_cells": 2,
        "max_false_alert_cells": 2,
        "min_median_lead_time_sec": 15
      }
    }
  }
}
```

Each horizon can have either or both groups. Include only the criteria agreed for that horizon. Skill is `1 - model error / persistence error` over the same paired samples. A target of `0.10` requires at least 10% lower error. An absent skill or zero persistence error leaves the skill check without a decision.

Warning counts refer to cell-cut pairs across the window through that horizon. A cell can appear at several cuts. Missed alerts are scored where the future annotations show a breach. False alerts are scored only for fully sampled cuts. Unverified alerts are displayed separately. The median lead time uses matched alerts and measures seconds from the issue time to the first annotated breach. Each metric needs its corresponding reference evidence. A minimum sample count can raise that evidence requirement. [Congestion warning score definitions](venue-validation.md#read-the-congestion-warning-scores)

```powershell
python scripts/check_pilot_report.py --report pilot-results/report.json --targets study/pilot-targets.json --out pilot-results/acceptance.json
```

Use a new output path for each decision. Omit `--out` to read the decision JSON on standard output. The output records the input SHA-256 hashes, per-horizon evidence counts, and each target with its evaluated value and status.

| Exit code | Result |
| --- | --- |
| `0` | All selected criteria passed for the recorded replay. |
| `1` | At least one criterion failed with sufficient evidence. |
| `2` | The inputs, command, or output path could not be used. |
| `3` | The report lacked the evidence to decide at least one criterion. |

When a report has both failed and insufficient criteria, the combined decision is `fail` and the output retains each criterion's status. Threshold checks are inclusive. Review venue readiness and real-time performance separately with the field trial. [Edge pilot runbook](edge-pilot.md#review-and-recovery)

Collect this decision with the setup, rehearsal, and staff review reports for the pilot review. [Pilot evidence index](pilot-evidence.md)
