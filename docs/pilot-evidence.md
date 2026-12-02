# Index the pilot evidence

Use the evidence index to review local reports from the same pilot together. Supply the JSON reports from the synthetic rehearsal, setup preflight, replay acceptance check, and staff headcount review. Each input is optional. [Synthetic rehearsal](pilot-rehearsal.md) · [Setup preflight](pilot-setup-check.md) · [Replay acceptance](pilot-acceptance.md) · [Staff headcount review](pilot-staff-review.md)

```powershell
New-Item -ItemType Directory -Force reports
python scripts/summarize_pilot_evidence.py --rehearsal reports/pilot-rehearsal.json --preflight reports/pilot-setup.json --replay-acceptance pilot-results/acceptance.json --staff-review reports/pilot-staff-review.json --out reports/pilot-evidence.json
```

Omit `--out` for standard output. Use a new report path when saving the JSON. The index records the SHA-256 of each report and includes aggregate coverage, evidence counts per horizon, and matched and unmatched staff sample totals. Use each source report to investigate detailed results and confirm its scope.

If the pilot includes a staff advisory comparison, pass its report with `--advisory-review reports/pilot-advisory-review.json`. The index includes counts of watched windows and advisory outcomes.

Use `--coverage-review reports/pilot-coverage.json` to include time by observation status and gaps in the recording. Use `--handoff-acceptance reports/handoff-acceptance.json` to include aggregate handoff counts, the decision, and the number of camera directions in each decision state. Both sections appear when their reports are supplied. [Coverage review](pilot-coverage-review.md) · [Handoff targets](pilot-handoff-acceptance.md)

Use `--metric-depth-review reports/metric-depth.json` to include held-out sample counts and paired RMSE for homography and metric depth. The index includes the report hash and aggregate scores. Review the full source report for projection failures and excluded samples. [Metric depth evaluation](pilot-metric-depth.md#score-held-out-floor-positions)

Use `--relay-health reports/live-advisory-health.json` to include a relay health snapshot. It records whether the relay used preview or send mode, the connection state, and the delivery counters at the report timestamp. The index labels a shutdown with pending delivery `incomplete`. [Relay health report](pilot-alert-delivery.md)

Use `--retention-review reports/pilot-retention.json` to include retained, due soon, expired, and missing totals, with counts by category. The index flags categories with no listed artifacts and includes only aggregate results and the report fingerprint. [Retention review](pilot-data-retention.md)

The index reports each source separately. Standard report slots show `missing` when omitted. Optional sections appear when supplied. A preflight or replay decision can be `passed`, `failed`, or `insufficient_data`. The rehearsal produces a report after a successful synthetic run. Staff reviews report `compared` or `insufficient_data`, according to the evidence available. The command exits with `0` when it emits a summary and `2` for invalid input or an unusable output path. Review field performance using the trial's agreed measurements. [Edge pilot runbook](edge-pilot.md#review-and-recovery)
