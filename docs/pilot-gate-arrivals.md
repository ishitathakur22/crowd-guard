# Build a measured gate-arrival profile

Use inward crossings counted independently for each gate on the measured venue layout. Save training counts as a JSON list under `study/`. Each row gives the gate ID, the start and end in seconds relative to the run's chosen origin, and the counted people. Zero means the gate was watched and nobody crossed inward. Leave gaps for intervals without counts.

```json
[
  {"gate_id": "west", "start_sec": 0, "end_sec": 120, "count": 84},
  {"gate_id": "west", "start_sec": 120, "end_sec": 240, "count": 106}
]
```

Save holdout counts from a separate comparable run in the same format. Align both runs to the same event phase before setting their relative times. The profile estimates a constant rate within each training window and preserves gaps between windows.

```powershell
python scripts/fit_gate_arrivals.py --venue study/venue.json --training study/gate-training.json --source training-entry --holdout study/gate-holdout.json --out study/gate-arrivals.json
```

The output records training rates as counts per interval and fingerprints the inputs. A separate holdout section scores only windows fully covered by the training intervals. It reports expected counts, signed and absolute errors, and windows with missing gate coverage or timing gaps. Omit `--holdout` to prepare the profile before a separate run is available.

Use the vetted report as `CROWD_GATE_ARRIVALS` for a local pilot or as `arrival_profile` in the replay manifest. The runtime integrates arrivals inside the configured windows. Review the holdout results for the intended venue and event phase before using the profile. [Venue validation](venue-validation.md#check-arrivals-with-independent-gate-counts)
