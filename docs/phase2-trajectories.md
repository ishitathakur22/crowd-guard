# Phase 2 trajectory validation

The offline fit measures where people move over a short horizon. It needs annotations from independently recorded scenes. Use a geometry file and exit events when measurements are available. The Lyon adapter preserves the source sampling rate and locations for public data. [Lyon protocol and preview results](venue-validation.md#lyon-measured-trajectory-protocol)

## Prepare independent scenes

Assign each recording to training or held-out evaluation before fitting. Set the same `capture_group` on every clip from one underlying recording. Use a shared location group when evaluating how a calibration transfers to other venues. The loader rejects a group appearing in both partitions. It also checks for identical parsed tracks at the same frame rate across the partition, even when the files use different row orders.

## Choose initialization before scoring

The default initial velocity uses the cut frame and the preceding frame, as in the Lyon preview. To reduce position noise at higher sampling rates, choose `--velocity-history-sec` from the training data or the capture setup before scoring. The fitter then estimates velocity from the slope of the contiguous positions ending at the cut, up to the selected duration. Gaps end the history. The baseline and both Social Force Model profiles use the same initial velocities.

```powershell
python scripts/prepare_lyon.py --input .\lyon-originals --output .\lyon-converted
python scripts/fit_sfm.py .\lyon-converted\manifest.json --seed 1337 --horizon-seconds 2 --window-limit 16 --iterations 5 --output .\reports\lyon-fit.json
```

## Inspect interaction support and held-out errors

- The report counts each observed frame and pair once per scene across overlapping windows. It identifies close encounters, close side or rear encounters, overlaps and people near mapped walls. The close cutoff uses three decay lengths of the widest candidate repulsion range from the nominal contact separation.
- The fitter holds repulsion strength and range at their defaults when the training windows contain neither a close pair nor a person near a mapped wall. An angular fit requires a close side or rear encounter in training windows. A contact fit requires a scene marked as contact-measured with an observed pair inside the modeled contact separation. These checks screen for data that can inform a fit. More observations across distances, relative headings and movement patterns are needed to judge whether individual parameters are stable.
- Compare the default, fitted and constant-velocity results by scene and using the sample-weighted held-out totals. ADE averages errors across matched positions. FDE uses pairs at the horizon endpoint. A pooled FDE requires a common effective horizon. When frame rates produce different effective horizons, the per-scene report gives the FDE and horizon for each site. The counts measure matched predictions and annotations, and overlapping windows can include the same pedestrian. Empty predictions or unobserved endpoints contribute no pairs.

The published Lyon previews reproduced the prior six-site fit exactly on 390 readings. Each sampled frame had one pedestrian. The fitter kept the interaction parameters at their defaults and needed 30 objective evaluations compared with 50 before the evidence checks. The pooled held-out ADE was 0.345 m for default physics, 0.382 m for fitted physics and 0.167 m for constant velocity. A dense multi-person evaluation requires the original trajectory files or an equivalent scene-split dataset. [Published data](https://doi.org/10.5281/zenodo.4527462)
