# Phase 2 public benchmark

## Run the supplied Zenodo ZIP

The Zenodo archive from Tordeux, Chraibi, Seyfried and Schadschneider contains four measured bottleneck runs, plus separate corridor runs. The converter verifies the published ZIP checksum and reads the four bottleneck files from the nested archive. It converts centimetres to metres and preserves the 16 fps frame clock. [Zenodo record and files](https://doi.org/10.5281/zenodo.1054017)

The benchmark fits on complete recordings at widths of 0.95 m and 1.20 m. It evaluates the 0.70 m and 1.80 m recordings as held-out width conditions. At each cut, the benchmark uses 0.25 seconds of available trajectory history to estimate initial velocity. The run uses a two-second forecast and 12 cuts per recording.

```powershell
python scripts/prepare_hermes.py zenodo-fit .\Pedestrian_Trajectories.zip --out .\zenodo-1054017-inputs
python scripts/fit_sfm.py .\zenodo-1054017-inputs\manifest.json --seed 1337 --horizon-seconds 2 --window-limit 12 --iterations 3 --velocity-history-sec 0.25 --fit-angular --output .\reports\zenodo-1054017-fit.json
```

### Measured results

The supplied ZIP matched the published checksum. The four runs contained 254,371 position rows with between 52 and 76 visible tracks at the busiest frame of each run. The two held-out runs contributed 28,138 matched positions for average displacement error (ADE) and 841 matched horizon endpoints for final displacement error (FDE). Lower error is better.

| Held-out result | Default physics | Fitted physics | Constant velocity |
| --- | ---: | ---: | ---: |
| 0.70 m opening ADE | 0.667 m | 0.306 m | 0.217 m |
| 1.80 m opening ADE | 0.499 m | 0.331 m | 0.207 m |
| Pooled ADE | 0.596 m | 0.316 m | 0.213 m |
| Pooled FDE at two seconds | 0.778 m | 0.550 m | 0.406 m |

The fit reduced training ADE from 0.654 m to 0.288 m over 30 candidate evaluations. On held-out runs it reduced ADE by 47% versus the default model. Constant velocity produced the lowest error at both held-out widths. Keep the fitted profile for offline comparison.

The optimizer selected `A=100`, `B=0.06312` m, `tau=0.20` s, mean desired speed 0.712 m/s, desired-speed standard deviation 0, and rear force weight 0.4644. The contact parameters used their defaults. The fit used padded bounds around the observations. The results measure short-horizon displacement across whole runs from the same experiment. Camera accuracy requires matching footage and calibration.

## Original HERMES archive

Use the HERMES wide-bottleneck experiment as a public reference. The archive publishes run metadata, trajectories and two views of the experiment at 16 frames per second. The trajectories store pedestrian ID, frame number and three coordinates in centimetres. Attribute the data to Seyfried, Boltes, Holl, Rupprecht and Winkens and retain the archive DOI. Follow the archive's terms for the clips and derived files. [Dataset and run metadata](https://doi.org/10.34735/ped.2009.6) · [Publisher record](https://juser.fz-juelich.de/record/1054921) · [Experiment paper](https://doi.org/10.1016/j.trpro.2014.09.005)

## Measure movement without footage

Select complete recordings from the trajectory text files. Assign each entire run to training or held-out evaluation before fitting. Keep repeats together when their metadata identifies a shared recording, and keep a bottleneck width out of training if the goal is to test transfer to that width. This experiment uses one apparatus and participant pool, so the result describes transfer between its runs.

```powershell
python scripts/prepare_hermes.py fit --train .\hermes\train-run.txt --test .\hermes\held-out-run.txt --out .\hermes-fit-inputs
python scripts/fit_sfm.py .\hermes-fit-inputs\manifest.json --horizon-seconds 2 --window-limit 16 --output .\reports\hermes-fit.json
```

The converter preserves source frames and gaps, converts planar coordinates to metres, and hashes the original files. Pass `--layouts` to include measured scene geometry. It accepts a JSON object whose keys are the run file stems and whose values are venue layout JSON paths relative to that object. Match each layout origin to the source coordinate system. Without a supplied layout, the fitter uses padded bounds around the observed coordinates and leaves walls and exits unspecified. [Trajectory fit protocol](phase2-trajectories.md)

## Score a calibrated camera replay

Choose the matching video and trajectory file for one held-out run. Use the experiment's measured geometry to create a venue grid. Establish which published trajectory frame corresponds to the first decoded frame of the clip and verify alignment again later in the clip. Keep the native 16 fps timeline. Calibrate the selected camera with measured planar correspondences and separate check points. Limit the scoring polygon to the floor area covered by the published labels. Check that the published planar positions and the detector’s projected foot points use the same coordinate convention. [Camera and pilot inputs](phase2-inputs.md)

```powershell
python scripts/prepare_hermes.py replay --trajectory .\hermes\held-out-run.txt --venue .\venue.json --first-video-frame 0 --last-video-frame 159 --out .\hermes-reference
python scripts/prepare_pilot.py init .\pilot.json
```

The frame numbers above illustrate a ten-second clip. Supply the verified inclusive frame range for your clip. In the pilot manifest, point `annotations` to `hermes-reference/annotations.jsonl`, use the corresponding video and calibration, and set `headcounts` to `null` if no independent manual totals are available. Set the cuts and horizons within the time spanned by the labels. Missing source frames remain unannotated. Use independent staff counts if a later venue pilot needs validation of ingress.

```powershell
python scripts/prepare_pilot.py check .\pilot.json
python scripts/run_pilot.py .\pilot.json --out .\reports\hermes-camera
```

The execution host could reach the archive listing through web search but could not resolve the archive download host locally. The converter and both integration paths were verified with test fixtures. Camera and trajectory accuracy scores require the published files.
