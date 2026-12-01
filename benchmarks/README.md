# Measurement baselines

This directory contains archived reports and recordings. New generated reports
are ignored by Git unless added explicitly. The measurements below record each
stage of the optimisation work.

Everything is seeded (`CROWD_SEED`, default `1337`), so a row is reproducible on any
machine, and a change in a number means a change in the code rather than a different
draw of the dice.

## Regenerating

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install numpy pydantic pytest

:: correctness
.venv\Scripts\python.exe -m pytest tests -q

:: latency, per stage, across crowd sizes
.venv\Scripts\python.exe scripts\bench.py --agents 50 200 500 1000 --reps 10

:: ground truth, then accuracy against it
.venv\Scripts\python.exe scripts\record_trajectory.py --cuts 60 120 180 --horizon-minutes 15
.venv\Scripts\python.exe scripts\eval_forecast.py
.venv\Scripts\python.exe scripts\eval_forecast.py --model particles --label part

:: speed-density comparison and simulation checks
.venv\Scripts\python.exe scripts\eval_fundamental.py
.venv\Scripts\python.exe scripts\checks.py speed
```

A tick represents 0.5 simulated seconds, so holding 1x speed means finishing a tick
within **500 ms** of real time. "Headroom" is that budget divided by the measured
tick.

Run the recorder in the background and never alongside `bench.py`, or the latency
numbers will include contention.

## Forecast and physics timing

Compared with `7a5f91f` on the same Windows machine using synthetic crowds,
seed `462`, and `OPENBLAS_NUM_THREADS=1`. Trials alternated which version ran
first. Values are median milliseconds.

| Agents | Physics substep before → after | 15-minute demo forecast before → after |
| ---: | ---: | ---: |
| 200 | 2.21 → 1.94 | 143.94 → 116.45 |
| 500 | 11.24 → 9.78 | 143.47 → 114.88 |

Force vectors, integrated positions, forecast grids, snapshots, and warnings
matched exactly across the paired runs. Whole-tick timing was similar. The
benchmark measures simulation on synthetic inputs. Real-camera measurements
remain a separate pilot task.

---

## Corrected replay baseline

The current scorer uses the saved post-tick time at each cut. For archived
recordings it reconstructs that time from the sample index, so the three cuts
are 60.5, 120.5 and 180.5 seconds. It also restores the hotspot's one-cell
passage, which the earlier evaluator rebuilt as a four-cell passage.
Forecast scores cover walkable cells. Breaches use the same radius-one local mean
and 2.17 people/m² threshold as the forecasting engine, on matching future
snapshots.

| Archived simulation replay | Continuum MAE | Persistence MAE | Continuum busy-cell MAE | Persistence busy-cell MAE | Matched new breach cells | Missed new breach cells |
|---|---:|---:|---:|---:|---:|---:|
| Default, 15 minutes | 0.065 | 0.095 | 0.970 | 0.762 | 0 | 0 |
| Hotspot, 10 minutes | 0.671 | 0.519 | 1.496 | 0.963 | 0 | 271 |

The archived hotspot report listed overall MAE of 0.653 and busy-cell MAE
of 1.526. Geometry, the forecast implementation and the scoring method changed
since that report. For the corrected hotspot replay, four ensemble replicates
assigned zero exceedance across 3,441 walkable cell-cut pairs. The observed
breach rate was 8.08%, the Brier score and calibration error were both 0.0808,
and Brier skill against the observed base rate was −0.0879. The constant
ensemble score gives no information about where breaches occurred.

Reproduce the corrected scores without overwriting the archived reports.

```cmd
python scripts/eval_forecast.py --scenario default --label default_corrected
python scripts/eval_forecast.py --scenario hotspot --label hotspot_corrected
python scripts/eval_reliability.py --scenario hotspot --replicates 4 --label corrected
```

New v2 recordings save the grid, gates, exits, forecast settings and the
timestamps that were actually sampled. Add `--tracks` to either recorder to
include stable pedestrian IDs, positions, radii and confirmed simulated exits.
The forecast report uses those tracks for reference nearest-neighbour distances,
overlap rates and cumulative exit counts. The trajectory fitting harness
reports person-level displacement errors where both predictions and reference
positions have stable IDs. Venue replay against independent annotations uses
`scripts/eval_venue.py`.

---

## Short-horizon forecast recalibration

The continuum forecast drains the synthetic hotspot faster than the simulation.
The experimental `causal_trend` comparator averages the recent spatial density
and estimates the change in total occupancy from two trailing 30-second windows.
It projects that change with a 180-second exponential decay and limits the
multiplier to 0.5–2.0. Insufficient or stale history falls back to the cut
density. Every input sample is at or before the cut. The live engine continues
to use continuum forecasting.

Seed 1337 and the archived scenes are development data. Separate recordings
used seeds 20270117 for default and 20270203 for hotspot with fixed cuts at
60, 120 and 180 seconds. All comparisons below pair the same three cuts with
60-, 120- and 180-second forecasts, giving nine rows per scene. Rows share an
underlying recording, so the averages describe these replays rather than
independent trials. Each entry is all-cell, busy-cell and local-density MAE in
people/m². Busy cells have at least 0.5 people/m² in the reference and local
density uses the radius-one mean.

| Replay | Continuum | Causal trend | Persistence |
|---|---:|---:|---:|
| Default development | 0.077 / 0.988 / 0.055 | 0.091 / 0.781 / 0.062 | 0.097 / 0.774 / 0.070 |
| Hotspot development | 0.565 / 1.440 / 0.495 | 0.320 / 0.704 / 0.177 | 0.339 / 0.767 / 0.180 |
| Default holdout | 0.066 / 0.950 / 0.049 | 0.078 / 0.852 / 0.052 | 0.087 / 0.764 / 0.061 |
| Hotspot holdout | 0.469 / 1.294 / 0.384 | 0.385 / 0.745 / 0.255 | 0.386 / 0.787 / 0.237 |

The hotspot holdout shows lower busy-cell error with the trend forecast. Its
local-density error is higher than persistence, and persistence has the lowest
busy-cell error on both default replays. The holdout supports comparisons
through 180 seconds.

The original 10-minute development hotspot had 271 new breach cell-cut pairs
at the minute samples. Continuum missed all 271. Trend matched 66, missed 205
and flagged 97 additional cells. No new hotspot breaches appeared at the
holdout's minute samples. Checking the native 0.5-second recording detected
47 new cell-cut crossings in that holdout. Trend matched four, missed 43 and
flagged 16 additional cells. Continuum and persistence missed all 47. This
counts spatial matches per cut. Forecast time of arrival is scored separately
from whether the right cell was identified. These mixed synthetic results
support keeping trend as an offline comparator for venue validation.

To regenerate the reserved replays and reports, use a directory separate
from the archived benchmarks.

```bash
python scripts/record_trajectory.py --scenario default --seed 20270117 --cuts 60 120 180 --horizon-minutes 3 --out .venv/forecast-holdout
python scripts/record_hotspot.py --seed 20270203 --cuts 60 120 180 --minutes 6 --horizon-minutes 3 --out .venv/forecast-holdout
python scripts/eval_forecast.py --replay-dir .venv/forecast-holdout --out .venv/forecast-reports --scenario default --model continuum --partition holdout --label default-continuum --max-offset-sec 180
python scripts/eval_forecast.py --replay-dir .venv/forecast-holdout --out .venv/forecast-reports --scenario default --model causal_trend --partition holdout --label default-trend --max-offset-sec 180
python scripts/eval_forecast.py --replay-dir .venv/forecast-holdout --out .venv/forecast-reports --scenario hotspot --model continuum --partition holdout --label hotspot-continuum --max-offset-sec 180
python scripts/eval_forecast.py --replay-dir .venv/forecast-holdout --out .venv/forecast-reports --scenario hotspot --model causal_trend --partition holdout --label hotspot-trend --max-offset-sec 180
```

Use `--replay-dir benchmarks --partition development` for the archived
scenes. Omit the maximum offset to reproduce the original 10- and 15-minute
development scores. Each report records checksums, matched sample counts and
both breach protocols.

## Controlled speed–density calibration

The original transient experiment launches the crowd from one side and samples
the moving, draining group. It still measures a 0.012 m/s speed drop with
default parameters, versus 0.409 m/s on the Weidmann curve. The controlled
experiment measures signed forward displacement and occupancy in a fixed
corridor section after warm-up. We fit repulsion range `B` and the weight
applied to social repulsion behind each agent. Contact forces retain their
original parameters.

The candidate selected on the 5 m training corridor uses `B=0.18` and
`rear_force_weight=0.75`. Both held-out corridor runs pass the original
speed-drop criterion. RMSE to Weidmann is in metres per second.

| Corridor | Seed | Default RMSE | Candidate RMSE |
|---|---:|---:|---:|
| 5 m training corridor | 1337 | 0.440 | 0.082 |
| 4 m holdout corridor | 2027 | 0.425 | 0.062 |
| 6 m holdout corridor | 721 | 0.411 | 0.091 |

```bash
python scripts/eval_fundamental.py --protocol legacy --profile default --strict --out .venv/fundamental-results
python scripts/eval_fundamental.py --fit-corridor --strict --out .venv/fundamental-results
```

The legacy strict command exits with status 1 and preserves the original
failure. The controlled fit reports performance on both holdout widths.
The live engine retains its existing physics defaults. The candidate's results
describe simulated corridors scored against the reference curve.

---

## 1. Latency

Seed 1337, Python 3.12.10, Windows.

### Before optimisation

| agents | SFM/tick | reroute | forecast 15 min | `get_state()` | **full tick** | headroom |
|---|---|---|---|---|---|---|
| 50 | 44 ms | 143 ms | ~1956 ms | 1.1 ms | **65 ms** | 7.7x |
| 200 | 592 ms | 716 ms | 1133 ms | 3.2 ms | **609 ms** | 0.82x |
| 500 | 1803 ms | 455 ms | 1180 ms | 12.0 ms | **2051 ms** | 0.24x |
| 1000 | 7807 ms | 502 ms | 1376 ms | 22.9 ms | **6633 ms** | 0.08x |

### After optimisation

| agents | SFM/tick | reroute (cached) | forecast 15 min | `get_state()` | **full tick** | headroom |
|---|---|---|---|---|---|---|
| 50 | 3.28 ms | 0.25 ms | 178 ms | 0.42 ms | **8.3 ms** | 60.4x |
| 200 | 11.51 ms | 1.15 ms | 181 ms | 1.79 ms | **17.0 ms** | 29.4x |
| 500 | 56.32 ms | 2.35 ms | 178 ms | 5.42 ms | **57.0 ms** | 8.8x |
| 1000 | 226.21 ms | 3.89 ms | 173 ms | 19.21 ms | **199.6 ms** | 2.5x |

The engine now holds real time at 1 000 agents. Before, it fell behind its own clock
above roughly 200 — which is below the 220-agent prefill the dashboard does on first
connect.

What each change bought, at 200 agents:

| stage | before | after | factor |
|---|---|---|---|
| Physics, all substeps/tick | 313 ms | **11.5 ms** | ~27x |
| Rerouting | 591 ms | **1.15 ms** | ~500x |
| Forecast, 15 min horizon | ~1133 ms | **181 ms** | ~6x |

The flow-field rebuild costs 6.84 ms at 200 agents and happens at most once per
`REROUTE_COOLDOWN_TICKS`; between rebuilds every agent reads the same field, which
is why the cached path is 1.15 ms.

### Remaining hot spots

- **Physics still scales quadratically in crowd density.** 200 → 1000 agents takes
  a substep from 2.4 ms to 48.9 ms, ~20x for a 5x crowd. The cell list bounds the
  neighbour search to a fixed window, but the number of agents inside that window
  rises with density.
- **The forecast is ~175 ms regardless of crowd size**, because it is dominated by
  the fixed 1 800 timesteps of the horizon, not by the number of people.
- `get_state()` grows linearly (0.42 → 19.2 ms), since it serialises every agent.

---

## 2. A physics bug found while validating the forecast

The forecast kept draining the venue several times faster than the recorded truth,
and no re-parameterisation closed the gap without making the density field worse.
That pointed at the truth rather than the forecast, so `scripts/measure_speed.py`
measured the crowd directly:

```
mean walking speed     0.423 m/s
real pedestrian        1.300 m/s       -> 0.33x
```

**The simulated crowd walked at one third of real pedestrian speed.**
`backend/physics.py` used `B = 0.3` in `A*exp(-d/B)` and described the wide value as
giving "gentler falloff". That is backwards: a wider `B` makes repulsion reach
further and act on more neighbours, so braking dominated the goal-seeking term and
the crowd jammed instead of flowing.

`scripts/tune_sfm.py` swept it at fixed crowd size:

| B (m) | mean crowd speed | agents that exited | in-wall samples |
|---|---|---|---|
| 0.30 | 0.460 m/s | 37 | 0 |
| 0.20 | 0.663 m/s | 101 | 0 |
| 0.15 | 0.840 m/s | 156 | 0 |
| **0.10** | **0.951 m/s** | **157** | **0** |
| 0.08 | 0.995 m/s | 168 | 0 |

`B = 0.10` sits in a plausible band for a busy venue (0.9–1.1 m/s) and keeps the
widest avoidance range of the options that do. Measured crowd speed is now
**0.995 m/s**.

This matters beyond tidiness: a twin whose crowd moves at 0.42 m/s mis-estimates
crossing and evacuation times by roughly 3x.

---

## 3. Forecast accuracy

Truth is the seeded live simulation, recorded per tick. The forecast is rewound to
each cut, run forward, and compared cell by cell. `persistence` means "density now,
unchanged" — the baseline any forecast must beat.

Breach threshold is `PILEUP_DENSITY = 2.17` p/m^2 (Fruin LoS E).

Three metrics, because they disagree and each says something different:

- **MAE** — mean absolute error over all cells. Easy to game: predicting nothing
  scores well, because most cells are near-empty.
- **busy MAE** — error restricted to cells that are genuinely occupied. This is where
  a warning is either right or wrong.
- **corr** — Pearson correlation of the two fields. Scale-free, so it cannot be
  improved by predicting a flat zero.

### Before: particle clone, over-damped physics

| scenario | horizon | MAE | persist MAE | peak error | false-alarm cells | real breaches |
|---|---|---|---|---|---|---|
| default | 15 min | 0.156 | **0.154** | 2.67 | 34-44 | 0 |
| surge | 8 min | 0.429 | **0.279** | 3.0-5.0 | 159-182 | 0 |

The forecast lost to persistence in both scenarios, over-predicted congestion by up
to 5 p/m^2, and flagged 13-15% of the venue as crush density when the truth never
exceeded ~1.5. It also cost ~1 s per horizon.

### After: continuum advection, corrected physics

Recorded after arrival stochasticity was introduced (see section 4), so these are
the current numbers.

| model | MAE | persist MAE | busy MAE | persist busy | corr | persist corr | cost |
|---|---|---|---|---|---|---|---|
| **continuum** | **0.063** | 0.091 | 1.028 | **0.762** | 0.048 | **0.183** | **199 ms** |
| particles | 0.104 | 0.091 | 0.941 | **0.762** | 0.064 | **0.183** | 626 ms |

The continuum model **beats persistence on MAE** and the particle clone still loses.
Population bias tells the story: particles gain 22-57 people the arrival curve never
supplied (they accumulate), while continuum runs 15-38 short.

### What is still not good enough

**busy-cell MAE and correlation both favour persistence.** On cells that actually
contain people, copying the present is still the better answer, and correlation
0.048 against 0.183 means the forecast knows roughly how much crowd to expect but
not well enough *where*. For a safety warning, that is the question that matters.

This has been attempted five ways and every one measured worse; see section 5.

### Metrics that remain unexercised

> **Superseded.** Lead time and breach recall are now measurable; see section 3b.
> The obstacle was that no recorded scenario reached LoS E. A tightened chokepoint
> fixed that.

Breach precision/recall/F1 and **bottleneck lead time are not measurable**: the truth
never reaches LoS E in either scenario, so there is nothing to detect. Lead time —
"how many seconds of warning did we get" — is the number that should matter most and
it is currently undefined.

Fixing that needs a scenario that genuinely reaches LoS E: a tighter venue, a forced
gate closure at high attendance, or a much higher attendance figure. Note the last
one is now feasible — 1 000 agents costs 200 ms per tick rather than 6.6 s.

---

## 3b. The hotspot scenario: first measurable lead time

`scripts/record_hotspot.py` narrows the venue's central chokepoint to a single cell
and raises attendance, so the pile-up threshold is genuinely crossed. Recorded with
seed 1337: **956 agents, peak local density 8.67 p/m^2, 96% of ticks at or above
LoS E**.

This is the first scenario in which lead time and breach recall mean anything.

| cut | agents | lead mean | matched | missed | false cells |
|---|---|---|---|---|---|
| 60 s | 464 | **110.0 s** | 24 | 261 | 43 |
| 120 s | 515 | 55.4 s | 26 | 273 | 41 |
| 180 s | 590 | 55.6 s | 27 | 288 | 38 |

| metric | forecast | persistence |
|---|---|---|
| MAE | 0.653 | **0.496** |
| busy MAE | 1.526 | **0.963** |
| correlation | 0.069 | **0.478** |
| population error | **-476 to -826** | — |

The result cuts both ways and both halves matter.

**The good news.** Lead time is real and large - up to **110 seconds** of warning.
That metric existed only as "undefined" before.

**The bad news.** In a genuinely dense venue the forecast loses to persistence more
badly than in any previous test, and the population bias is enormous: it drains
476-826 people the truth keeps, with recall around 8% (24 matched against ~285 real
breaches). It warns early, about the wrong thing.

**The conclusion this forces.** The over-drain documented at 130 agents is not a
spatial problem a better routing term would fix; it is **scale-dependent**. At 500+
agents it is catastrophic. That reframes the open question, and is why a sixth
parameter attempt is not worth making: the model's flow conservation is wrong in a
regime the earlier scenarios never exercised.

### Cost of the uncertainty ensemble

`ensemble_replicates = 4` multiplies the forecast cost, because each replicate re-runs
the full horizon:

| agents | forecast (1 pass) | forecast (4 replicates) | tick | headroom |
|---|---|---|---|---|
| 200 | 181 ms | **1 579 ms** | 38 ms | 29x -> **13x** |
| 500 | 176 ms | **2 008 ms** | 183 ms | 8.8x -> **2.7x** |

Still real time at both sizes, but the margin at 500 agents drops by two thirds. At
1 000 agents this configuration is likely to fall below real time. The ensemble is a
capability that costs latency, and `ensemble_replicates = 0` restores the previous
behaviour exactly.

---

## 3c. Why the exceedance ensemble is disabled

`scripts/eval_reliability.py` checks whether `p_exceed` is an honest probability: it
forecasts from each cut point, reads the per-cell probability, and compares it with
whether that cell actually breached inside the horizon. A calibrated map lies on the
diagonal.

It does not.

| scenario | base rate | Brier | ECE | mean predicted | mean observed |
|---|---|---|---|---|---|
| hotspot | 0.973 | 0.921 | **0.917** | 0.09 | 0.97 |
| default | 0.242 | 0.498 | **0.589** | 0.39 | 0.33 |

For reference, always predicting 0.5 scores a Brier of 0.25, so both of these are
worse than refusing to give a number.

| predicted range | cells | observed (hotspot) |
|---|---|---|
| 0.0-0.1 | 1 859 | **1.000** |
| 0.7-0.8 | 55 | 0.764 |
| 0.9-1.0 | 144 | 0.729 |

1 859 of 2 078 cells were called "unlikely" and then breached **every single time**.
In the default scenario it inverts: cells predicted at 1.0 breached 0% of the time.

**The diagnosis.** Failing in opposite directions depending on regime means `p_exceed`
is not a probability at all — it is a rescaled count of 4 replicates. The underlying
model's spread is not measuring what it claims, which is a sharper form of the same
`busy_mae` / correlation problem documented in section 3.

**The decision.** `ensemble_replicates = 0` by default. A safety number that claims
confidence it has not earned is worse than no number at all: an operator who trusts it
decides worse than one given nothing. The mechanism is kept and tested, and the
`AUTO_MIN_P_EXCEED` autopilot rail stays in place (inert while the ensemble is off) so
it is ready if a future reliability check passes.

**What would fix it.** Not a parameter sweep. The ensemble varies only the arrival
draw, so it can never express uncertainty about the model's own flow behaviour —
which, per section 3b, is where the error actually lives. The ensemble needs to
inherit a model whose spread reflects reality, and the model's flow conservation is
wrong at scale. That is the same open problem, reached from a different direction.

Re-run the check with:

```cmd
.venv\Scripts\python.exe scripts\eval_reliability.py --scenario hotspot --replicates 4
.venv\Scripts\python.exe scripts\eval_reliability.py --scenario default --replicates 4
```

---

## 3d. Tested and reverted: finite exit capacity

**Hypothesis.** The continuum model conserved mass but not *throughput*. It did
`rho[exit_mask] = 0.0`, removing everyone who reached an exit however many arrived at
once. A door is not infinitely wide - SFPE/Fruin gives about 1.3 people/s through a
1 m opening - so the forecast would drain a crowded venue faster than reality. That
would explain the measured population deficit of 476-826 people at the hotspot.

**Test.** Added `exit_capacity_per_sec = 1.3`, so surplus queued at the threshold
instead of vanishing, and re-ran the hotspot evaluation.

| metric | before | with exit capacity | persistence |
|---|---|---|---|
| busy MAE | 1.526 | **1.525** | 0.963 |
| MAE | 0.653 | 0.661 | 0.496 |
| population error | -826 | -817 | — |
| lead time (60 s cut) | 110.0 s | 96.0 s | — |

**Result: no meaningful change.** Busy-MAE moved by 0.001, which is noise; the
population deficit barely shifted. Exit capacity is therefore **not** the source of
the over-drain.

**Reverted**, per the stopping rule agreed before the experiment. The instant-absorb
behaviour is restored and the hotspot numbers reproduce the pre-experiment baseline
exactly (MAE 0.653, busy MAE 1.526, lead 110 s), which confirms the revert is clean.

This was the **sixth** attempt at the location gap. The pattern is consistent: every
change to the forecast's flow representation has failed to move `busy_mae` toward the
persistence baseline of 0.963. That is strong evidence the error is not in the
forecast's flow model at all, but in the reference it is scored against — which only
annotated real-world trajectories can settle.

**Do not attempt a seventh parameter change without new data.**

---

## 4. Correctness fixes, with evidence

| Defect | Symptom | Fix |
|---|---|---|
| Over-damped physics (`B=0.3`) | crowd walked 0.42 m/s, jammed, only 37/150 reached an exit | `B=0.10`, fitted to a physical speed target |
| Forecast deadlock | predicted population 552 where truth plateaued at 351; agents rejected from full cells had velocity zeroed and could never leave | continuum advection, acyclic by construction |
| Shared `Agent.vel` default | pydantic shared one `Point` across every agent; mutating velocity in place rewrote the whole crowd | `Field(default_factory=...)` |
| Time-to-choke units | per-tick slope consumed as per-second, inflating every report ~2.5x | divide by elapsed simulated seconds |
| Split density measure | zones/hazards used per-cell counts, warnings used a neighbourhood max; same cell showed two numbers | one `density.local_density` everywhere |
| Closed-gate dead queue | arrivals queued behind gates that never open; those people vanished | assign only to open gates; displaced queues walk to one |
| `get_state` race | event loop iterated the agent list while the executor mutated it, unlocked | tick publishes an immutable snapshot under a lock |
| Dishonest tick clock | slept *after* the work, so 10x was really 7.5x | monotonic deadline scheduling |
| Deterministic arrivals | accumulator with exactly zero variance, so arrival surges were structurally impossible | seeded Poisson process |

### Poisson arrivals: measured effect

`draw_arrivals` used to carry a fractional remainder and emit `floor(carry)`, which
gave an identical sequence on every run and **zero variance**. Pedestrian arrivals
are a counting process with variance equal to the mean, so the old code understated
every queueing statistic and made a surge impossible to generate - and therefore
impossible to test whether the forecast would have predicted one.

Measured over 20 000 ticks at 100 000 attendance:

| statistic | value |
|---|---|
| mean arrivals/tick | 1.959 |
| variance | 1.971 |
| **variance / mean** | **1.006** (Poisson expects 1.0; the old code gave 0.0) |
| observed range | 0-10 per tick |
| ticks above 3x the mean | 1.53% |

The expectation is unchanged, so attendance totals and the arrival curve still mean
what they say; only dispersion was added. Draws stay seeded, so runs remain
reproducible.

---

## 5. Experiments that failed, and why

Recorded so a later session does not repeat them.

- **Ablating the capacity model** to test a gridlock hypothesis: wrong. Removing it
  made results *worse* (MAE 0.421 → 0.434, peak error 6.38). Removing arrival
  injection instead cut MAE to 0.262 and false alarms from 635 to 1, which identified
  accumulation as the real fault.
- **Weidmann speed-density alone** (no advection): structurally right, removed the
  deadlock, but alone made results worse (MAE 0.463, peak 9.5) because inflow still
  exceeded drain.
- **Concession detours with a dwell buffer**: cost peak accuracy badly (0.40 → 3.00)
  by parking mass on two concession cells. Off by default; machinery retained.
- **Whole-cell transport**: aimed at fixing smearing, made it worse (corr 0.074).
- **Splitting flow across equivalent routes**: corr 0.035 → 0.023. Reverted.
- **Parameter fits** for `turnover_scale` and `congestion_scale`: both preferred 1.0.
  Fitted, not guessed, and reported by `scripts/fit_forecast.py`.

The common thread: the forecast over-drains relative to the live simulation, and
every attempt to slow it uniformly concentrates the crowd into fewer cells and costs
peak accuracy. Closing the location gap needs flow that spreads across parallel
routes the way a real crowd does. That is unsolved.

---

## 6. Limitations, stated plainly

- **Truth is the simulation, not the world.** These scores measure whether the cheap
  forecast reproduces the Social Force Model. They do **not** establish that the model
  matches a real crowd. Doing that needs recorded footage with annotated ground-plane
  positions — which depends on the vision pipeline.
- **The physics fix is calibrated to a physical target** (plausible walking speed),
  not fitted to real trajectories. Better grounded than the previous constants, still
  not validated.
- **Two synthetic scenarios**, from Melbourne footpath sensors. No real venue.
- **Arrivals are now stochastic (Poisson).** More realistic, but a recorded
  trajectory is now one sample rather than the mean: two seeds give different crowd
  sizes at the same simulated time. Accuracy numbers are conditional on
  `CROWD_SEED=1337` and are only comparable between runs sharing it.
