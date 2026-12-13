# FordA study resource pilots

These pilots estimate feasibility for the frozen M/P/A/AP study; they do not choose models or report classification accuracy. Every arm starts fresh. Pilot weights are verification artifacts and must not initialize the main experiment.

```sh
.venv/bin/python -B tests/e2e_forda_study_pilot.py
.venv/bin/python -B scripts/benchmark_forda_study.py --output outputs/forda-study-pilot-production-20261015
```

Run only while owning the single heavy-compute slot. The E2E command uses QA mode: two real optimizer updates on 16 distinct official TRAIN rows and 16 TRAIN-derived development rows per arm. Production uses 64 real updates on 512 distinct epoch-zero training rows, followed by all 721 development rows. Four arms run sequentially, each in its own independently supervised child with a 300-second wall cap and sampled 3 GB process-tree RSS cap. Numerical TensorFlow/BLAS threads are two and GPU visibility is disabled. Supervisor polling is 0.2 seconds with two seconds for termination before forced kill. Interruptions retain partial receipts; existing output directories are refused.

Data bindings are the verified FordA_TRAIN.tsv hash from the data audit and the existing protocol derivative/receipt hash. The original TRAIN-only 2,880/721 disjoint split is preserved; official TEST is never loaded. Inputs retain the original numeric values, float32 shape (500,1), targets map original +1 to class 1. Training rows follow `default_rng(401).permutation(train_indices)`; first 512 distinct rows are used. Seed 401, batch 8, Adam 1e-4 and eager `train_on_batch` are frozen. The architecture, parameter counts and source hashes are written before any worker. The builder's registered FixedPosition layer is imported before checkpoint reload.

Measured stages include backend imports, data/hash loading, model build/compile, per-update training times, full-development batch forward times, checkpoint save, reload, and reloaded development forward verification. The worker asserts finite losses/probabilities, normalized probabilities, actual optimizer step count, a changed trainable tensor, saved/reloaded prediction agreement (rtol 1e-5 / atol 1e-6), and restored Adam iteration count. Per-arm receipts retain row identities, versions, source/weight hashes, checkpoint, prediction-equivalence arrays, wall time and sampled peak RSS. There is no pilot accuracy, cross-entropy development selection or winner computation.

Per-epoch projections use 360 training updates plus 91 development batches plus one checkpoint save. Mean training cost excludes the first update's startup. Extrapolation is provisional: later epochs, filesystem state, checkpoint cadence, thermal effects and the future resumable runner can change cost. QA projections are not budget evidence. Startup and reload verification are separately measured rather than charged every epoch.

The initial design permits at most 50 epochs, patience 10 and four aggregate hours for the first-seed matrix, with at least about 20 epochs per arm desired. A common ceiling must be chosen from production cost before main training; no architecture or seed is selected from pilot predictive performance. Parent-owned resumable training must start from fresh builders after that budget decision.

## Measured production pilot — October 15

All four production pilots passed: aggregate receipt (local file `outputs/forda-study-pilot-production-20261015/receipt.json`), timing summary (local file `outputs/forda-study-pilot-production-20261015/timing-summary.json`). The tiny E2E receipt (local file `outputs/forda-study-pilot-qa-20261015T125824899160/e2e-receipt.json`) also passed.

| Arm | Parameters | Startup/build/data (s) | 64 updates (s) | 721 dev forward (s) | Save / reload (s) | Peak RSS (MB) | Projected epoch (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| M | 64,386 | 3.94 | 0.50 | 0.07 | 0.007 / 0.010 | 497 | 2.59 |
| P | 21,570 | 4.05 | 3.11 | 0.83 | 0.019 / 0.047 | 540 | 18.27 |
| A | 21,634 | 4.19 | 7.05 | 2.15 | 0.024 / 0.057 | 728 | 41.66 |
| AP | 21,634 | 4.30 | 7.15 | 2.14 | 0.024 / 0.058 | 730 | 42.25 |

A common 50-epoch ceiling projects 1.46 aggregate hours for the four arms; 20 epochs each projects 0.58 hours. Doubling the measured projection and adding ten minutes of session/checkpoint margin gives 3.08 hours, within the four-hour initial aggregate cap. Recommend **50 common maximum epochs, patience 10**, run in independently capped 30-minute resumable sessions with a four-hour aggregate stop. This ceiling uses cost only, not predictive performance. Keep equal-epoch curves and report partial/resource stops honestly.

All arms completed 64 actual updates, changed trainable weights, returned finite normalized development probabilities and matched saved/reloaded probabilities/Adam iterations. Peak RSS stayed well below 3 GB. Main training must begin fresh; pilot checkpoints are not main study starts. Eager pilot cost may differ from the resumable runner, and checkpoint frequency, thermal behavior and interruptions can invalidate the projection. Reassess measured main-run cost without selecting models from pilot accuracy.
