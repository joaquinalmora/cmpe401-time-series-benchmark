# Final weather evaluation and FordA pilot — October 9, 2026

The four predeclared weather configurations have completed final calendar-partition evaluation. C1 remains selected using the earlier development-only rule. This is a single-seed result; original raw-example validation already exposed 17,002 of these 17,121 timestamps, so the dates are not a wholly blind holdout across both tracks. No tuning or new variants followed the final scores.

| Model | Development MAE °C | Final MAE °C | Final RMSE °C |
| --- | ---: | ---: | ---: |
| B0 | 2.0939 | 2.1452 | 2.7760 |
| C1 | 2.0684 | 2.1368 | 2.7516 |
| C2 | 2.0973 | 2.1665 | 2.7778 |
| C3 | 2.1515 | 2.2197 | 2.8636 |
| Persistence | 4.4467 | 4.5173 | 5.8151 |

C1 uses 72 observations instead of 120. Its final MAE reduction is 0.39% versus B0 and 52.70% versus persistence. The small gain over B0 is descriptive and does not establish statistical significance. Larger capacity and lower learning rate did not improve final MAE. All four models use identical final targets, training-only normalization and a 12-hour horizon.

Final evaluation took 20.3s, peak monitored RSS 0.481 GB, under the 300s/3 GB limits. Frozen configuration/checkpoint hashes match; no optimizer updates occurred. Saved target timestamps, predictions, monthly errors and independent metric recomputation are in the evaluation directory.

![Weather final comparison](../outputs/weather-final-20261009/weather-final-comparison.png)

## FordA: one-epoch local pilot

The pinned Transformer completed one epoch on all 2,880 prepared training examples and evaluated 721 disjoint development examples from official TRAIN. Batch 8, two CPU threads, seed 401, Adam 0.0001. The 360 optimizer updates changed weights; the checkpoint reloaded with identical predictions and the same optimizer step count. Official TEST was not scored.

Training: 260.2s; validation: 24.5s; total wall including startup, saving/reload and validation: 289.9s. Peak monitored RSS: 1.327 GB. Limits: 900s total, 3 GB monitored RSS; no resource limit hit.

One-epoch development accuracy: 51.32%; cross-entropy: 0.6930. These diagnose the pilot only; one epoch is not a converged baseline or final performance.

A simple 150-epoch ceiling projection using this epoch's training plus validation is about 11.9 hours, excluding later checkpoint overhead and thermal variability. Early stopping may shorten it; that duration is unknown. Batch 8 and the stratified split differ from the original notebook's batch 64 and validation_split recipe. They must be disclosed if used for a later reproduction.

The pilot saves whole-model optimizer checkpoints and progress, but exact stochastic stop/resume equivalence is not verified because the architecture uses dropout. Establish that behavior before scheduling longer continuation; no automatic multi-hour run has begun.

## Reproduction and remaining work

Commands (from the project root, use a fresh output directory for QA/pilot repeats):

```sh
.venv/bin/python -B tests/e2e_weather_final.py
.venv/bin/python -B tests/e2e_forda_pilot.py
.venv/bin/python -B scripts/run_course_stage.py weather --output outputs/weather-final-20261009
.venv/bin/python -B scripts/run_forda_pilot.py --output outputs/forda-epoch-pilot-20261009
```

The actual final-weather command above is already complete. The saved claim prevents repeat final scoring; use retained predictions for verification. QA compares known development scores without opening final targets. The FordA command is one epoch maximum and has a 15-minute cap. The reused independent supervisor monitors worker-tree RSS/time, allows at most 15 seconds for graceful saving, then terminates its owned worker group. Brief RSS overshoot between 0.1-second polls is possible.

No paid compute, downloads or remote publication. Solo participation is confirmed. Video scope approval is confirmed by the October 4 discussion; human video review and the full course rubric remain pending. The recorded Tolaria Vault path no longer exists, so this checkpoint is saved in the implementation project.

Remaining technical work: complete FordA baseline reproduction within an agreed longer schedule, then the required reflection and submission packaging. YOLO full baseline/experiments are separate. Weather final results are complete with the overlap limitation disclosed.

Evidence: `outputs/weather-final-20261009/verification.json`, per-stage config/result/control/log files, frozen weather checkpoint hashes, and the FordA checkpoint/prediction/split files.
