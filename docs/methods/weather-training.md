# Bounded weather training and continuation

> **First round, October 2026.** [Final benchmark and reflections](../../reports/benchmark-reflection-2026-10-15.md) · [Second round](../../reports/weather-round2-20261130/summary.md)

Prepared October 2, 2026. Current implementation lives in `/Users/joaquinalmora/code/ubc/cmpe401/time-series-benchmark`; older handoffs name the former Desktop location.

## Run controls

`scripts/run_weather.py` launches one local CPU worker and independently monitors its process tree. Maximum permitted budget is 600 seconds per run and 3000 MB RSS, including startup, data loading, training, validation and saving. TensorFlow intra/inter-op and numerical library thread settings are two; GPU is disabled. No downloads, network APIs or paid compute are invoked. The supervisor polls at 0.1-second intervals, signals a checkpoint stop at a limit, and kills its owned process group after at most 15 seconds of grace. This is a monitored memory threshold, not an OS-enforced instantaneous allocation limit; brief overshoot is possible.

Use a fresh output directory. The prepared derivative's E2E receipt, raw weather hash and original notebook hash must match. Every run saves configuration/source/data hashes, settings, logs, training/development curves, selected checkpoint, measured resource use, and honest completion status. Complete runs include development predictions, original-unit errors and persistence; no cleaned-model final-test scoring occurs. The original reproduction uses its own later validation partition, which overlaps cleaned final-test dates; those years are not blind across all tracks.

## Tracks

- `raw`: supplied weather example's model, row-based window/label construction, raw train-only normalization boundary, batch 256, Adam 0.001, ten epochs, patience 5. Raw timestamps and sentinel anomalies are preserved. The original final-observation/target separation is nominally 13 hours. A chronological batched training loop replaces `tf.data/model.fit`; this is an explicit execution adaptation, not an untouched full notebook execution. Final and best-development checkpoints are retained; reported development metrics use the best checkpoint.
- `B0`: cleaned protocol, 120 observations, 32 units, learning rate 0.001.
- `C1`: change only context to 72 observations.
- `C2`: change only capacity to 64 units.
- `C3`: change only learning rate to 0.0003.

The cleaned runs use the same 43,645 training / 8,396 development targets, training-only normalization, exact 12-hour horizon, seed 401, batch 256, chronological order, ten epochs maximum and development-MSE early stopping with patience 3. Restore best development MSE within each run, then select between variants using development MAE. Keep all negative results; do not compare raw and cleaned scores as architecture gains. Raw later-period validation must not guide further cleaned-model tuning.

## Repeated evidence and resume

From this project directory, replace the output timestamp with a new name:

```sh
.venv/bin/python -B scripts/run_weather.py --protocol outputs/protocol-20260926T181423583378Z --output outputs/weather-B0-NEW --variant B0 --seconds 600 --memory-mb 3000
```

Use `--resume` with the same output/configuration after a clean pause only while cumulative runtime budget remains. The optimizer, epoch, batch cursor, accumulated training loss, patience, best checkpoint and fixed original schedule are restored. The state pointer is written atomically after a whole-model checkpoint; abrupt kills can replay only batches since the last committed checkpoint. Interrupted validation restarts without repeating committed training. Completed runs refuse resume, and configuration/source changes refuse reuse.

Meaningful E2E verification:

```sh
.venv/bin/python -B tests/e2e_weather.py
```

This uses tiny QA data, not research results; it verifies actual updates, exact interrupted/uninterrupted equivalence, optimizer state, best checkpoint, saved predictions, timeout/memory termination, and refusal of overwritten outputs or altered inputs. It preserves a fresh receipt and artifacts. Reuse the existing receipt for unchanged code rather than automatically retraining checks.

Post-run report/plot generation:

```sh
.venv/bin/python -B scripts/summarize_weather.py --suite outputs/weather-experiments-TIMESTAMP
```

This independently recomputes errors, checks target identity and checkpoint/source/raw hashes, then saves the report, curves, comparison plot and monthly development errors. It refuses to overwrite an existing report unless `--refresh` is explicit; refreshed reports retain the previous version. Exact launch commands and the overall batch budget are recorded in each `suite.json`.

<details>
<summary>October run history and status at the time</summary>

Weather development and the October 9 final calendar-partition evaluation are complete, with the overlap limitation below. The remaining time-series assignment work is FordA reproduction, reflection, and rubric/submission packaging; follow the October 11 course handoff. No additional seed, model search, budget extension, Transformer/YOLO run or publication is implied by this stage.

## October 2 completed checkpoint

[Full results and verification](../../reports/weather-experiments-20261003T034110177251Z.md). The five runs completed in 564.3 seconds, peak monitored worker-tree RSS 0.754 GB. The main acceptance receipt is at `outputs/weather-e2e-20261003T033906471230Z/e2e-receipt.json`. The timestamp regression receipt is at `outputs/weather-timestamps-e2e-20261003T035418694982Z/timestamp-e2e-receipt.json`.

The completed original worker exported raw timestamps in microseconds while labeling them nanoseconds. Training/selection/numerical scores were unaffected. Original prediction bytes and code are preserved in the suite; a separately checksummed derivative corrects the dates and verifies all numerical arrays unchanged. `scripts/correct_weather_timestamps.py` reproduces that correction on an original uncorrected completed raw run; the current worker exports explicit nanoseconds. `selection-freeze.json` binds the four configurations/checkpoints and chooses C1 from cleaned development MAE only. Raw validation overlaps 17,002 cleaned test timestamps, so do not describe those years as blind across all tracks.

At the October 2 checkpoint, next work was final evaluation of the fixed cleaned configurations and FordA reproduction. The October 9 section below supersedes that status; do not repeat completed weather final scoring.

## October 9 final evaluation complete

[Final results and bounded FordA pilot](../../reports/final-weather-and-forda-pilot-2026-10-09.md). All four frozen weather models were evaluated on the 17,121 predeclared final targets. C1 remains selected: final MAE 2.1368°C versus B0 2.1452°C and persistence 4.5173°C. Evaluation took 20.3 seconds, peak monitored RSS 0.481 GB. Checkpoint/config hashes and independently recomputed original-unit errors passed verification. The original raw-validation overlap remains explicit; no tuning followed final scores.

`outputs/weather-final-20261009/` holds predictions, monthly errors, plot, config/result/control/log files and verification. `outputs/weather-experiments-20261003T034110177251Z/final-evaluation-claim.json` prevents automatic repeat final scoring. Use the retained predictions to audit the final results. Weather evaluation is complete; remaining assignment work is full FordA reproduction, reflection/rubric and submission.

</details>
