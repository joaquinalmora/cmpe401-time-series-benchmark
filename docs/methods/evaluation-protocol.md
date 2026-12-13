# Evaluation protocol — September 26, 2026

> **September and October protocol.** November results are in the [weather evaluation](../../reports/weather-round2-20261130/summary.md) and [FordA comparison](../../reports/forda-round2-20261130/summary.md).

## October 17 status

The M/P/A/AP study and frozen official TEST assessment are complete; FordA TEST is closed. Subsequent MiniRocket/FCN references and the AP learning-rate follow-up are development-only. The pooling-only diagnostic remains intentionally partial. The separately frozen 2025 weather assessment is complete; 2026 remains reserved. Supplied architectures were executed through resource-adapted runners; unchanged notebook Run All and identical-setting accuracy reproduction were not completed. [Current results](../../reports/results.md) · [frozen final report](../../reports/forda-final-2026-10-15.md) · [phase-two reproduction](phase2-reproduction.md). September and October 2/9 status paragraphs below are preserved history; the recipe definitions remain unchanged. Lecture recap page 12 requires the documented repository; no separate paper/video requirement is established for these two projects.

**October 9 completion:** the predeclared weather final evaluation is now complete. C1 remains selected from development data; see [final evidence](../../reports/final-weather-and-forda-pilot-2026-10-09.md). Frozen models/configs are unchanged. Raw-validation overlap remains documented; no further tuning follows the final results. FordA completed only a single-epoch runtime pilot, with official TEST unscored. Earlier status paragraphs below are dated history.

Status — October 2: raw weather reproduction and cleaned B0/C1/C2/C3 development training are complete; no cleaned-model final evaluation has run. [Verified results](../../reports/weather-experiments-20261003T034110177251Z.md). Original source notebooks and raw datasets remain unchanged. No paid compute. FordA reproduction remains pending.

Evaluation limitation discovered during reproduction: original raw validation overlaps 17,002 cleaned final-test target timestamps. These years are not blind across both tracks. The cleaned configurations/checkpoints are frozen using only cleaned development MAE; do not tune from raw later-period validation or final scores. The existing calendar split is retained for the predeclared final comparison with this limitation explicit. Raw timestamp units were corrected in a preserved-original derivative, with a passing E2E regression. The September protocol details below remain the fixed recipe.

## Two clearly labelled tracks

1. **Supplied-example reproduction:** the original pinned Keras architectures and training recipes. `notebooks/local/` contains offline copies with only setup/data-loading cells changed: seed 401, CPU, two threads, hash-checked local data, unique run directories. `notebooks/local/sources.json` records original/local hashes and exact changed cells. Training cells remain unchanged. No notebook has been run in full. Read the runtime report before running: the notebook cells themselves do not have hard time limits.
2. **Controlled weather benchmark:** the cleaned chronological protocol below. Reproduce its baseline once, then make three isolated modifications. Do not compare a raw-notebook score directly against a cleaned-data score and attribute the change to architecture.

The original Transformer example uses batch 64 / up to 150 epochs; the bounded throughput pilot measures batch 8 to limit memory. An eventual batch reduction is a disclosed resource adaptation, not an exact recipe reproduction. The raw weather example uses batch 256 / 10 epochs and input offsets 0..714, target 792: nominally 13 hours after the final observation. The controlled benchmark deliberately uses an exact 12-hour horizon.

## Provenance and deterministic preparation

Run `.venv/bin/python -B tests/e2e_protocol.py` from the project. It verifies every retained raw-file hash, creates a fresh `outputs/protocol-<timestamp>/` with derived arrays and split indices, prepares offline notebooks, and saves an E2E receipt. The first passing result is recorded in `reports/evaluation-protocol-receipt.json` and `reports/evaluation-protocol-data.json`.

Preparation does not train or score a model. Holdout data may be checked for schema and window eligibility; no holdout predictions, metrics, or model selection occur. Split/cleaning rules are fixed before evaluation and must be versioned if changed.

## FordA

Official TRAIN has 3,601 examples. For the controlled local protocol, split within each class with NumPy seed 401:20% rounded up per class for development. Result: 2,880 training and 721 development examples; save original row indices. Use labels -1→0 and +1→1. Keep the official 1,320-example TEST partition for one final evaluation after settings are frozen.

The faithful notebook reproduction retains its own seeded permutation and `validation_split=0.2`; that split is distinct from the stratified protocol. Do not mix their scores. Primary classification metric: accuracy; also report loss, per-class recall and confusion counts. Tune only on development loss/metrics. Do not add normalization beyond the supplied example without declaring a separate change.

## Weather derivative

- Parse the supplied local date/time strings without inventing a timezone or UTC conversion.
- Keep the first occurrence of each timestamp in original file order, then sort chronologically. 327 duplicate rows are omitted from the derivative; raw rows stay intact.
- Use the same seven features as the supplied notebook. Replace -9999 with missing values.
- Construct an hourly grid anchored at 2009-01-01 00:10 through 2016-12-31 23:10. Use observations at those exact timestamps; no interpolation or forward/backward fill. This yields 70,128 hourly rows, 94 with a missing feature. It does not average all six ten-minute observations.
- Input context consists of 72, 120, or 168 hourly observations ending at anchor time t. 120 observations span 119 elapsed hours. Target is temperature at t + 12 hours, with timestamp assertions.
- All variants use common anchors eligible for the longest 168-observation context. Omit any window with missing sampled input features or a missing temperature target. 787 candidate common windows are excluded. Intermediate ten-minute readings not sampled by this hourly model are not required to be present.
- Assign splits by target timestamp: training before 2014-01-01; development during 2014; final test from 2015-01-01 onward. Eligible counts: 43,645 training, 8,396 development, 17,121 test. Earlier context may cross a split boundary because it would be known at forecast time. Target sets are disjoint; adjacent windows overlap, so examples are not statistically independent.
- Compute each feature's mean/std from finite hourly observations strictly before 2014-01-01. Reuse those statistics for every split and variant. Reject windows with missing features rather than fitting imputation on future data.

## Fixed weather experiment matrix

| Run | Context observations | LSTM units | Adam learning rate | Purpose |
| --- | ---: | ---: | ---: | --- |
| B0 |120|32|0.001|Cleaned benchmark baseline|
| C1 |72|32|0.001|Shorter context only|
| C2 |120|64|0.001|Capacity only|
| C3 |120|32|0.0003|Learning rate only|

168-observation context remains a reserved optional extension, not a fourth required run. All four required runs use the same anchors, feature preparation, target horizon, seed 401, batch 256, at most 10 epochs and early stopping on development MSE with patience 3. Restore the best development checkpoint. Keep training order fixed across runs. Compare every modification against B0, including neutral/negative outcomes. The shorter stopping patience is part of this controlled track; faithful reproduction preserves upstream patience 5.

Fit a persistence reference without training: predict the final observed input temperature. Primary metric: MAE in degrees Celsius; secondary RMSE in degrees Celsius and normalized MSE. Convert predictions back using training temperature statistics. Save sample timestamps, ground truth, predictions, and baseline predictions for evaluation artifacts. Report results by season/month as descriptive error analysis, without retuning on final test.

Select using development MAE from restored checkpoints, with development MSE/efficiency as supporting evidence. Freeze configs before final evaluation. Score predeclared variants and persistence on the same final targets once; do not run new variants in response to test results. A single seed is sufficient for the first budgeted comparison, with no claim of statistical significance. Repeat seeds only if affordable and planned before opening final results.

## Training controls and acceptance

The next stage must run through a bounded runner, not unattended Run All. The runtime plan specifies proposed caps, which still require confirmation for long use of the Mac. Keep source, checkpoints and detailed evidence in this project. No online downloads are needed for these stages.

Before full runs: E2E split/window checks must pass, protocol and input hashes must match, output directories must be new, and a validation checkpoint/stop/resume path must be verified. During runs: stop on nonfinite loss, exhausted time/memory budget, unexpected data/hash changes or save failure. Retain partial results and mark them incomplete; do not quietly reduce the dataset and call it a full reproduction.

Done: both reproduced baselines documented; B0 plus three isolated changes completed; held-out metrics and persistence comparison saved; training curves, runtime, limitations and required reflections written. Exact extra submission components still depend on the full instructor rubric.
