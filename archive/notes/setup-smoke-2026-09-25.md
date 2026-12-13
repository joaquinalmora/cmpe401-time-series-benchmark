# Setup and smoke checks — September 25, 2026

> **September setup checks** · [Benchmark and reflections](../../reports/benchmark-reflection-2026-10-15.md)

Steps 2–4 are complete for the time-series project: isolated environment, local Git repository, source-backed data preparation, and a small train/save/reload check for both architectures. No full baseline or final-test score has been produced.

## Environment and data

Python 3.12.14, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.5.3. The 122-package environment passed `uv pip check`; exact installed versions are in [requirements.lock.txt](../../requirements.lock.txt), captured on macOS/Apple Silicon with Python 3.12. The lock is a platform-specific environment snapshot, not a guarantee for other platforms. Local branch: `codex/setup-smoke`; no commits or remote publishing were performed.

- FordA: **3,601 training / 1,320 test examples**, each with 500 signal values and labels -1/+1. Smoke uses separate samples from training only; official test labels were inspected for schema, not scored.
- Jena Climate: **420,551 records** and 14 numerical features plus timestamp. Seven features are used by the supplied model.
- [Data audit](../../reports/data-audit.json) records pinned FordA revision, source URLs, local SHA-256 hashes, counts, and anomalies. Raw data is unchanged. Checksums verify the retained downloads; independent publisher digests were unavailable.

## Verified small runs

Each architecture used **8 training examples, 4 separate evaluation examples, one epoch, batch size 2, and four optimizer updates**. Both ran on CPU with two TensorFlow threads. Evaluation here checks finite predictions and reload agreement, not benchmark accuracy.

| Model | Parameters | Train/save/reload interval | Reload prediction difference |
| --- | ---: | ---: | ---: |
| FordA Transformer | 29,258 | 4.91 seconds | 0 |
| Weather LSTM | 5,153 | 0.83 seconds | 0 |

Both had finite loss, changed model weights, finite output, saved models, and identical predictions after reload. The combined process took 48.31 seconds including cold imports/model setup; peak process RSS was 0.802 GB. Installation and downloads are excluded. These tiny-run timings do not predict full-dataset training time.

Small evidence snapshots are retained in `reports/setup-smoke-result.json` and `reports/setup-smoke-e2e-receipt.json` alongside this report, outside the ignored output directory.

Evidence: [result JSON](../../reports/setup-smoke-result.json), [E2E receipt](../../reports/setup-smoke-e2e-receipt.json), execution log (local file `outputs/setup-smoke-run.log`). Saved `.keras` models, test inputs, predictions, and weather normalization statistics are in the local directory `outputs/smoke-20260926T012906940935Z/`. Source/failure modes: [check design](FAILURE_MODES.md).

## Reproduce the bounded checks

From the project directory, with the installed environment:

```sh
.venv/bin/python scripts/prepare_data.py --check
.venv/bin/python tests/e2e_smoke.py
```

The second command creates a new timestamped evidence directory, caps the smoke subprocess at ten minutes, and does not overwrite earlier runs. For a fresh checkout, create a Python 3.12 environment, install the lock, and run `scripts/prepare_data.py` without `--check` to download the data first. The notebook schemas also passed validation. The full notebooks have not been executed; their upstream data loaders still reference online sources. Use the local scripts for this reproducible smoke check and bind the notebooks to verified local files before full-baseline work.

## Issues to resolve before the full weather benchmark

- The raw CSV contains **327 duplicate timestamps**, **two non-increasing timestamp steps**, and **seven steps that differ from ten minutes**. The selected wind-speed column contains **18 values of -9999**. Do not treat those as ordinary wind speeds in the later cleaned experiment; document any derivative cleaning separately from faithful reproduction.
- The supplied window uses raw offsets 0–714 in steps of six, with target offset 792. The gap from the last observed row to the target is 78 raw steps, nominally 13 hours on a regular ten-minute grid. Check the intended forecast horizon and timestamps before claiming a 12-hour forecast.
- Review target-based split boundaries before a full run; the smoke's selected training targets are strictly before the evaluation boundary, and normalization uses only the training region.

These findings are recorded, not silently fixed in the original examples. No new input was needed for setup; evaluation choices belong to the next stage.
