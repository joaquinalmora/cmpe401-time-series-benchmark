# Phase 2 reproduction and review

> **October experiments.** [November weather results](../../reports/weather-round2-20261130/summary.md) · [November FordA results](../../reports/forda-round2-20261130/summary.md)

The [portable weight-free recipes](../../reports/phase2-recipes-20261015.json) retain actual algorithms, hyperparameters, dependency versions, seeds, input/split hashes, later-period model identities and uncertainty settings. The original README/setup, dependency locks, source notebook pins and bounded-training documentation remain the base reproduction path. MiniRocket has a separate pinned `.venv-minirocket`; neural/weather work uses the original `.venv`. No cross-environment timing equivalence is implied.

## Inspect the existing evidence without fitting

Run from the time-series repository with the recorded local assets present:

```sh
.venv/bin/python -B scripts/report_forda_references.py
.venv/bin/python -B scripts/report_forda_ap_followup.py --output outputs/forda-ap-lr-20261015
.venv/bin/python -B scripts/report_weather_transfer.py --output outputs/weather-transfer-2025-20261015
```

These report commands verify cached receipts/predictions and do not load or fit models. Generated summaries may be rewritten; independent interpretation/audit files remain separate. The three-seed reference comparison includes reused historical M401 and fresh M402/403, three MiniRocket and three FCN fits, with the original declared optimization differences. Read [comparison](../../reports/forda-references-20261015/summary.md), [negative AP follow-up](../../reports/forda-ap-lr-20261015/summary.md) and [weather interpretation](../../reports/weather-transfer-2025-20261015/interpretation.md).

The saved checks cover reference cache integrity, resuming neural training in a separate process, restoring the AP model, optimizer and dropout state, preparing the data, testing C1 and B0 with synthetic weather data, checking calendar gaps and bootstrap intervals, and detecting known reporting errors. They apply to the code at the time of the runs. I haven't verified full retraining from a fresh installation.

## Reproducing a new instance

Restore missing public assets with `scripts/restore_data.py --output outputs/data-restoration`, then run the README’s offline audit and protocol checks. The retained `reports/data-audit.json` is a required source-package input. The historical `prepare_data.py` verifies an existing audit before its download branch, so it cannot restore missing assets by itself. The separate restorer preserves that script and audit, uses their exact pinned URLs/hashes, and refuses corrupt existing files or interrupted partial evidence. [Relocated synthetic E2E receipt](../../reports/data-restoration-e2e-20261016.json). Rebuild the protocol while retaining exact source and split hashes. Neural variants/regularization/stopping recipes and library versions are in the portable record; source snapshots and complete selected histories are in local outputs. The later-year reference fits 43645 historical TRAIN targets, selects four alphas on 8396 year 2014 targets, then freezes before any 2025 forecast. C1/B0 require reproduction of the original weather suite or restoration of hash-matching local checkpoints. The official 2025 MPI Jena URL, clock/unit handling and target construction are in [the prospective plan](../weather-2025-transfer-plan.md).

Git excludes the raw data, weights, environments and most outputs. Paths to those files are local. Some launchers depend on specific output paths, source hashes and the October 16 deadline. A new run needs a separate output path, a new deadline and a review of the exact source version. I haven't verified whether different platforms produce identical model files. With the required local files and cached predictions, the reporting scripts can verify the analysis without repeating the final evaluation.

I kept the official FordA TEST results, the historical weather results and the 2025 assessment separate from further tuning. At this stage the pooling run was paused and 2026 was still reserved. The November studies used a fresh pooling run and a separately planned weather evaluation. The October run records, time limits and one-time scoring checks still apply to the original runs.

## October 16 relocation check

The [relocation check](../../reports/reproduction-relocation-20261016.json) used a separate copy of selected source files with the dependencies already installed. At the time, some files were still uncommitted, so the check didn't establish that a fresh clone contained everything needed for training or that a clean install would work.

The relocated data restoration and original offline audit passed against hash-matching read-only cached inputs. The complete protocol E2E passed and its derivative SHA-256 exactly matched the retained canonical protocol. No official TEST scoring or weather forecast was run.

## Shared support and source export

The original phase-two launchers also relied on scripts in the parent directory, shared helpers and the time-series environment. The shared reproduction contract describes those dependencies. The original export plan included the shared source files and excluded local logs, scoring claims and caches. The historical commands refer to that layout.
