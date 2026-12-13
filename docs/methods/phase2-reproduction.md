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

Existing checks have durable receipts: reference cache-integrity E2E, real neural cross-process continuation E2E, AP model/optimizer/dropout continuation E2E, data-preparation E2E, synthetic actual C1/B0 weather QA, calendar-gap/bootstrap and known-error report checks. They are indexed in the course handoff/reports. These were run for the recorded code state; no full fresh-install retraining has been claimed.

## Reproducing a new instance

Restore missing public assets with `scripts/restore_data.py --output outputs/data-restoration`, then run the README’s offline audit and protocol checks. The retained `reports/data-audit.json` is a required source-package input. The historical `prepare_data.py` verifies an existing audit before its download branch, so it cannot restore missing assets by itself. The separate restorer preserves that script and audit, uses their exact pinned URLs/hashes, and refuses corrupt existing files or interrupted partial evidence. [Relocated synthetic E2E receipt](../../reports/data-restoration-e2e-20261016.json). Rebuild the protocol while retaining exact source and split hashes. Neural variants/regularization/stopping recipes and library versions are in the portable record; source snapshots and complete selected histories are in local outputs. The later-year reference fits 43645 historical TRAIN targets, selects four alphas on 8396 year 2014 targets, then freezes before any 2025 forecast. C1/B0 require reproduction of the original weather suite or restoration of hash-matching local checkpoints. The official 2025 MPI Jena URL, clock/unit handling and target construction are in [the prospective plan](../weather-2025-transfer-plan.md).

Raw data, weights, environments and most outputs are intentionally ignored; their local links are not remote downloads. Some launchers bind historical output locations, exact source hashes and the October 16 research cutoff. A later independent run requires new output identities and an explicitly reviewed future deadline/source freeze, not pretending those historical commands are generic launchers. Exact deterministic model bytes across platforms are unverified. Cache-only verification reproduces the recorded analysis without consuming a new final assessment.

Official FordA TEST, historical weather finals and 2025 assessment stay closed. Do not delete claims, resume intentionally paused pooling, reopen finals for tuning, reset elapsed caps or retry a failed scientific run. 2026 remains reserved. New fits/assessments require a separately frozen question; this document does not authorize another run.

## October 16 relocation check

Selected source files were copied into an independent local staging directory. [Verification receipt](../../reports/reproduction-relocation-20261016.json) records the checked commands and limits. This used already installed dependencies; it was not a fresh package installation, a complete publication bundle or repeated model training. Existing uncommitted/untracked source files must be included during human repository preparation; a clone of the current committed history alone does not contain all of this work.

The relocated data restoration and original offline audit passed against hash-matching read-only cached inputs. The complete protocol E2E passed and its derivative SHA-256 exactly matched the retained canonical protocol. No official TEST scoring or weather forecast was run.

## Shared support and source export

The core project path and historical phase-two layout are distinguished in the shared reproduction contract. Phase-two launchers require the parent orchestration source and some sibling time-series helpers/environment; the publication candidate includes those common sources. Old ledgers/claims/caches remain excluded, and old launch commands are not generic future-run instructions.
