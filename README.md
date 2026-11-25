# CMPE 401 — Time-series benchmark

FordA sensor classification and Jena weather forecasting from the supplied Keras examples, with controlled weather changes, architecture diagnosis and stronger temporal references. Both adapted supplied-model runs and the required experimental cycle are complete. For continuation and execution boundaries, start with [the course handoff](../HANDOFF.md); [the checklist](docs/submission-checklist.md) tracks deliverables.

## Course requirements at a glance

| Brief task | Where | Result |
| --- | --- | --- |
| 1. Reproduce both Keras baselines | [What was trained?](reports/benchmark-reflection-2026-10-15.md#what-was-trained) | Jena LSTM: validation MAE 2.439 °C. FordA Transformer: trained, but predicted one class for every example (51.6% TEST). The [root cause](#why-did-the-transformer-predict-one-class-721-times) is explained below. |
| 2. At least three modifications to one baseline (LSTM) | [Three changes](reports/benchmark-reflection-2026-10-15.md#three-changes-and-what-they-teach) | Input length 120→72 (final MAE 2.137 °C vs 2.145 for the baseline), 64 LSTM units (2.167), learning rate 0.0003 (2.220). Persistence scores 4.517. |
| 3. Benchmark-style summary | [Benchmark and reflection](reports/benchmark-reflection-2026-10-15.md) | Controlled weather benchmark, stronger references, FordA study (MLP 86.1% TEST) |
| 4. Which model was easier to understand? | [Answer](reports/benchmark-reflection-2026-10-15.md#which-example-is-easier-to-understand-and-why) | The LSTM: its window, target and error in °C have direct physical meaning. The Transformer's normalization and pooling hid a failure that correct tensor shapes did not reveal. |
| 4. What improvement did you try, and what did you learn? | [Answer](reports/benchmark-reflection-2026-10-15.md#what-improvement-did-you-try-and-what-did-you-learn) | A shorter input window helped slightly. More capacity and a lower learning rate did not, so not every reasonable change improves a model, and a strong cheap reference matters as much as the architecture. |

## Beyond the brief

- **[sealedbench](sealedbench/README.md)**, an installable CLI (v0.3.0) that enforces test-set discipline: each TEST file is registered by hash, claimed in a ledger before any scoring, and scored once. A repeat is refused.
- **Look-ahead audit for forecasts.** It replays a pipeline using only data published by each forecast's issue time and flags hidden dependence on later revisions or releases. It caught all four deliberately leaky pipelines, cleared both causal controls, and was applied to real U.S. GDP releases.
- **Held-out results, each scored once:** 86.1% on FordA (MLP) and 82.1% on FordB (MiniRocket, chosen on development data under a reviewed protocol; 95.9% on development).
- **Root cause found** for the supplied Transformer predicting one class on every example: its pooling makes different signals identical.

## Could the forecaster have known that number yet?

`sealedbench audit-forecast` replays a forecast using only observations published by its issue time. It then tests which kinds of unavailable values change the prediction. In a replay using three published U.S. GDP estimates, an April 26 persistence forecast used 1.6% with the data available that day and 1.4% with hindsight. Across three issue times, the audit detected each of four deliberately leaky adapters and left both causal controls clear. [GDP case study and source releases](reports/lookahead-audit-20261118/bea/README.md) · [Synthetic controls and reproduction](reports/lookahead-audit-20261118/README.md) · [Use the CLI with a forecasting adapter](sealedbench/README.md#audit-a-forecasting-pipeline-for-look-ahead)

Across 24 BEA releases spanning 2022–2024, later revisions improved apparent historical MAE by 0.040 percentage points for persistence and 0.070 for a two-quarter mean over 10 forecasts. Both backtests selected persistence at all seven eligible model-selection dates, giving the same deployed MAE of 1.257 points. [Release ledger, rolling decisions and replay CLI](reports/forecast-selection-20261118/README.md)

## Why did the Transformer predict one class 721 times?

The adapted FordA reproduction predicted class 0 for every development example. A synthetic inference check exposed the representation collapse behind that result. Two different signals, each with 500 values and mean zero, become identical after the supplied model's pooling.

```text
                         Two synthetic inputs, shape (2, 500, 1)
                         A = 250 × (+1), then 250 × (−1)
                         B = (+1, −1) repeated 250 times
                                           │
                         Singleton-channel normalization
                         leaves each sequence plus constants
                                           │
                         ┌─────────────────┴─────────────────┐
                         ▼                                   ▼
                Average 500 time steps              Average the one channel
                supplied pooling                     pooling ablation
                         │                                   │
                         ▼                                   ▼
                Features (2, 1)                      Features (2, 500)
                A and B identical                   Maximum A/B difference 2.0
```

Reproduce this inference-only check from the project root with the [locked environment](#environment-and-reproduction) installed. It constructs both models from the pinned notebook and supplies only the two synthetic signals.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tests/e2e_forda_pooling_features.py
```

The expected receipt has `passed: true`, source feature shape `[2, 1]` with difference `0.0`, and ablation shape `[2, 500]` with difference `2.0`. The separate M/P/A/AP experiment selected an MLP that achieved **86.1% FordA TEST accuracy**. The pooling-only ablation remains partial at 75.45% development accuracy; retaining temporal values alone leaves the singleton-channel normalization in place. [Mechanism, experiment boundaries and evidence](docs/forda-pooling-ablation.md) · [Retained synthetic receipt](reports/forda-pooling-features-20261015.json) · [Separate MLP final assessment](reports/forda-final-2026-10-15.md).

## Findings

The [27-fit external development panel](reports/external-panel-main-recovered-20261020/interpretation.md) is complete and independently audited: FordB/Wafer/ECG200 × M/MiniRocket/FCN × three seeds. MiniRocket passed the prespecified descriptive accuracy/cost screen; FCN won Wafer and ECG200 is small/seed-sensitive. This does not establish universal superiority, equivalence or SOTA. Wafer and ECG200 TEST remain archived and unread. **FordB TEST was then used once (November 21):** the MiniRocket fit selected on development data scored 82.1% (Wilson 95%: 79.3–84.6%) against 95.9% on development. [FordB final](reports/fordb-final-20261121/summary.md)

[Three-seed FordA references](reports/forda-references-20261015/summary.md) and the [negative AP learning-rate follow-up](reports/forda-ap-lr-20261015/summary.md) are complete; no further AP fit is implied. The [2025 weather transfer](reports/weather-transfer-2025-20261015/interpretation.md) found C1−ridge MAE −0.04965°C with a 14-day 95% interval crossing zero. FordA TEST, historical weather finals and 2025 have been assessed and are closed to retuning/repeat scoring; 2026 weather is reserved for the [proposed full-year comparison](docs/weather-2026-transfer.md).

Earlier benchmark outcomes:

| Experiment | Development result | Final result |
| --- | --- | --- |
| Supplied FordA architecture, selected epoch 15 of 25 | 51.3176% accuracy; all 721 predictions class 0, equal to majority reference | Official TEST51.5909% accuracy |
| Fresh M/P/A/AP study, development-selected MLP M | 87.1012% accuracy, epoch50 | Official TEST86.0606% (1136/1320); conditional95% Wilson84.09–87.82% |
| Cleaned weather B0: 120 observations, 32 units, learning rate 0.001 | MAE 2.0939°C | MAE 2.1452°C |
| C1: 72 observations only | MAE 2.0684°C | MAE 2.1368°C |
| C2: 64 units only | MAE 2.0973°C | MAE 2.1665°C |
| C3: learning rate 0.0003 only | MAE 2.1515°C | MAE 2.2197°C |
| Weather persistence reference | MAE 4.4467°C | MAE 4.5173°C |

C1 was selected from development data before final evaluation. Its final gain over B0 is small and descriptive. Raw-example weather validation overlaps 17,002 of 17,121 cleaned final timestamps, so those dates are not wholly blind across both tracks. No retuning followed final weather scores. FordA and weather measure different tasks; their scores do not rank Transformer versus LSTM architectures.

[Frozen FordA final assessment](reports/forda-final-2026-10-15.md) · [Four-arm development study](reports/forda-study-2026-10-15.md) · [Benchmark and required reflection](reports/benchmark-reflection-2026-10-15.md) · [weather development results](reports/weather-experiments-20261003T034110177251Z.md) · [weather final results](reports/final-weather-and-forda-pilot-2026-10-09.md) · [FordA negative baseline](reports/forda-full-2026-10-14.md).

## Reusable evaluation harness

[`sealedbench`](sealedbench/README.md) packages this project's leakage rules as an installable tool. Development runs see a TRAIN-only split, while an audit hook refuses TEST access (including via symlinks and hard links) and network use. Selection follows a rule declared in advance. The ledger permits one final per TEST set, claimed before TEST is read; earlier closures such as FordA's are recorded too. [Verified report](reports/sealedbench-20261027/summary.md): 10 process groups, an offline wheel install, and a FordA TRAIN-only demonstration in which the closed TEST set was refused. No TEST set was scored and no historical runner changed.

The [saved-model path](sealedbench/README.md#score-a-previously-fitted-panel-model) loads a preselected panel checkpoint, reproduces its recorded development predictions and scores without refitting. [Keras and MiniRocket verification](reports/sealed-panel-artifacts-20261117/summary.md) used synthetic data.

## Models, data and adaptations

FordA contains 3,601 official TRAIN and 1,320 TEST sequences of 500 values with a binary target. TRAIN alone supplies a stratified 2,880/721 training/development split. The adapted reproduction uses batch 8 rather than upstream batch 64, seed 401, Adam 0.0001, four Transformer blocks and development-cross-entropy early stopping. The completed run took 2 h 22 min 55 s and selected epoch 15 after 25 epochs. Source architecture is pinned, but this is not an untouched notebook execution.

Static diagnosis and actual inference show that singleton-channel normalization followed by time averaging collapses the supplied FordA representation. Both exact upstream code files contain that pooling choice; the published model summary instead displays a 500-wide pooled vector. The new ablation changes pooling to retain 500 temporal features. It leaves singleton-channel normalization unchanged, so it cannot establish learned attention. Original source, weights and negative results remain intact. See [pooling investigation and continuation](docs/forda-pooling-ablation.md). Its latest complete development epoch reached 75.4508% accuracy, but the run is partial and automatic continuation is disabled. The new [M/P/A/AP study](docs/forda-attention-study.md) compares an MLP, position-aware pointwise blocks, attention without positions, and attention with positions; the [resource pilots](docs/forda-study-pilots.md) determine its fixed budget without using pilot accuracy.

The raw supplied weather track uses seven features, 120 observations sampled every six rows, a 32-unit LSTM and a nominal 13-hour target separation. It completed six epochs, selected epoch 1, with validation MAE 2.4390°C. The cleaned benchmark independently fixes an hourly grid, an exact 12-hour horizon, training-only normalization and common chronological target sets: 43,645 train, 8,396 development and 17,121 final. B0/C1/C2/C3 modify one setting at a time. [Evaluation protocol](docs/evaluation-protocol.md).

## Environment and reproduction

Use Python 3.12 and the TensorFlow backend. The [locked dependencies](requirements.lock.txt), [source manifest](notebooks/sources.json) and [data audit](reports/data-audit.json) record the installed runtime and exact provenance. Original Keras notebooks are pinned to revision `09fead820fa3aa993a6b49e62f97030a0452ae81`, with published outputs cleared and a local setup cell added; upstream model/training cells are preserved. [Source notes and license](notebooks/SOURCES.md).

From the project root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -B scripts/restore_data.py --output outputs/data-restoration
.venv/bin/python -B scripts/prepare_data.py --check
.venv/bin/python -B tests/e2e_protocol.py
```

The restoration command uses the retained audit’s pinned URLs, sizes and hashes; it restores missing assets without rewriting the audit. Choose a new receipt directory on every invocation. Existing mismatched files or interrupted `.restore-partial` evidence cause a refusal and remain intact. For a cache-only check, add `--offline`. A relocated synthetic restoration E2E and verification of all four real cached assets passed: [synthetic restoration checks](reports/data-restoration-e2e-20261016.json) and [real cached-asset verification](reports/data-restoration-cache-verification-20261016.json). This does not establish a fresh remote installation or retraining.

Package/data setup requires public downloads; measured training uses verified local data. The protocol E2E prints its new output path. Current FordA runners use the historical canonical path `outputs/protocol-20260926T181423583378Z`. On a fresh clone, use the [verified protocol installer](docs/protocol-install.md) to check the newly generated derivative against retained hashes/metadata and install its three files at that canonical name. It refuses any existing historical directory; check-only verifies one without mutation. [Relocated synthetic and actual-byte installation](reports/protocol-install-20261027/summary.md) passed with no numerical/model packages. The legacy fixed-path dependency remains explicit; full clean-clone training is unverified.

Historical FordA training/recovery recipes are in [baseline training](docs/forda-training.md), [pooling ablation](docs/forda-pooling-ablation.md) and [study training](docs/forda-study-training.md). These describe separate preserved experiments; the partial pooling run remains paused. Any fresh independent reproduction needs a fresh output identity, appropriate current resource budget and one heavy job at a time. Do not resume a completed/failed/expired run merely to continue project work.

For weather reproduction, use [bounded weather commands](docs/weather-training.md). The completed suite's `suite.json` records exact raw/B0/C1/C2/C3 commands; [saved final predictions and verification](outputs/weather-final-20261009/verification.json) support inspection without repeat final scoring. Do not tune on those completed final results. Models, environments, downloaded data and large outputs are ignored by Git; source, locked dependencies, provenance and reproduction instructions form the shareable deliverable. No claim is made that ignored local artifact links are accessible from a fresh remote clone.

## Requirements and readiness

[Requirement-by-requirement checklist](docs/submission-checklist.md) maps completed experiments, caveats and remaining review/publication/submission actions. [Phase-two reproduction](docs/phase2-reproduction.md) covers later recipes and limitations. Both instructor-defined projects are required, 30% combined and due December 13: documented repository, source, models or reproduction instructions, results and comprehensive README. No separate paper/video requirement was identified for these two projects.

Full clean-clone retraining is unverified. Large ignored local artifacts are not uploaded assets; source/report files remain uncommitted. Publication and submission have not occurred. Dated reports/protocols are historical evidence; their old pending-status statements do not override [the current handoff](../HANDOFF.md).

October23 [isolated-source reproduction checks](reports/isolated-source-20261023/summary.md) passed for synthetic/CLI/report paths. A fresh stdlib environment was used where sufficient; numerical checks reused installed environments. Subsequent [fresh main-environment verification](reports/fresh-main-environments-20261023/summary.md) passed actual installation, exact package/import checks and selected source acceptance. Full scientific retraining remains unverified.
