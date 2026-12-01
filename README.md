# CMPE 401 — Time-series benchmark

FordA sensor classification and Jena weather forecasting from the two Keras examples in the brief, with controlled changes, a diagnosis of the Transformer's failure and stronger references. A second round of LSTM changes cut the 12-hour forecast error on unseen 2026 data from 2.31 °C to 2.06 °C. CMPE 401 instructor-defined project 2. [Checklist](docs/submission-checklist.md)

## Course requirements at a glance

| Brief task | Where | Result |
| --- | --- | --- |
| 1. Reproduce both Keras baselines | [What was trained?](reports/benchmark-reflection-2026-10-15.md#what-was-trained) | Jena LSTM: validation MAE 2.439 °C. FordA Transformer: trained, but predicted one class for every example (51.6% TEST). The [root cause](#why-did-the-transformer-predict-one-class-721-times) is explained below. |
| 2. At least three modifications to one baseline (LSTM) | [Three changes](reports/benchmark-reflection-2026-10-15.md#three-changes-and-what-they-teach), [second round](reports/weather-round2-20261130/summary.md) | Round 1: input length 120→72 (final MAE 2.137 °C vs 2.145), 64 units (2.167), learning rate 0.0003 (2.220). Round 2, three seeds each: longer training, clock inputs and predicting the change helped; a second layer did not. Tested once on 2026: 2.058 °C against 2.307 for round 1's model. |
| 3. Benchmark-style summary | [Benchmark and reflection](reports/benchmark-reflection-2026-10-15.md) | Controlled weather benchmark, stronger references, FordA study (MLP 86.1% TEST) |
| 4. Which model was easier to understand? | [Answer](reports/benchmark-reflection-2026-10-15.md#which-example-is-easier-to-understand-and-why) | The LSTM: its window, target and error in °C have direct physical meaning. The Transformer's normalization and pooling hid a failure that correct tensor shapes did not reveal. |
| 4. What improvement did you try, and what did you learn? | [Answer](reports/benchmark-reflection-2026-10-15.md#what-improvement-did-you-try-and-what-did-you-learn) | Round 1's changes were within seed noise. Training until the model stopped improving, giving it the time of day and year, and predicting the change cut 2026 error by 0.25 °C. |

## Second round of LSTM changes

Round 1's best change beat the baseline by 0.008 °C, from one run each, and two runs were still improving when the 10-epoch cap stopped them. In round 2, each candidate trained with three seeds, the selection rules were written before any run, and the chosen model was tested once on 2026 data downloaded after the choice was frozen.

| Candidate (from C1) | Development MAE °C, mean of 3 seeds |
| --- | ---: |
| C1 again, 10 epochs | 2.059 |
| Up to 40 epochs (L) | 2.004 |
| L + hour of day and day of year as inputs | 1.943 |
| L + predict the change from the last temperature | 1.985 |
| L + a second LSTM layer | 2.014 (did not help) |
| **L + clock inputs + predict the change (selected)** | **1.937** |

| On 2026 (7,835 targets, January 8 to November 30) | MAE °C |
| --- | ---: |
| **Round-2 model, three seeds averaged** | **2.058** |
| C1, round 1's model | 2.307 |
| Ridge on lagged features | 2.422 |
| Persistence | 5.274 |

The round-2 model beats C1 by 0.25 °C (95% interval 0.19 to 0.32). Averaging three seeds accounts for 0.06 °C of that and the changes for 0.19 °C. The gain comes from March to November; in January and February it matches C1. [Full report](reports/weather-round2-20261130/summary.md) · [Protocol](docs/weather-round2-protocol.md)

## Beyond the brief

- **[sealedbench](sealedbench/README.md)**, an installable CLI (v0.3.0) that enforces test-set discipline: each TEST file is registered by hash, claimed in a ledger before any scoring, and scored once. A repeat is refused.
- **Look-ahead audit for forecasts.** It replays a pipeline using only data published by each forecast's issue time and flags hidden dependence on later revisions or releases. It caught all four deliberately leaky pipelines, cleared both causal controls, and was applied to real U.S. GDP releases.
- **Held-out results, each scored once:** 86.1% on FordA (MLP) and 82.1% on FordB (MiniRocket, chosen on development data under a reviewed protocol; 95.9% on development).
- **Root cause found** for the supplied Transformer predicting one class on every example: its pooling makes different signals identical. Fixing that one setting takes it from 51.3% to 84.9% on development data.
- **A patch Transformer** (PatchTST-style, 25 patches of 20 readings) reached a 90.8% median development accuracy over three seeds; the same model without attention reached 89.3%. [Report](reports/forda-round2-20261130/summary.md)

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

The expected receipt has `passed: true`, source feature shape `[2, 1]` with difference `0.0`, and ablation shape `[2, 500]` with difference `2.0`. The separate M/P/A/AP experiment selected an MLP that achieved **86.1% FordA TEST accuracy**. With only the pooling changed, the supplied model trained to **84.9% development accuracy** (November 30), close to the roughly 85% the tutorial reports; its attention blocks still normalize a single channel, so this shows the pooling was the failure, not that attention learns. A patch Transformer reached a 90.8% median. [FordA round 2](reports/forda-round2-20261130/summary.md) [Mechanism, experiment boundaries and evidence](docs/forda-pooling-ablation.md) · [Retained synthetic receipt](reports/forda-pooling-features-20261015.json) · [Separate MLP final assessment](reports/forda-final-2026-10-15.md).

## Results

| Experiment | Development | Final |
| --- | --- | --- |
| Supplied FordA Transformer, epoch 15 of 25 | 51.32%, every prediction class 0 | 51.59% official TEST |
| MLP selected from the M/P/A/AP study | 87.10% | 86.06% official TEST (Wilson 95%: 84.09–87.82%) |
| Weather B0: 120 observations, 32 units, learning rate 0.001 | MAE 2.0939 °C | MAE 2.1452 °C |
| C1: 72 observations | MAE 2.0684 °C | MAE 2.1368 °C |
| C2: 64 units | MAE 2.0973 °C | MAE 2.1665 °C |
| C3: learning rate 0.0003 | MAE 2.1515 °C | MAE 2.2197 °C |
| Weather persistence | MAE 4.4467 °C | MAE 4.5173 °C |
| Round 2: L + clock inputs + change target, 3 seeds averaged | MAE 1.9144 °C | MAE 2.0580 °C on 2026 (C1: 2.3065 °C) |
| MiniRocket on FordB (external panel) | 95.9% | 82.1% official TEST (Wilson 95%: 79.3–84.6%) |

C1 was chosen on development data before the final scores were opened; its gain over B0 is small. The raw example's validation period overlaps 17,002 of the 17,121 cleaned final timestamps, so those dates were not fully blind. FordA and weather measure different tasks, so their scores do not rank Transformers against LSTMs. One year later, C1 still beat persistence on 2025 data but not clearly a lagged ridge regression ([2025 transfer](reports/weather-transfer-2025-20261015/interpretation.md)). The round-2 model's final row is a separate test on 2026; the 2015–2016 final was not scored again.

[Benchmark and reflection](reports/benchmark-reflection-2026-10-15.md) · [FordA final](reports/forda-final-2026-10-15.md) · [Four-arm study](reports/forda-study-2026-10-15.md) · [Three-seed references](reports/forda-references-20261015/summary.md) · [External panel](reports/external-panel-main-recovered-20261020/interpretation.md) · [FordB final](reports/fordb-final-20261121/summary.md) · [Weather development](reports/weather-experiments-20261003T034110177251Z.md) · [Weather final](reports/final-weather-and-forda-pilot-2026-10-09.md)

## sealedbench

[`sealedbench`](sealedbench/README.md) packages this project's leakage rules as an installable tool. Development runs see only TRAIN data, an audit hook refuses TEST and network access, selection follows a rule declared in advance, and a ledger allows one final per TEST set, claimed before TEST is read. It can also score a saved checkpoint without refitting, and audit forecasts for look-ahead. [Verification](reports/sealedbench-20261027/summary.md) · [Saved-model scoring](reports/sealed-panel-artifacts-20261117/summary.md)

## Models and data

FordA has 3,601 official TRAIN and 1,320 TEST series of 500 values with two classes; TRAIN alone supplies a stratified 2,880/721 training and development split. The reproduction uses batch 8 rather than the example's 64, seed 401, Adam at 0.0001 and four Transformer blocks, so it is not an untouched notebook run. The new M/P/A/AP study compares an MLP, position-aware pointwise blocks, attention without positions and attention with positions ([design](docs/forda-attention-study.md)).

The weather benchmark uses seven features on an hourly grid, an exact 12-hour horizon, normalization fitted on training data only, and fixed chronological targets: 43,645 train, 8,396 development and 17,121 final. B0, C1, C2 and C3 change one setting at a time ([evaluation protocol](docs/evaluation-protocol.md)).

## Environment and reproduction

Use Python 3.12 with the TensorFlow backend. The original Keras notebooks are pinned to revision `09fead820fa3aa993a6b49e62f97030a0452ae81` ([sources and license](notebooks/SOURCES.md)). From the project root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -B scripts/restore_data.py --output outputs/data-restoration
.venv/bin/python -B scripts/prepare_data.py --check
.venv/bin/python -B tests/e2e_protocol.py
```

Data restoration checks pinned URLs, sizes and hashes and refuses to overwrite mismatched files; use a new output directory each time. On a fresh clone, install the generated protocol files with the [protocol installer](docs/protocol-install.md). Training recipes are in [FordA training](docs/forda-training.md), [study training](docs/forda-study-training.md), [pooling ablation](docs/forda-pooling-ablation.md) and [weather training](docs/weather-training.md); always use a fresh output path and never resume a completed run. [Later recipes and limits](docs/phase2-reproduction.md).

Fresh installation and selected source checks passed ([verification](reports/fresh-main-environments-20261023/summary.md)); full retraining from a clean clone has not been verified. Models, environments, downloaded data and large outputs stay out of Git.
