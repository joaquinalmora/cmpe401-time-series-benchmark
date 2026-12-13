# Results and evidence

The [benchmark and reflection report](benchmark-reflection-2026-10-15.md) summarizes both Keras examples and the three controlled LSTM modifications. The October results below include the [three-seed FordA references](forda-references-20261015/summary.md), [learning-rate follow-up](forda-ap-lr-20261015/summary.md) and [2025 weather assessment](weather-transfer-2025-20261015/summary.md). The November studies completed the [pooling ablation](forda-round2-20261130/summary.md) and tested the [revised weather model on 2026 data](weather-round2-20261130/summary.md).

## Weather forecasting

All cleaned variants use identical chronological target sets, an exact 12-hour horizon and training-only normalization. The changes are applied individually relative to B0. Development MAE selects C1 before final assessment; negative changes are retained.

| Configuration | Development MAE °C | Final MAE °C | Training wall s |
|---|---:|---:|---:|
| B0: 120 observations, 32 units, Adam 0.001 | 2.0939 | 2.1452 | 50.0 |
| C1: 72 observations only | 2.0684 | 2.1368 | 35.2 |
| C2: 64 units only | 2.0973 | 2.1665 | 101.6 |
| C3: learning rate 0.0003 only | 2.1515 | 2.2197 | 55.1 |
| Last-observation persistence | 4.4467 | 4.5173 | — |

![Cleaned weather learning curves](figures/weather-cleaned-learning-curves.png)

![Weather development comparison](figures/weather-development-comparison.png)

The raw supplied-example track is separate: six epochs, selected epoch 1, validation MAE 2.4390°C, nominal 13-hour horizon, raw anomalies retained, and 321.8s training wall time. Its score is not directly comparable with the cleaned protocol. Original raw validation exposes 17,002 of 17,121 cleaned final dates. The cleaned 2015–16 target set is internally disjoint but overlaps raw-track validation. The small C1−B0 final difference is descriptive, not an across-seed significance result; the original cleaned checkpoints were not revised. On the separately frozen, previously unassessed 2025 period, C1 MAE is 2.3034°C versus ridge 2.3530°C; the paired 14-day interval for C1−ridge [−0.15641,+0.05255]°C crosses zero. This establishes neither superiority nor equivalence. The separate November study used the 2026 targets.

[Development settings and all outcomes](weather-experiments-20261003T034110177251Z.md) · [final assessment](final-weather-and-forda-pilot-2026-10-09.md) · [byte-identical shareable figure copies](weather-figure-copies-20261015.json). Completed weather artifacts were not changed to prepare this page.

### Second round of LSTM changes

The shorter window (C1) reduced historical final MAE by 0.0084 °C in a single run. C1 and the lower learning rate both selected the last available epoch. The second round extended training and compared three seeds per setting using rules fixed in advance. Model selection preceded the 2026 download.

| Candidate (from C1) | Development MAE °C, mean of 3 seeds |
| --- | ---: |
| C1 again, 10 epochs | 2.059 |
| Up to 40 epochs (L) | 2.004 |
| L + hour of day and day of year as inputs | 1.943 |
| L + predict the change from the last temperature | 1.985 |
| L + a second LSTM layer with dropout | 2.013 (did not help) |
| **L + clock inputs + predict the change (selected)** | **1.937** |

| On 2026 (7,835 targets, January 8 to November 30) | MAE °C |
| --- | ---: |
| **Round-2 model, three seeds averaged** | **2.058** |
| C1, round 1's model | 2.306 |
| Ridge on lagged features | 2.422 |
| Persistence | 5.274 |

The round-2 model beats C1 by 0.25 °C (95% interval 0.19 to 0.32). Averaging three seeds accounts for 0.06 °C of that and the changes for 0.19 °C. The clearest gains came from March through November. Errors were similar in January and February. [Full report](weather-round2-20261130/summary.md) · [Protocol](../docs/weather-round2-protocol.md)

The development table averages three individual MAEs. Averaging their forecasts first gives a development MAE of 1.9144 °C for the selected model. The 2026 evaluation uses that same forecast average.

## FordA classification

| Track | Training status | Development accuracy | Development CE | Official TEST |
|---|---|---:|---:|---|
| Supplied architecture | Complete: 25 epochs, selected 15 | 51.3176% (370/721), all majority class | 0.692800 | 51.5909% |
| October pooling ablation | Partial: 7 complete epochs plus 1,232 examples of epoch 8 | 75.4508% at epoch 7 | 0.504235 | Excluded; partial diagnostic |
| November pooling ablation | 52 epochs, selected 42 | 84.88% | 0.3759 | Development only |
| Fresh MLP arm M | Complete: 50 epochs, selected 50 | 87.1012% (628/721) | 0.322233 | 86.0606% (1136/1320) |
| P: pointwise+positions | 18 epochs, selected 8 | 51.3176% | 0.692620 | 51.5909% |
| A: attention | 50 epochs, selected 49 | 54.5076% | 0.686111 | 53.8636% |
| AP: attention+positions | 15 epochs, selected 5 | 51.3176% | 0.692665 | 51.5909% |

M completed 18,000 optimizer updates in 181.96 seconds. Its selected checkpoint hash, accuracy and cross entropy were independently verified from saved predictions; the complete family and final assessment are documented in the [development study](forda-study-2026-10-15.md) and [frozen final report](forda-final-2026-10-15.md). [M verification](forda-study-M-20261015-verification.json).

The supplied model's singleton-channel normalization and time averaging collapse its representation. The pooling-only ablation retains temporal values while leaving those normalization branches degenerate, so it cannot prove learned attention. Fresh P/A/AP use width-32 feature normalization and shared corresponding initializations. AP−A tests positions conditional on attention; AP−P compares attention with the specified pointwise replacement. M has a different parameter count. This is one exploratory seed, not a full factorial or general ranking of architectures.

![FordA learning curves for the four model variants](figures/forda-study-learning-curves-20261015.png)

[Original negative result](forda-full-2026-10-14.md) · [pooling diagnosis](../docs/forda-pooling-ablation.md) · [frozen study plan](forda-study-plan-20261015.json) · [architecture](../docs/methods/forda-attention-study.md) · [cost pilots](../archive/notes/forda-study-pilots.md) · [training/recovery](../docs/methods/forda-study-training.md).

## Interpretation

FordA classification accuracy and weather forecast error use different tasks and units. They cannot rank the Transformer against the LSTM. The FordA checks covered histories, checkpoint hashes, row identities, metrics and conditional intervals. Later development work left the original TEST results unchanged. See the [reproduction instructions](../README.md#environment-and-reproduction) for source files, dependencies, data and local artifacts.

<details>
<summary>External classification study, October 20</summary>

The MLP, MiniRocket and FCN each ran with three seeds on FordB, Wafer and ECG200 for 27 fits in total. MiniRocket met the accuracy criterion on two of three tasks. The overall ratio of median worker times was 8.237 to 1 in MiniRocket's favor, above the required factor of five. FCN was more accurate on Wafer and faster on ECG200. All three TEST sets were reserved at this stage. The [subsequent FordB assessment](fordb-final-20261121/summary.md) evaluated MiniRocket on TEST.

[Full per-seed table](external-panel-main-recovered-20261020/summary.md) · [Interpretation and figure](external-panel-main-recovered-20261020/interpretation.md) · [Independent audit](external-panel-main-recovered-20261020/independent-review.json) · [Completion record](external-panel-main-recovered-20261020/completion.json)

</details>
