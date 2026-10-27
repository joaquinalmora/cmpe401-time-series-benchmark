# Results and evidence

Weather reproduction, three controlled modifications and final evaluation are complete. The supplied FordA architecture completed training but stayed at majority accuracy. The pooling-only ablation is preserved as a partial diagnostic; the fresh M/P/A/AP development study and its frozen official TEST assessment are complete. The original phase-two batch is also complete: [three-seed temporal references](forda-references-20261015/summary.md), [negative AP follow-up](forda-ap-lr-20261015/summary.md) and [frozen 2025 weather assessment](weather-transfer-2025-20261015/summary.md). These are bounded empirical results, not a SOTA claim. The pooling diagnostic remains partial; repository review and submission remain unfinished.

## External classification extension — October20

All27prespecified M/MiniRocket/FCN fits across FordB, Wafer and ECG200, three seeds each, completed. MiniRocket passed the descriptive two-of-three accuracy/5×cost screen, with8.237×lower overall median full-worker cost. FCN retained a real accuracy advantage on Wafer and was faster on the tiny ECG200 task; this is a task-specific tradeoff. All new TEST sets remain closed. [Full per-seed table](external-panel-main-recovered-20261020/summary.md) · [Interpretation and figure](external-panel-main-recovered-20261020/interpretation.md) · [Independent audit](external-panel-main-recovered-20261020/independent-review.json) · [Ending/accounting](external-panel-main-recovered-20261020/completion.json).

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

The raw supplied-example track is separate: six epochs, selected epoch 1, validation MAE 2.4390°C, nominal 13-hour horizon, raw anomalies retained, and 321.8s training wall time. Its score is not directly comparable with the cleaned protocol. Original raw validation exposes 17,002 of 17,121 cleaned final dates. The cleaned 2015–16 target set is internally disjoint but overlaps raw-track validation. The small C1−B0 final difference is descriptive, not an across-seed significance result; the original cleaned checkpoints were not revised. On the separately frozen, previously unassessed 2025 period, C1 MAE is 2.3034°C versus ridge 2.3530°C; the paired 14-day interval for C1−ridge [−0.15641,+0.05255]°C crosses zero. This does not establish superiority or equivalence, and 2026 remains reserved.

[Development settings and all outcomes](weather-experiments-20261003T034110177251Z.md) · [final assessment](final-weather-and-forda-pilot-2026-10-09.md) · [byte-identical shareable figure copies](weather-figure-copies-20261015.json). Completed weather artifacts were not changed to prepare this page.

## FordA classification

| Track | Training status | Development accuracy | Development CE | Official TEST |
|---|---|---:|---:|---|
| Supplied architecture | Complete: 25 epochs, selected 15 | 51.3176% (370/721), all majority class | 0.692800 | 51.5909% |
| Pooling-only ablation | Partial: 7 complete epochs plus 1,232 examples of epoch 8 | 75.4508% at epoch 7 | 0.504235 | Excluded; partial diagnostic |
| Fresh MLP arm M | Complete: 50 epochs, selected 50 | 87.1012% (628/721) | 0.322233 | 86.0606% (1136/1320) |
| P: pointwise+positions | Complete18epochs, selected8 | 51.3176% | 0.692620 | 51.5909% |
| A: attention | Complete50epochs, selected49 | 54.5076% | 0.686111 | 53.8636% |
| AP: attention+positions | Complete15epochs, selected5 | 51.3176% | 0.692665 | 51.5909% |

M completed 18,000 optimizer updates in 181.96 seconds. Its selected checkpoint hash, accuracy and cross entropy were independently verified from saved predictions; the complete family and final assessment are documented in the [development study](forda-study-2026-10-15.md) and [frozen final report](forda-final-2026-10-15.md). [M verification](forda-study-M-20261015-verification.json).

The supplied model's singleton-channel normalization and time averaging collapse its representation. The pooling-only ablation retains temporal values while leaving those normalization branches degenerate, so it cannot prove learned attention. Fresh P/A/AP use width-32 feature normalization and shared corresponding initializations. AP−A tests positions conditional on attention; AP−P compares attention with the specified pointwise replacement. M has a different parameter count. This is one exploratory seed, not a full factorial or general ranking of architectures.

[Original negative result](forda-full-2026-10-14.md) · [pooling diagnosis](../docs/forda-pooling-ablation.md) · [frozen study plan](forda-study-plan-20261015.json) · [architecture](../docs/forda-attention-study.md) · [cost pilots](../docs/forda-study-pilots.md) · [training/recovery](../docs/forda-study-training.md).

## Interpretation and next evidence

The two supplied examples measure different tasks and units; their scores do not establish Transformer-versus-LSTM superiority. [Required benchmark/reflection](benchmark-reflection-2026-10-15.md) discusses clarity, modifications and lessons. FordA family/final curves, checkpoint hashes, row identities, metrics and conditional intervals passed independent cached-only verification. The one frozen final assessment is complete. Original final data are now exposed; new research needs a separate prospective protocol and must preserve these historical results. No reshuffle of exposed final data creates a pristine holdout.

The complete documented repository is still being finalized. Source, dependencies, provenance and reproduction instructions are the shareable deliverable; ignored local artifacts are not automatically uploaded. Human review, GitHub publication and Canvas submission remain unperformed.
