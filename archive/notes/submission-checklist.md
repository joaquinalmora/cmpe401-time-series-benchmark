# Time-series project requirements

CMPE 401 instructor-defined project 2, due December 13, 2026. The two instructor-defined projects together account for 30% of the course grade.

| Requirement | Evidence |
| --- | --- |
| Train both Keras baselines and record observations | [Weather LSTM and FordA Transformer](../../reports/benchmark-reflection-2026-10-15.md#what-was-trained), [adaptations to the examples](../../notebooks/SOURCES.md) and [one-class diagnosis](../../docs/forda-pooling-ablation.md#why-change-pooling) |
| Make three meaningful changes to one model | [LSTM input length, hidden size and learning rate](../../reports/benchmark-reflection-2026-10-15.md#three-changes-and-what-they-teach), each varied separately |
| Organize a benchmark | [Benchmark and reflection](../../reports/benchmark-reflection-2026-10-15.md) and [results by split](../../README.md#results) |
| Which model was easier to understand, and why? | [Model comparison](../../reports/benchmark-reflection-2026-10-15.md#which-example-is-easier-to-understand-and-why) |
| What improvement did you try, and what did you learn? | [Improvements and lessons](../../reports/benchmark-reflection-2026-10-15.md#what-improvement-did-you-try-and-what-did-you-learn) |
| Provide a documented repository and reproduction instructions | [Setup and usage](../../README.md#environment-and-reproduction), [data preparation](../../scripts/restore_data.py) and [protocol installation](../../docs/protocol-install.md) |

## Further experiments

The [second LSTM round](../../reports/weather-round2-20261130/summary.md) compared three seeds per setting. On the 2026 test period the selected ensemble reached 2.058 °C MAE against 2.306 °C for C1. The [2025 assessment](../../reports/weather-transfer-2025-20261015/summary.md) separately compared the original models against ridge regression.

The [FordA MLP](../../reports/forda-final-2026-10-15.md) reached 86.06% on official TEST. The [pooling correction and patch Transformer](../../reports/forda-round2-20261130/summary.md) reached 84.88% and 90.85% on development data only. For an independent dataset, [MiniRocket scored 82.10% on FordB TEST](../../reports/fordb-final-20261121/summary.md). The [sealedbench tool](../../sealedbench/README.md) records model selection and guards against repeated test access.
