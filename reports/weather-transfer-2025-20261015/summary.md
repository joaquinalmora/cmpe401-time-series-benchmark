# Frozen2025weather transfer

Completed 8581 common12-hour targets, 2025-01-08 11:10:00 through 2025-12-31 23:10:00. All values are degreesCelsius. Ridgealpha1 was selected on2014development before2025assessment.

| Recipe | MAE | RMSE | Bias (prediction−truth) |
| --- | ---: | ---: | ---: |
| persistence | 5.0031 | 6.4123 | +0.0003 |
| daily_seasonal | 2.6155 | 3.3950 | +0.0090 |
| ridge | 2.3530 | 2.9915 | +0.0109 |
| C1 | 2.3034 | 2.8755 | +0.1332 |
| B0 | 2.3636 | 2.9481 | +0.3094 |

Primary C1−ridgeMAE: -0.0496;14-calendar-day moving-block95%interval [-0.1564, +0.0526],2000resamples/seed419. An interval crossing zero is inconclusive. Negative values favorC1.

Inference supervisedwall12.28s; sampledpeak0.458GB. Ridgepreparation and QA are separately recorded in the shared ledger.

Same documented station/laterperiod, with original2009–2013normalization and frozen neuralweights. Instrumentation/temporal shift can contribute; this does not isolate climatechange or cross-station generalization. One exposed2025assessment, no retuning;2026 remains reserved. Historical weatherfinals remain unchanged. Monthly comparisons are descriptive, not extra selection criteria.

[Frozen method](../../docs/weather-2025-transfer-plan.md) · [Execution details](../../docs/weather-2025-transfer-execution.md) · [All results](results.json) · [Cached verification](verification.json).

![Monthly descriptive errors](monthly-mae.png)

[Interpretation and limitations](interpretation.md) · [Independent cached audit](independent-review.md). The primary interval crosses zero; superiority over ridge is inconclusive.
