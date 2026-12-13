# Weather transfer to 2025

All five methods made 12-hour forecasts for the same 8,581 targets from January 8, 2025 at 11:10 through December 31 at 23:10. Errors are in °C. Ridge regression used α = 1, selected on 2014 development data before the 2025 evaluation.

| Recipe | MAE | RMSE | Bias (prediction−truth) |
| --- | ---: | ---: | ---: |
| persistence | 5.0031 | 6.4123 | +0.0003 |
| daily_seasonal | 2.6155 | 3.3950 | +0.0090 |
| ridge | 2.3530 | 2.9915 | +0.0109 |
| C1 | 2.3034 | 2.8755 | +0.1332 |
| B0 | 2.3636 | 2.9481 | +0.3094 |

The primary MAE difference (C1 minus ridge) was −0.0496 °C. The 95% moving-block bootstrap interval was −0.1564 to +0.0526 °C, using 2,000 resamples of 14-day blocks (seed 419). Negative differences favor C1. The interval includes zero, so the results leave the advantage over ridge uncertain.

Inference took 12.28 s, with peak sampled memory of 0.458 GB. The shared ledger records ridge preparation and quality checks separately.

The evaluation used the same station, the original 2009–2013 normalization and the frozen neural weights. Changes in instrumentation or conditions over time could affect performance. This single-station comparison cannot establish climate effects or transfer to other stations. The 2025 assessment ran once without retuning. Monthly rankings are descriptive. The original final results remain unchanged. At the time, 2026 was reserved for a [separate assessment](../weather-round2-20261130/summary.md).

[Frozen method](../../docs/weather-2025-transfer-plan.md) · [Execution details](../../docs/weather-2025-transfer-execution.md) · [All results](results.json) · [Cached verification](verification.json).

![Monthly descriptive errors](monthly-mae.png)

[Interpretation and limitations](interpretation.md) · [Independent cached audit](independent-review.md).
