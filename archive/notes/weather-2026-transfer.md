# Full-year 2026 Jena comparison

> **November 17 proposal for a full year.** The [2026 evaluation](../../reports/weather-round2-20261130/summary.md) used January 8 through November 30.

Prepared November 17, 2026. The question is whether the frozen 72-observation LSTM (C1) has lower mean absolute error than the frozen lagged ridge model on the next full calendar year at the same station. The 2025 estimate for C1 minus ridge was −0.04965 °C, with a 95% block interval of [−0.15641, +0.05255] °C. [2025 result](../../reports/weather-transfer-2025-20261015/interpretation.md)

**Status.** Proposed follow-up, with 2026 reserved and unread. The station index lists a rolling 2026 archive. Wait for the completed annual Beutenberg rooftop release and the owner's one-time authorization. Much of 2026 predates the October model freeze. The prospective element is the evaluation decision before inspecting this year's observations or scores. [Station index](https://www.bgc-jena.mpg.de/wetter/weather_data.html)

## Comparison

1. Reuse the previously selected C1 and B0 checkpoints, original training normalization, and the already fitted 63-feature ridge model (alpha 1). Verify their historical hashes. Preserve persistence and daily seasonal forecasts as descriptive controls. [Preprocessing and models](../../docs/weather-2025-transfer-plan.md)
2. Use 2026 data alone, the original seven features and their units, the same fixed hourly :10 MEZ grid, and the exact 12-hour target horizon. Carry forward the duplicate, missing-value and common 168-observation context rules. The eligible target window is January 8 at 11:10 through December 31 at 23:10, at most 8,581 hours. Publish coverage and keep time gaps in the uncertainty calculation.
3. Before inference, bind the annual archive, CSV, schema audit, common eligible timestamps, historical artifact identities, scoring source and fresh resource limits. The 2025 preparation script hard-codes its year and exact complete count. Verify the new year-specific preparation with synthetic missing-hour and year-boundary cases first. Unexplained unit, clock or schema changes require resolution before scoring.
4. Report the paired C1 minus ridge MAE in °C with the original 2,000 noncircular 14-day moving-block replicates and seed 419. An interval spanning zero leaves superiority unresolved. Report MAE, RMSE, bias, monthly results and support for each method as secondary descriptions. Report 2025 and 2026 side by side using their original denominators. [Uncertainty method](../../docs/weather-2025-transfer-execution.md)
5. Apply the project's normal independent review and one-use claim before a future real assessment. Keep the old run and its consumed budget intact. The deliverable is one year-specific result for this station, including exclusions and failures.
