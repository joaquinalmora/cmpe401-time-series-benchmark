# Interpreting the 2025 weather results

Across 8,581 common 12-hour targets at the Jena station, C1 had the lowest observed MAE (2.3034 °C), followed by lagged ridge regression (2.3530 °C), B0 (2.3636 °C), the daily seasonal forecast (2.6155 °C) and persistence (5.0031 °C). Ridge used 43,645 training targets. Its penalty of α = 1 was selected exclusively on 8,396 development targets from 2014.

The prespecified difference in MAE (C1 minus ridge) was −0.04965 °C, about 2.1% of ridge MAE. The 95% moving-block bootstrap interval, using blocks of 14 calendar days, ran from −0.15641 to +0.05255 °C. It includes zero, leaving the advantage over ridge uncertain. Ridge outperformed C1 in some months. The monthly rankings and the −0.06020 °C difference between C1 and B0 were descriptive and played no part in model selection.

C1 retained useful accuracy years later at the same station without refitting or updating normalization. This comparison extends the earlier assessment, whose dates partly overlapped the raw example's validation period. Changes in instrumentation could have contributed. This design cannot isolate architectural effects, attribute changes to climate or establish performance at other stations.

The 2025 results were final. No threshold, checkpoint, penalty or evaluation year was changed afterward. The 2026 data remained reserved until the [separate November assessment](../weather-round2-20261130/summary.md).

Inference took 12.285 s with peak sampled memory of 0.458 GB. The ledger records synthetic checks, ridge preparation and inference separately and retains the one-time claim. The [independent cached audit](independent-review.md) verified file hashes and timestamp alignment and reproduced the metrics, penalty selection and primary interval without another inference pass.

[Measured report](summary.md) · [Metrics, monthly errors and block method](results.json) · [Cached verification](verification.json) · [Pre-outcome protocol](../../docs/weather-2025-transfer-plan.md).
