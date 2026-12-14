# Weather LSTM, second improvement round

November 30, 2026. Of the three changes I tried in the first round, only shortening the input window (C1) lowered final MAE. The difference from B0 was 0.0084 °C with one run per setting. Both C1 and the model with a lower learning rate reached their lowest development loss at epoch 10, the last one I allowed. I wanted to see if training for longer would help.

In the second round I tried four changes with three seeds per setting. I chose the model on development data using rules fixed in advance, then tested it once on the new 2026 data.

## Result

The selected model forecasts the temperature 12 hours ahead with **2.06 °C** mean absolute error on 7,835 hourly targets from January 8 to November 30, 2026, against **2.31 °C** for October's C1. The improvement is 0.25 °C (95% interval 0.19 to 0.32), five times the 0.05 °C margin set in advance.

| Method on 2026 | MAE °C | RMSE °C | Bias °C |
| --- | ---: | ---: | ---: |
| **Round-2 model (K, three seeds averaged)** | **2.058** | **2.651** | −0.205 |
| K, single seeds 401 / 402 / 403 | 2.093 / 2.085 / 2.071 | 2.689 / 2.685 / 2.673 | −0.193 / −0.262 / −0.161 |
| C1's recipe, three seeds averaged (R) | 2.246 | 2.866 | +0.070 |
| C1, October model | 2.306 | 2.935 | +0.020 |
| B0, October model | 2.373 | 3.020 | +0.275 |
| Ridge on lagged features | 2.422 | 3.131 | −0.079 |
| Daily seasonal (temperature 24 hours before the target) | 2.723 | 3.544 | −0.019 |
| Persistence (temperature at the last input) | 5.274 | 6.689 | −0.012 |

Paired differences in MAE, with 95% intervals from 2,000 bootstrap replicates of 14-day blocks (seed 419). Negative means the first method is better.

| Comparison | Difference °C | 95% interval |
| --- | ---: | --- |
| Round-2 model minus C1 (primary) | −0.249 | −0.319 to −0.189 |
| Averaging alone: R average minus C1 | −0.060 | −0.089 to −0.042 |
| Round-2 model minus R average | −0.188 | −0.246 to −0.130 |
| Round-2 model minus ridge | −0.364 | −0.466 to −0.257 |

Averaging three seeds accounts for 0.06 °C of the gain, and the round-2 changes for the other 0.19 °C. Every single K seed beats C1 by more than 0.2 °C on its own. In 2025, C1 was only 0.05 °C better than ridge with an interval crossing zero. The round-2 model beats ridge clearly.

## How the model was chosen

All candidates start from C1: 72 hours of the seven original features, one LSTM layer of 32 units, Adam at 0.001. Development MAE in °C on 2014, for seeds 401, 402 and 403:

| Candidate | Change | 401 | 402 | 403 | Mean | Helps? |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| R | none (C1 again, 10 epochs) | 2.068 | 2.048 | 2.061 | 2.059 | reference |
| L | up to 40 epochs, patience 5 | 2.014 | 1.997 | 2.000 | 2.004 | new baseline |
| T | L + hour of day and day of year as inputs | 1.973 | 1.893 | 1.963 | 1.943 | yes, 3 of 3 seeds |
| D | L + predict the change from the last temperature | 2.004 | 1.970 | 1.982 | 1.985 | yes, 3 of 3 seeds |
| S | L + a second LSTM layer with dropout 0.2 | 2.025 | 2.009 | 2.007 | 2.013 | no, worse on all three seeds |
| **K** | **L + T + D** | **1.941** | **1.956** | **1.913** | **1.937** | **selected** |

- Seed 401 reproduced C1's October development MAE of 2.0684 °C. Across the three R runs, development MAE spanned 0.0203 °C. The first round's 0.0084 °C gain was on a different evaluation period. The seed spread motivates replication but cannot quantify uncertainty on that historical final period.
- All three R runs selected epoch 10. L selected epochs 18, 18 and 33. Relative to R, development MAE fell by 0.054, 0.051 and 0.060 °C for seeds 401, 402 and 403 respectively, or 0.055 °C on average.
- **T.** The clock inputs gave the largest single gain. Without them, the model has to work out the time of day from the readings alone.
- **D.** Predicting the change helped less, but on every seed.
- Adding a second layer with dropout (S) increased error on every seed. Mean wall time rose from 87.4 s for L to 223.7 s for S, a factor of 2.56. The first round's wider model (C2) also failed to improve on its baseline.
- K combined the two successful changes. Its mean individual development MAE was 1.937 °C. Averaging the three predictions before computing MAE brought that down to 1.9144 °C, compared with 2.0393 °C for the R ensemble.

The selection was frozen before the 2026 file was downloaded ([selection freeze](selection-freeze.json)).

## By month

MAE °C on 2026:

| Month | Round-2 model | C1 | R average | Ridge |
| --- | ---: | ---: | ---: | ---: |
| January | 2.148 | 2.156 | 2.181 | 2.107 |
| February | 2.094 | 2.069 | 2.015 | 2.153 |
| March | 2.283 | 2.628 | 2.556 | 2.449 |
| April | 1.972 | 2.393 | 2.366 | 2.418 |
| May | 1.992 | 2.258 | 2.200 | 2.470 |
| June | 2.021 | 2.240 | 2.129 | 2.396 |
| July | 2.060 | 2.372 | 2.294 | 2.535 |
| August | 2.398 | 2.663 | 2.561 | 2.905 |
| September | 1.938 | 2.224 | 2.144 | 2.484 |
| October | 2.037 | 2.391 | 2.345 | 2.586 |
| November (to the 30th) | 1.700 | 1.902 | 1.866 | 2.023 |

From March through November the ensemble beat C1 every month. In January it improved MAE by 0.008 °C and in February it increased MAE by 0.025 °C. These monthly comparisons cannot isolate the contribution of the clock inputs.

## Data and checks

The station replaces its [rooftop archive](https://www.bgc-jena.mpg.de/wetter/mpi_roof.zip) as observations arrive. To match this assessment, use the November 30, 2026 snapshot (20:45 UTC) with ZIP SHA-256 `2de5a9667c002f3fb352df47af3a416081ce9f17120f013ff1621346a910c27a`. The [source audit](source-audit-2026.json) also records the CSV hash. The last source observation was at 21:40 MEZ and the last hourly target was at 21:10 MEZ that day. A later download may differ even for the same dates.

The [training script](../../scripts/run_weather_round2.py) screens individual changes, combines the ones that help and freezes the winning configuration. The [assessment script](../../scripts/assess_weather_2026.py) uses the same forecast targets for every method. Differences and means use unrounded values.

- The download followed model selection. The 48,082 ten-minute observations began on January 1. There were no duplicate timestamps, gaps or missing values. The header matched 2025 and the median hour of peak daily radiation was noon in both years, consistent with an unchanged clock.
- The audit first reported every step as irregular. That was a unit bug in the audit code (pandas 3 stores microseconds); the count was recomputed from the same file bytes after the fix, and a test now covers it.
- A one-time claim was written before any 2026 forecast ([claim](claim-2026.json)), and the full results are in [assessment-2026.json](assessment-2026.json).
- Tests: [round-2 training](e2e-round2-receipt.json) (including that October's B0 trains identically) and [2026 scoring](e2e-2026-receipt.json), on synthetic data.

## Limits

- The 2026 test covers January 8 to November 30 at one station. Recent rows may still be provisional.
- The round-2 model forecasts about 0.2 °C too cold on average, while C1 is almost unbiased. Its lower error comes despite this.
- The 2014 development year was used for early stopping, the screen and the selection, so development scores are optimistic. The 2026 result is the one to quote.
- Seeds change only the starting weights and dropout; the training order is fixed. The three-seed spread understates the full variation.
- The 2015–2016 final test was not used again. The 2025 results were known when the candidates were chosen.

<details>
<summary>Original experiment record</summary>

[November 30 protocol, recorded before training](../../docs/weather-round2-protocol.md)

</details>
