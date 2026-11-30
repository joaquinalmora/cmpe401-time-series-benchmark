# Weather LSTM, second improvement round

November 30, 2026. The first round's three changes barely helped: the shorter window (C1) beat B0 by 0.008 °C on the final test, from one run each. Two of those runs selected their last epoch, so the 10-epoch cap had stopped them while they were still improving. This round tried four changes with three seeds each, chose a model on development data under rules written beforehand, and tested it once on 2026 data no model had seen. [Protocol](../../docs/weather-round2-protocol.md)

## Result

The selected model forecasts the temperature 12 hours ahead with **2.06 °C** mean absolute error on 7,835 hourly targets from January 8 to November 30, 2026, against **2.31 °C** for October's C1. The improvement is 0.25 °C (95% interval 0.19 to 0.32), five times the 0.05 °C margin set in advance.

| Method on 2026 | MAE °C | RMSE °C | Bias °C |
| --- | ---: | ---: | ---: |
| **Round-2 model (K, three seeds averaged)** | **2.058** | **2.651** | −0.205 |
| K, single seeds 401 / 402 / 403 | 2.093 / 2.085 / 2.071 | 2.689 / 2.685 / 2.673 | |
| C1's recipe, three seeds averaged (R) | 2.246 | 2.866 | +0.070 |
| C1, October model | 2.307 | 2.935 | +0.020 |
| B0, October model | 2.373 | 3.020 | +0.275 |
| Ridge on lagged features | 2.422 | 3.131 | −0.079 |
| Daily seasonal (temperature 24 hours before the target) | 2.723 | 3.544 | −0.019 |
| Persistence (temperature at the last input) | 5.274 | 6.689 | −0.012 |

Paired differences in MAE, with 95% intervals from 2,000 bootstrap replicates of 14-day blocks (seed 419). Negative means the first method is better.

| Comparison | Difference °C | 95% interval |
| --- | ---: | --- |
| Round-2 model minus C1 (primary) | −0.249 | −0.319 to −0.189 |
| Averaging alone: R average minus C1 | −0.060 | −0.089 to −0.042 |
| The changes: round-2 model minus R average | −0.189 | −0.246 to −0.130 |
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
| S | L + a second LSTM layer with dropout 0.2 | 2.025 | 2.009 | 2.007 | 2.014 | no, worse on 3 of 3 and twice as slow |
| **K** | **L + T + D** | **1.941** | **1.956** | **1.913** | **1.937** | **selected** |

- **R** reproduced C1's October score exactly with seed 401 (2.0684 °C). The other two seeds differ by up to 0.02 °C, more than round 1's whole gain, so one run per setting could not detect it.
- **L.** Every R run selected epoch 10. With room to continue, the runs stopped improving between epochs 18 and 33, and MAE fell by 0.055 °C on every seed.
- **T.** The clock inputs gave the largest single gain. Without them, the model has to work out the time of day from the readings alone.
- **D.** Predicting the change helped less, but on every seed.
- **S.** Added capacity did not help even with enough epochs, which matches C2 in round 1.
- **K** combined the two changes that helped and had the lowest mean. The deployed model averages its three seeds and scored 1.914 °C on development, against 2.039 °C for the R average.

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

The gain comes from March to November. In January and February, when the daily temperature cycle is weakest, the round-2 model is no better than C1. That fits the clock inputs being the main source of the gain.

## Data and checks

- The 2026 data is the station's rolling rooftop archive, downloaded once on November 30, 2026 at 20:45 UTC, after the selection freeze. It has 48,082 ten-minute rows from January 1 to November 30, 21:40 MEZ, no duplicates, gaps or missing values, and the same header as 2025. The median hour of the daily radiation peak is 12:00 in both years, so the clock is unchanged. [Audit](source-audit-2026.json)
- The audit first reported every step as irregular. That was a unit bug in the audit code (pandas 3 stores microseconds); the count was recomputed from the same file bytes after the fix, and a test now covers it.
- A one-time claim was written before any 2026 forecast ([claim](claim-2026.json)), and the full results are in [assessment-2026.json](assessment-2026.json).
- Tests: [round-2 training](e2e-round2-receipt.json) (including that October's B0 trains identically) and [2026 scoring](e2e-2026-receipt.json), on synthetic data.

## Limits

- The 2026 test covers January 8 to November 30 at one station. Recent rows may still be provisional.
- The round-2 model forecasts about 0.2 °C too cold on average, while C1 is almost unbiased. Its lower error comes despite this.
- The 2014 development year was used for early stopping, the screen and the selection, so development scores are optimistic. The 2026 result is the one to quote.
- Seeds change only the starting weights and dropout; the training order is fixed. The three-seed spread understates the full variation.
- The 2015–2016 final test was not used again. The 2025 results were known when the candidates were chosen.
