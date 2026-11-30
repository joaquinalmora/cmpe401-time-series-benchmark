# Weather LSTM, second improvement round

Written November 30, 2026, before any run in this round. The owner reopened the weather track that day because the first three changes barely helped (C1 beat B0 by 0.008 °C on the final test) and two of the four runs, C1 and C3, picked their last epoch, so the 10-epoch cap stopped them while they were still improving.

## Starting point

C1 from the first round: 72 hourly observations of the seven original features, one LSTM layer with 32 units, Adam at 0.001, batch 256, chronological training order, exact 12-hour temperature target, development-MSE early stopping and restore of the best checkpoint. The same 43,645 training and 8,396 development targets (2014) as before. Normalization stays the original training-only mean and standard deviation. The 2015–2016 final test stays closed and is not scored again.

## Candidates

Each candidate runs with seeds 401, 402 and 403. Only the named setting differs from the row it builds on.

| Name | Builds on | Change | Reason |
| --- | --- | --- | --- |
| R | C1 | none: 10 epochs, patience 3 | Reference and seed spread. Seed 401 must reproduce C1's 2.0684 °C development MAE within 0.001 °C; otherwise stop and find the cause before any other run |
| L | C1 | up to 40 epochs, patience 5 (two settings, both about training length) | C1 selected its last epoch, so it was still improving |
| T | L | add hour of day and day of year to each input step, as sine and cosine pairs (11 inputs instead of 7; see below) | A 12-hour forecast depends on where the day is in the daily cycle; the model otherwise has to infer the time from the readings |
| D | L | predict the change from the temperature at the last input step, in normalized units with no separate scaling, then add it back | The change over 12 hours is smaller and more regular than the temperature itself. The loss is identical in meaning, since the error of the change equals the error of the temperature |
| S | L | two stacked LSTM layers of 32 units, with a Dropout layer (rate 0.2) on the first layer's sequence output | More capacity, now with enough epochs to use it (C2 added units under the 10-epoch cap and did not help) |
| K | L | every change among T, D and S that helps, together | Changes that help separately may add up |

**Time inputs.** Each input step gets four extra columns from its own timestamp, on the naive MEZ clock of the data: the sine and cosine of 2π·h/24, where h is the clock hour plus minutes/60 (so 06:10 is 6.167), and the sine and cosine of 2π·d/365.2425, where d is the days since 1970-01-01 modulo 365.2425. The columns are already between −1 and 1 and are not normalized.

**A change helps** when its mean development MAE over the three seeds is lower than L's, and it is lower than L's on at least two of the three seeds, compared seed by seed. K runs only when at least two changes help. A candidate needs all three seeds to complete, or it is excluded. This is a development screen, not a claim: seeds change only the starting weights and dropout, since the training order is fixed.

**The winner** is the candidate with the lowest three-seed mean development MAE, rounded to 0.0001 °C, among R, L, every change that helps, and K. Ties go to the simpler candidate in the order R, L, T, D, S, K.

**The deployed model** averages the winner's three seed models' predictions in °C, after any change target is added back. Before any 2026 data is downloaded, a selection freeze records every run's configuration, checkpoint and result hashes, each development MAE, the verdict for each change, the winner, and the development MAE of both the deployed model and the R three-seed average.

## Limits

Runs go one at a time on the local CPU with 2 threads, a 600-second wall-clock cap and a 3 GB process-tree memory cap per run, bytecode disabled. At most 18 runs (R, L, T, D, S and K, three seeds each). A run that hits a cap is reported as incomplete and is not a candidate. No retuning after the selection freeze.

## Test on 2026

The owner chose this test on November 30. The station's rolling rooftop archive `https://www.bgc-jena.mpg.de/wetter/mpi_roof.zip` (January 1, 2026 to the download date) is downloaded once, after the selection freeze, and hashed. Its headers, ten-minute cadence, duplicates and sentinel values are audited before any forecast is made.

Preparation matches the 2025 assessment: hourly :10 observations (not averages) on a naive MEZ clock with no daylight-saving conversion, the first of any duplicate, -9999 as missing, no imputation, a complete 168-hour input history for every target, and a target exactly 12 hours after the last input. Targets run from 2026-01-08 11:10 to the latest :10 timestamp in the downloaded file; the download time is recorded in UTC. Recent rows may still be provisional and are used as published. Because the time inputs depend on the clock, the audit also checks, without any forecast, that the median hour of the daily shortwave-radiation peak in 2026 matches 2025. The original training normalization is reused, and nothing is refitted.

An exclusive one-time claim is written before any 2026 prediction. Every method is scored on the same targets:

- the deployed round-2 model (the three-seed average), and each of its three seed models alone
- the R three-seed average, which is C1's recipe averaged over seeds
- C1 and B0, the frozen October checkpoints
- the frozen ridge model from the 2025 assessment (`outputs/weather-transfer-ridge-20261015/ridge.npz`)
- persistence (temperature at the last input) and daily seasonal (temperature 24 hours before the target)

**Primary result:** the deployed model's MAE minus C1's MAE, with a 95% interval from 2,000 moving-block bootstrap replicates of 14 calendar days, seed 419, on the full hourly grid with missing hours kept as gaps (the 2025 method). If the whole interval is below zero, the improvement is confirmed on unseen data. If it crosses zero, the difference is not distinguishable from C1 on this data. The estimate is also reported against a practical margin of 0.05 °C, set in advance, since round 1's gain was 0.008 °C.

**How much came from averaging:** the primary difference splits into the R average minus C1 (averaging alone) and the deployed model minus the R average (the round-2 changes), each with the same interval method. If R or L wins, the primary result measures only averaging and longer training, and the report says so.

**Secondary:** the deployed model's MAE minus ridge's MAE, with the same method. MAE, RMSE, bias and monthly MAE are reported for every method as description.

All results are reported whichever way they come out, including candidates that did not help.

## Limits stated in advance

- Early stopping, the screen and the winner all use the 2014 development year, so development MAEs are optimistic. The 2026 test is the guard.
- Day-of-year inputs can pick up seasonal quirks of the five training years. Monthly 2026 MAE shows whether that happens.
- 2026 covers January to late November only, with no December. The comparisons are paired on the same targets, and coverage and missing hours are reported.
- The 2025 results were seen before these candidates were chosen. That is prior knowledge of the station, not 2026 leakage.
