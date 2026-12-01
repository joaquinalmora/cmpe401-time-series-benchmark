# Time-series benchmark and reflection

This report covers both Keras examples from the brief: the Transformer that classifies FordA engine-sensor series, and the LSTM that forecasts Jena temperature. The two tasks measure different things, so their scores cannot say whether a Transformer or an LSTM is better in general.

## What was trained?

| Track | Input and target | Training and selection | Result |
| --- | --- | --- | --- |
| Supplied weather reproduction | Seven weather features; 120 observations sampled every 6 raw rows; temperature about 13 hours after the last observation | The example's data, window and normalization, with a bounded training loop; 6 epochs, best at epoch 1 | Validation MAE 2.4390 °C |
| Cleaned weather benchmark (B0) | Same 7 features on an hourly grid; exactly 12 hours ahead; chronological splits; normalization fitted on training data only | B0 and three single changes on 43,645 training, 8,396 development and 17,121 final targets | B0 final MAE 2.1452 °C; persistence 4.5173 °C |
| Supplied FordA Transformer | 500 sensor values; two classes | Official TRAIN split into 2,880 training and 721 development series; batch 8, seed 401; 25 epochs with patience 10, best at epoch 15 | Predicted one class for every example: 51.32% development, 51.59% official TEST (681/1,320) |
| New FordA family (M, P, A, AP) | Same data and split; an MLP (M), plus small models adding temporal projection (P), attention (A) or both (AP), with matched initializations | M and A 50 epochs; P and AP stopped early; development loss chose M | M: 87.10% development, **86.06% official TEST**; A 53.86%; P and AP 51.59% |
| FordA pooling ablation | Same data; keeps all 500 time steps through pooling | Same recipe, rerun to completion on November 30 | 84.88% development accuracy at epoch 42; no TEST claim |
| FordA patch Transformer | Same data, cut into 25 patches of 20 readings, with a no-attention control | 3 seeds each, development split only | 90.85% median with attention, 89.32% without |

[Weather development evidence](weather-experiments-20261003T034110177251Z.md) · [Weather final evaluation](final-weather-and-forda-pilot-2026-10-09.md) · [Full FordA negative result](forda-full-2026-10-14.md) · [Pooling method and limits](../docs/forda-pooling-ablation.md)

## Three changes and what they teach

I changed one setting at a time relative to B0 (120 observations, 32 LSTM units, learning rate 0.001), keeping the targets, horizon, seed and preprocessing fixed so each comparison isolates one change.

| Change | Development MAE °C | Final MAE °C | What it shows |
| --- | ---: | ---: | --- |
| B0 reference | 2.0939 | 2.1452 | Reference |
| C1: 72 observations | 2.0684 | 2.1368 | A shorter input window helped slightly and trained faster |
| C2: 64 units | 2.0973 | 2.1665 | More capacity did not lower error within this budget |
| C3: learning rate 0.0003 | 2.1515 | 2.2197 | A lower rate did not help within ten epochs |

C1 was chosen on development MAE before the final scores were opened. Its final gain over B0 (0.0084 °C) is small and comes from one seed, so it is not a significant improvement. All three models beat persistence by a wide margin, which shows real predictive value, but not every reasonable change helps. C2 and C3 are kept as negative results.

## Second round

The first round left two problems. One run per setting could not separate a real gain from luck, and C1 and C3 selected their last epoch, so the 10-epoch cap had stopped them while they were still improving. In November I ran a second round from C1 with three seeds per candidate, rules written before any run, and one final test on 2026 data downloaded after the choice was frozen. [Report](weather-round2-20261130/summary.md)

| Candidate (from C1) | Development MAE °C, mean of 3 seeds |
| --- | ---: |
| C1 again, 10 epochs | 2.059 (seeds ranged 2.048 to 2.068) |
| Up to 40 epochs (L) | 2.004 |
| L + hour of day and day of year as inputs | 1.943 |
| L + predict the change from the last temperature | 1.985 |
| L + a second LSTM layer with dropout | 2.014 |
| **L + clock inputs + predict the change** | **1.937, selected** |

On 2026, the selected model averaged over its three seeds scored 2.058 °C MAE, against 2.307 °C for C1, 2.422 °C for ridge and 5.274 °C for persistence. The gain over C1 is 0.25 °C (95% interval 0.19 to 0.32): 0.06 °C from averaging seeds and 0.19 °C from the changes. It comes from March to November; in January and February the new model matches C1.

## Benchmark beyond the examples

**Stronger FordA references.** Three seeds of each on the same split gave median development accuracy of 87.10% for the MLP, 93.07% for MiniRocket and 95.56% for a fully convolutional network (FCN), with median training times of 152.6 s, 6.4 s and 428.3 s on this Mac. FCN varied most across seeds: one FCN run lost to MiniRocket. [Nine-run comparison](forda-references-20261015/summary.md)

**Can attention be rescued with a higher learning rate?** A 32-example check showed the attention-plus-projection model (AP) can fit a tiny training set at a higher learning rate. On the full data, raising Adam's learning rate from 1e-4 to 1e-3 and changing nothing else still predicted one class for all 721 development series. Being able to fit a tiny subset did not lead to useful learning. [Result and histories](forda-ap-lr-20261015/summary.md)

**Weather one year later.** The unchanged C1 and B0 models were scored once on 8,581 targets from 2025 at the same station. C1 reached 2.3034 °C MAE, a ridge regression on lagged features 2.3530 °C, B0 2.3636 °C, a daily seasonal reference 2.6155 °C and persistence 5.0031 °C. C1's lead over ridge (0.0497 °C) has a 95% interval of −0.1564 to +0.0526 °C, which crosses zero. The neural model still transfers well, but it is not clearly better than a good linear reference. [Frozen assessment](weather-transfer-2025-20261015/summary.md) · [Interpretation](weather-transfer-2025-20261015/interpretation.md)

**A second held-out dataset.** In November, a MiniRocket model chosen on development data scored 82.1% on the official FordB TEST set (95% interval 79.3–84.6%), against 95.9% on development. [FordB final](fordb-final-20261121/summary.md)

## Which example is easier to understand, and why?

The LSTM was easier for me to follow. Its input window has a direct meaning in time, its output is a temperature, and its error in degrees can be compared with simply repeating the last observation. It still needed care: the supplied example's forecast is about 13 hours after the last observation, not 12, so my cleaned version fixes the horizon at exactly 12 hours and splits the data by target time.

The Transformer was harder because I had to track head, channel, normalization and pooling dimensions through every block, and correct shapes did not mean the model could learn. Normalizing a single channel and then averaging over time made two different signals identical before the classifier saw them, which explains why it predicted one class for everything. Keeping the time steps through pooling partly fixed that, but the attention branches still did not help, so that fix is evidence about pooling, not about attention.

## What improvement did you try, and what did you learn?

For the LSTM I first tried a shorter input window, a larger hidden size and a lower learning rate. Only the shorter window helped, by 0.008 °C, and rerunning it with other seeds showed that luck alone moves the score by 0.02 °C. The models had also been stopped while still improving. In a second round I let training run until it stopped improving, gave the model the hour of day and day of year, and had it predict the change in temperature. Together these cut the error on unseen 2026 data from 2.31 °C to 2.06 °C, and the LSTM now clearly beats a ridge regression it had only matched in 2025. A second LSTM layer did not help. On FordA, an MLP and MiniRocket beat the supplied Transformer easily. I learned to run each setting more than once, to check whether training was cut short before blaming the model, and that a strong cheap baseline tells you more about a model than a weak one.

## Limitations

- The original weather validation period overlaps 17,002 of the 17,121 cleaned final timestamps. The configurations were fixed in advance and not retuned, but those dates were not fully blind across both tracks.
- My FordA runs used batch 8 and a stratified development split, unlike the example's batch 64 and validation split, so they are not an exact reproduction of its training run.
- The M, P, A and AP comparison uses one seed and is exploratory. M's official TEST accuracy has a 95% Wilson interval of 84.09–87.82%.
- Results are single runs unless stated otherwise, and none is a state-of-the-art claim.
- The second round's 2026 test covers January 8 to November 30 at one station, and its model forecasts about 0.2 °C too cold on average.
