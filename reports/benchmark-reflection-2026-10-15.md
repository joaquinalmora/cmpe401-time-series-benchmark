# Time-series benchmark and reflection

This report covers both Keras examples from the brief: the Transformer that classifies FordA engine-sensor series, and the LSTM that forecasts Jena temperature. The two tasks measure different things, so their scores cannot say whether a Transformer or an LSTM is better in general.

## What was trained?

**Jena forecasting.** The LSTM reads seven weather measurements at each step and carries information from earlier readings forward as it goes. Its final hidden state feeds a layer that predicts one temperature. I trained the baseline using mean squared error on normalized temperatures. I report mean absolute error (MAE) in °C so I can tell how far off the forecast was on average.

**FordA classification.** Each example is a complete engine signal with 500 readings. The Transformer’s self-attention layers are designed to compare readings across the sequence. In the supplied model, normalization over a single channel reduced each attention branch’s contribution to a constant. After pooling, the classifier gives a probability for each of the two classes. I trained it using cross-entropy and measured accuracy as the percentage of signals it classified correctly.

I trained both models with [local scripts based on the Keras notebooks](../notebooks/SOURCES.md). The table separates the original weather setup from the 12-hour benchmark I used to compare changes.

| Track | Input and target | Training and selection | Result |
| --- | --- | --- | --- |
| Supplied weather reproduction | Seven weather features; 120 observations sampled every 6 raw rows; temperature about 13 hours after the last observation | The example's data, window and normalization, with a bounded training loop; 6 epochs, best at epoch 1 | Validation MAE 2.4390 °C |
| Cleaned weather benchmark (B0) | Same 7 features on an hourly grid; exactly 12 hours ahead; chronological splits; normalization fitted on training data only | B0 and three single changes on 43,645 training, 8,396 development and 17,121 final targets | B0 final MAE 2.1452 °C; persistence 4.5173 °C |
| Supplied FordA Transformer | 500 sensor values; two classes | Official TRAIN split into 2,880 training and 721 development series; batch 8, seed 401; 25 epochs with patience 10, best at epoch 15 | Predicted one class for every example: 51.32% development, 51.59% official TEST (681/1,320) |
| FordA variants | Same data and split. M is an MLP, P uses pointwise layers and positions, A uses attention, and AP adds positions to A. The three projected models share corresponding initializations. | M and A ran 50 epochs. P and AP stopped early. Development cross-entropy selected M. | See the split-specific results below. |
| FordA pooling ablation | Same data; keeps all 500 time steps through pooling | Same recipe, rerun to completion on November 30 | 84.88% development accuracy at epoch 42; no TEST claim |
| FordA patch Transformer | Same data, cut into 25 patches of 20 readings, with a no-attention control | 3 seeds each, development split only | 90.85% median with attention, 89.32% without |

| FordA variant | Development accuracy | Official TEST accuracy |
| --- | ---: | ---: |
| **M (selected)** | 87.10% | **86.06%** |
| P | 51.32% | 51.59% |
| A | 54.51% | 53.86% |
| AP | 51.32% | 51.59% |

[FordA development comparison](forda-study-2026-10-15.md) · [Official TEST results](forda-final-2026-10-15.md) · [Development-only follow-up](forda-round2-20261130/summary.md)

[Weather development evidence](weather-experiments-20261003T034110177251Z.md) · [Weather final evaluation](final-weather-and-forda-pilot-2026-10-09.md) · [Full FordA negative result](forda-full-2026-10-14.md) · [Pooling method and limits](../docs/forda-pooling-ablation.md)

## Three changes and what they teach

I changed one setting at a time relative to B0 (120 observations, 32 LSTM units, learning rate 0.001), keeping the targets, horizon, seed and preprocessing fixed so each comparison isolates one change.

| Change | Development MAE °C | Final MAE °C | What it shows |
| --- | ---: | ---: | --- |
| B0 reference | 2.0939 | 2.1452 | Reference |
| C1: 72 observations | 2.0684 | 2.1368 | A shorter input window helped slightly and trained faster |
| C2: 64 units | 2.0973 | 2.1665 | More capacity did not lower error within this budget |
| C3: learning rate 0.0003 | 2.1515 | 2.2197 | A lower rate did not help within ten epochs |

C1 had the lowest development MAE and was selected before the final scores were opened. Its 0.0084 °C advantage over B0 on the historical final period comes from one seed. That experiment leaves the size and consistency of the benefit uncertain. C2 and C3 increased error relative to B0. All four configurations beat persistence.

## Second round

C1 and C3 both reached their lowest development loss at epoch 10, the last epoch allowed. In November I ran a second round from C1 with three seeds per candidate and a longer training budget. I set the selection rules in advance and downloaded the 2026 data only after freezing the choice. [Report](weather-round2-20261130/summary.md)

| Candidate (from C1) | Development MAE °C, mean of 3 seeds |
| --- | ---: |
| C1 again, 10 epochs | 2.059 (seeds ranged 2.048 to 2.068) |
| Up to 40 epochs (L) | 2.004 |
| L + hour of day and day of year as inputs | 1.943 |
| L + predict the change from the last temperature | 1.985 |
| L + a second LSTM layer with dropout | 2.013 |
| **L + clock inputs + predict the change** | **1.937, selected** |

C1's development MAE varied by 0.0203 °C across seeds. That spread and the 0.0084 °C historical final gain come from different periods. The spread illustrates why a single comparison gives limited evidence about a small change.

For the selected model, the mean of the three development MAEs was 1.937 °C. Averaging the three forecasts before computing MAE gave 1.9144 °C. On 7,835 targets in 2026 this ensemble scored **2.058 °C**, compared with 2.306 °C for C1, 2.422 °C for ridge and 5.274 °C for persistence. Of the 0.25 °C improvement over C1 (95% interval 0.19 to 0.32), averaging C1 forecasts accounted for 0.06 °C and the revised recipe for 0.19 °C. The gains came mainly from March through November.

## Benchmark beyond the examples

**Stronger FordA references.** Three seeds of each on the same split gave median development accuracy of 87.10% for the MLP, 93.07% for MiniRocket and 95.56% for a fully convolutional network (FCN), with median training times of 152.6 s, 6.4 s and 428.3 s on this Mac. FCN varied most across seeds: one FCN run lost to MiniRocket. [Nine-run comparison](forda-references-20261015/summary.md)

**Can attention be rescued with a higher learning rate?** A 32-example check showed the attention model with positional encoding (AP) can fit a tiny training set at a higher learning rate. On the full data, raising Adam's learning rate from 1e-4 to 1e-3 and changing nothing else still predicted one class for all 721 development series. Being able to fit a tiny subset did not lead to useful learning. [Result and histories](forda-ap-lr-20261015/summary.md)

**Weather transfer to 2025.** The unchanged C1 and B0 models were scored once on 8,581 targets from 2025 at the same station. C1 reached 2.3034 °C MAE, a ridge regression on lagged features 2.3530 °C, B0 2.3636 °C, a daily seasonal reference 2.6155 °C and persistence 5.0031 °C. The paired MAE difference (C1 minus ridge) was −0.0496 °C, with a 95% interval of −0.1564 to +0.0526 °C. The neural model still transfers well, but it is not clearly better than a good linear reference. [Frozen assessment](weather-transfer-2025-20261015/summary.md) · [Interpretation](weather-transfer-2025-20261015/interpretation.md)

**A second held-out dataset.** In November, a MiniRocket model chosen on development data scored 82.1% on the official FordB TEST set (95% interval 79.3–84.6%), against 95.9% on development. [FordB final](fordb-final-20261121/summary.md)

## Which example is easier to understand, and why?

&emsp;I found the LSTM easier to understand because I could tell whether a temperature forecast made sense. I kind of had a feel for how the temperature usually changes over a day. In my version, the LSTM went through the weather readings one hour at a time to predict the temperature 12 hours ahead. For example, say it’s 12 °C at 6 a.m. and the LSTM predicts 16 °C for 6 p.m. Even before 6 p.m., I could judge whether a 4 °C rise seemed reasonable. If it reached 18 °C, the forecast would be off by 2 °C compared to 6 °C if I just went with the morning temperature.

&emsp;On the other hand, with FordA, I could see the engine signal rise and fall, but I didn’t know which patterns in the 500 readings would point to class 0 or class 1. The original Transformer got 51.32% of the 721 development examples right. That number alone didn’t tell me that it had guessed class 0 every time, getting all 370 class 0 examples right and all 351 class 1 examples wrong. I could’ve matched its score by always guessing class 0 without looking at a single reading.

&emsp;I had to look at what the Transformer was doing with those readings to understand why it kept predicting the same class. The pooling step averaged the 500 readings, so two very different signals could both end up with an average close to zero. I could see why losing that pattern was a problem, but I still couldn’t look at a new signal and make an educated guess the way I could with the temperature.

## What improvement did you try, and what did you learn?

### First round of experiments

&emsp;The main goal of this experiment was to improve the LSTM's ability to forecast temperature 12 hours ahead, and in order to do that, I experimented with three hyperparameters. The baseline LSTM had a mean absolute error (MAE) of 2.1452 °C. That's how far off its predictions were from the actual temperature on average, so I had to aim for a lower number. To keep things fair, I started each experiment from the same baseline and changed only one setting at a time to isolate its effect. The dates, horizon, preprocessing, random seed and training limit all stayed the same.

1. **Shorter history.** I changed the history from 120 to 72 hours to see if just the three most recent days would contain enough information for a forecast just half a day ahead. I thought that older readings were irrelevant and might actually be throwing off the LSTM's prediction. The MAE fell by 0.0084 °C, from 2.1452 °C to 2.1368 °C.

2. **More LSTM units.** I doubled the units from 32 to 64 to see if a wider layer would be able to keep track of more patterns at once, like the daily temperature cycle. Unfortunately, this did not go as I expected. The MAE rose by 0.0213 °C, from 2.1452 °C to 2.1665 °C.

3. **Lower learning rate.** I lowered the learning rate from 0.001 to 0.0003 to see if smaller adjustments to the model's weights would let the training settle on a better solution. The MAE rose by 0.0745 °C, from 2.1452 °C to 2.2197 °C.

&emsp;So only the shorter history helped (a 0.39% decrease in MAE), which was unfortunate and not what I was hoping would happen. Both the 72-hour model and the model with the lower learning rate got their best development scores at epoch 10, the last one allowed. That meant there was still a chance the scores would get better if I let the models train longer. This, combined with the not-so-good results, made me want to keep trying, so I went for a second round of experiments.

### Second round of experiments

&emsp;While the first round used one random seed per setting, this time I used three so I could see whether the gains held up across runs. Both rounds used the same training and development dates. Only the final evaluation moved to fresh data from 2026 to see how well the model generalized. I used the 72-hour model as my new baseline since it gave me the best results in the first round, and I wanted to see how much further I could improve it. To keep things fair, I reran the 72-hour model using the same data and the same three random seeds I would be using for the rest of the experiments. With the original 10-epoch limit, this gave me an average development MAE of 2.059 °C.

&emsp;Since the 72-hour model had done its best at the very last epoch, I wanted to see if giving it more time to train would help. I raised the limit from 10 to 40 epochs and allowed five consecutive epochs without improvement before stopping. In the first round, I only allowed three. With these new training settings, the average development MAE of the same 72-hour model fell from 2.059 °C to 2.004 °C. I then tested each of the following three changes independently, training each version from scratch using the same three random seeds and the new training settings. I compared each one against the 2.004 °C baseline.

1. **Time of day and time of year.** The model originally got only 7 weather measurements each hour. The first change I made was adding the time of day and the time of year as sine and cosine pairs, bringing the total number of inputs from 7 to 11. Sine and cosine were used to account for the cyclical nature of time. My thought process was that 15 °C in the morning and 15 °C in the evening could lead to very different predictions. The new inputs would give the model a way to tell those situations apart and account for the season. The average development MAE fell from 2.004 °C to 1.943 °C, an improvement of approximately 3.06%. This was the best out of the three changes I tried.

2. **Predicting the temperature change.** The second change was to have the LSTM predict the change in temperature over 12 hours rather than the temperature itself. Say the current temperature was 15 °C and the temperature 12 hours later was 18 °C. The model would learn to predict an increase of 3 °C. Then, that predicted change would be added to the current temperature to obtain the forecast, and I'd compare the results. The thought process behind this change was that learning how much the temperature would rise or fall over half a day might be easier than learning the whole range of temperatures. The average development MAE fell from 2.004 °C to 1.985 °C, an improvement of approximately 0.93%.

3. **A second LSTM layer.** The last change I made was to go from one LSTM layer with 32 units to two layers with 32 units each. The idea was that the second layer could build on the patterns the first one picked up. To reduce the risk of overfitting, dropout randomly switched off about 20% of the outputs from the first layer during training. This change actually made the model perform slightly worse, with the average development MAE rising from 2.004 °C to 2.013 °C, a 0.47% increase in prediction error. On top of that, training took 2.56 times as long. This change resulted in a higher MAE across all three runs, so I decided to stick with a single LSTM layer.

&emsp;Both the time inputs and the new prediction target reduced the error on their own, so I combined them to see whether that'd reduce the MAE even more. This combined model used the hour of the day and the day of the year to predict how much the temperature would rise or fall over the next 12 hours. I kept the 72-hour input window, a single LSTM layer with 32 units, a learning rate of 0.001 and a maximum of 40 epochs. The average development MAE across three runs fell from 2.004 °C to 1.937 °C. That was the lowest error out of all the configurations I tried, so I used this model for the final evaluation.

&emsp;I chose the final settings before downloading the 2026 data so the results wouldn't influence my choice. For the final evaluation, I compared my combined model with the 72-hour model from the first round. I evaluated both on the same 7,835 hourly targets at one weather station from January 8 to November 30, 2026. For the combined model, I averaged the predictions from three independently trained runs before calculating the MAE. This reduced the influence of any one random start.

&emsp;The first-round 72-hour model had an MAE of 2.31 °C, while the combined model had an MAE of 2.06 °C. That was a reduction of about 0.25 °C, or 10.8%. Averaging the predictions from three runs with the first-round settings accounted for about 0.06 °C of the gain. The revised training and model settings accounted for the remaining 0.19 °C.

&emsp;The main thing I learned from this experiment is that more isn't always better. I saw that when the two-layer LSTM performed worse than the single-layer LSTM. So improving a model isn't always about adding more layers or more inputs, but also thinking about what information could benefit the model and give it more context for the predictions it makes. Next time, I would probably check the learning curves before adding layers, since that could've saved me some time. It is also worth noting that the final evaluation only covered one weather station and part of the year. Testing on a full year or a second station in a different climate could have helped me determine whether these improvements hold across seasons or locations.

## Limitations

- The original weather validation period overlaps 17,002 of the 17,121 cleaned final timestamps. The configurations were fixed in advance and not retuned, but those dates were not fully blind across both tracks.
- My FordA baseline runs used batch 8 and a stratified development split, unlike the example's batch 64 and validation split, so they are not an exact reproduction of its training run.
- The M, P, A and AP comparison uses one seed and is exploratory. M's official TEST accuracy has a 95% Wilson interval of 84.09–87.82%.
- Results are single runs unless stated otherwise, and none is a state-of-the-art claim.
- The second round's 2026 test covers January 8 to November 30 at one station, and its model forecasts about 0.2 °C too cold on average.
