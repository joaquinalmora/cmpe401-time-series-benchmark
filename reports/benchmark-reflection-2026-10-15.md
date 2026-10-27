# Time-series benchmark and reflection — October 15, 2026

The weather experiment is complete. The supplied FordA architecture completed training but failed to beat its majority reference; a separately identified pooling ablation is intentionally paused, and the new M/P/A/AP attention/control study and one frozen official TEST assessment are complete. These form the first research phase, not a SOTA claim. These tasks measure different targets, so their numerical scores cannot establish Transformer-versus-LSTM superiority.

## Stronger temporal references and optimizer follow-up

The second phase compares three declared seeds401/402/403 on the same2,880/721TRAIN-derived split. MLP median development accuracy is87.10% (87.10–88.07%), MiniRocket93.07% (93.07–93.20%), FCN95.56% (90.85–96.53%). Recorded median supervised times are152.56s,6.44s and428.26s respectively. MiniRocket's compilation cache was warm and its peak memory was higher; these are whole-recipe costs on this Mac, not hardware-independent algorithm timings. FCN has the highest median but substantial seed variation: its402run loses to MiniRocket402. Two FCN runs reached100epochs, while one early-stopped at58; convergence is not established uniformly. [Verified nine-run comparison](forda-references-20261015/summary.md).

MiniRocket uses a TRAIN-fitted convolutional transform, scaling and ridge classifier with TRAIN-side analytic regularization selection; development data never fit these components. FCN adds local temporal convolutions and time pooling. Optimizer/batch/stopping recipes differ across model families, so the result compares declared recipes rather than isolating architecture. Three seeds describe sensitivity on this exposed split; they are not independent sampling uncertainty or new final performance. Existing official FordA TEST remains closed.

The32-example diagnostic showed AP can fit a tiny TRAIN subset at a higher learning rate. One fresh full-data follow-up changed only Adam1e-4→1e-3, retaining architecture/dropout/seed/batch/selection. It stopped20epochs, selected10, still predictedclass0 for all721development examples and changed zero decisions versus original AP. CE worsened0.692665→0.692800. The predictions vary slightly near the class prior, rather than being exactly constant. Thus tiny-subset trainability did not transfer to useful development learning under this frozen recipe. This does not prove attention cannot work; it does end this planned AP experiment. [Result, common-epoch contrasts and histories](forda-ap-lr-20261015/summary.md).

The reflection changes accordingly: diagnosing information loss is necessary, but a functioning representation and nonzero gradients do not guarantee effective optimization or useful generalization. Strong cheap temporal references expose how much the earlier comparison left unexplored. Further claims require a separately frozen new assessment, rather than repeatedly tuning on the already exposed FordA TEST.

## Prospective later-period weather evidence

The unchanged historicalC1/B0checkpoints and normalization were assessed once on8,581fresh2025same-station targets, after a source/schema/target freeze. The63-feature ridge reference was fitted only on historicalTRAIN and selected from four declared alphas on2014development. C1MAE2.3034°C, ridge2.3530°C, B02.3636°C, dailyseasonal2.6155°C and persistence5.0031°C demonstrate the value of a stronger cheap reference: C1's large persistence advantage shrinks to a0.04965°C point-estimate advantage over ridge. The prespecified14-day time-block95%interval[−0.15641,+0.05255]°C crosseszero, so superiority is inconclusive. The lower C1 point estimate versusB0 is descriptive; monthly rankings vary. [Frozen assessment](weather-transfer-2025-20261015/summary.md) · [Interpretation](weather-transfer-2025-20261015/interpretation.md).

This changes the conclusion from “the chosen neural model beats persistence” to “a frozen compact neural recipe transfers usefully later, but its advantage over a competent linear lag reference is unresolved.” Baseline quality matters as much as architecture complexity. Same-station temporal evidence does not isolate climate change, unchanged instrumentation or cross-station generalization. No2025retuning follows;2026remainsreserved and the historicalweatherresults remainintact.

## What was trained?

| Track | Input and target | Training and selection | Result |
| --- | --- | --- | --- |
| Supplied weather reproduction | Seven weather features; 120 observations sampled every 6 raw rows; temperature forecast, nominally 13 hours after final observation | Original data/window/normalization recipe, adapted bounded training loop; 6 epochs, best 1 | Validation MAE 2.4390°C; raw-data anomalies retained |
| Cleaned weather benchmark | Same 7 features; hourly grid; exact 12-hour horizon; chronological target splits and training-only normalization | B0 and three independent modifications; common 43,645 train / 8,396 development / 17,121 final targets | C1 final MAE 2.1368°C; B0 2.1452°C; persistence 4.5173°C |
| Supplied FordA architecture | 500 sensor values; binary classification | Official TRAIN split 2,880/721, batch 8, seed 401; 25 epochs with patience 10, selected 15 | Development370/721=51.3176%; all class0; official TEST681/1320=51.5909% |
| New M/P/A/AP family | Same disjoint TRAIN-only split; width32 projected controls, shared corresponding initializations, plus MLP reference | M/A50epochs, P18/AP15 normal early stopping; devCE selects M | M dev87.1012%, official TEST86.0606%; A TEST53.8636%, P/AP51.5909% |
| FordA pooling ablation | Same FordA data; preserve 500 temporal values in pooled features | Separate fresh run; same adapted training recipe; checkpointed short windows | Partial: seven complete epochs; epoch 7 development accuracy 75.4508%, CE 0.5042354; no final claim |

[Weather development evidence](weather-experiments-20261003T034110177251Z.md) · [weather final evaluation](final-weather-and-forda-pilot-2026-10-09.md) · [full FordA negative result](forda-full-2026-10-14.md) · [pooling method and limits](../docs/forda-pooling-ablation.md).

## Which example is easier to understand, and why?

The LSTM example is easier to trace in this benchmark: its window has a direct temporal meaning, its output is a temperature forecast, and error in degrees Celsius can be compared with a last-observation reference. The indexing still needs care: the supplied example's actual last-observation-to-target offset is nominally 13 hours. The cleaned experiment explicitly fixes 12 hours and uses target timestamps to define splits.

The Transformer example requires tracking attention head dimensions, channel dimensions, normalization and pooling through residual blocks. Shape correctness alone is insufficient: normalization over one channel and pooling over the time axis can remove the information the classifier needs. The negative FordA result and feature regression expose that distinction. The pooling correction recovers temporal features but leaves the degenerate attention branches, so it should be interpreted as a pooling/MLP ablation rather than proof of attention's value.

## Three changes and what they teach

Each weather change modifies one setting relative to B0: 120 observations, 32 LSTM units, learning rate 0.001. Identical target anchors, horizon, seed and preprocessing make the controlled comparison interpretable.

| Change | Development MAE °C | Final MAE °C | Interpretation |
| --- | ---: | ---: | --- |
| B0 reference | 2.0939 | 2.1452 | Reference |
| C1: 72 observations | 2.0684 | 2.1368 | Shorter context gives a small improvement and lower measured training time |
| C2: 64 units | 2.0973 | 2.1665 | More capacity does not guarantee lower error under this budget |
| C3: learning rate 0.0003 | 2.1515 | 2.2197 | A lower rate does not guarantee better performance within ten epochs |

C1 was selected on development MAE before final scoring. Its final 0.0084°C improvement over B0 is small; a single seed supplies no statistical significance claim. The larger improvement versus persistence shows predictive value under this protocol, but not that every modification helps. C2/C3 are retained negative results, not discarded trials.

## Evaluation limitations

Original raw weather validation exposed 17,002 of the 17,121 cleaned final timestamps. The controlled configurations were fixed independently and were not retuned after final scores, but those dates are not wholly blind across both tracks. Raw versus cleaned scores also differ in horizon/data protocol and must not be presented as architecture-only gains.

FordA batch 8 and stratified TRAIN-only development data differ from upstream batch 64/validation_split. Its historical early stopping does not imply useful classification; every development prediction was the training-majority class. The partial pooling ablation preserves this evidence and does not retroactively repair the supplied-example result. The new M/P/A/AP family separates temporal projection/positions from attention using shared initializations and a common development-only protocol; it remains a single-seed exploratory comparison, not a complete factorial or proof of general architectural superiority. Official TEST was scored once under the frozen protocol. M remains the development-selected candidate; its conditional95% Wilson interval is84.09–87.82%.

## Remaining work

The four-arm family and final assessment are complete: [development histories and equal-epoch comparison](forda-study-2026-10-15.md), [frozen official TEST results](forda-final-2026-10-15.md). M already leads at the common epoch15, but differs in capacity and temporal readout; this is no general proof that MLPs beat attention. P/AP probabilities vary weakly despite majority decisions, so their poor learning does not reproduce the original exact singleton-normalization collapse. Gradients and valid shapes are necessary checks, not evidence of useful task learning.

The user has requested a more ambitious phase across all three projects before December. Stronger cheap baselines, falsifiable mechanism/optimization questions, fresh chronological/domain evidence and robust clarification utility are being assessed. New protocols must preserve completed results and distinguish exploratory resampling from independent unseen evaluation. No claim of SOTA or an absolute performance ceiling is supported. The lecture recap's page 12 deliverable table requires source, trained models or reproduction instructions, experimental results and a comprehensive README. No additional report/video requirement is present for these two projects in the supplied sources. Remote publication and Canvas submission remain human actions.
