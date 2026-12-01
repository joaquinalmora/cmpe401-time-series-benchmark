# FordA Transformer, second round

November 30, 2026. The supplied Keras Transformer predicted one class for every FordA development series (51.32%). This round asks two questions, under rules written before any run ([protocol](../../docs/forda-round2-protocol.md)): does a current Transformer design work on FordA, and does the supplied model learn once its pooling is fixed? FordA TEST was scored once in October and stays closed, so every number here is development accuracy on the 2,880/721 split from the official TRAIN file that all earlier FordA work used. That split has been seen many times, so these are descriptive results, not test claims.

## Part 2: a patch Transformer

PatchTST-style design (Nie et al., 2023): each 500-reading series is cut into 25 non-overlapping patches of 20 readings, each patch is embedded to 64 features with fixed sine/cosine positions, then three pre-norm encoder blocks and an average over patches. PM is the same model with attention replaced by a per-patch layer, so patches never exchange information before the final average. Adam 0.001, batch 32, up to 100 epochs, stop after 15 epochs without lower development cross entropy, keep the lowest.

| Run | Correct / 721 | Accuracy | Cross entropy | Selected / last epoch | Seconds |
| --- | ---: | ---: | ---: | --- | ---: |
| PT, seed 401 | 646 | 89.60% | 0.2534 | 7 / 22 | 22.6 |
| PT, seed 402 | 656 | 90.98% | 0.2561 | 10 / 25 | 24.4 |
| PT, seed 403 | 655 | 90.85% | 0.2217 | 9 / 24 | 23.6 |
| PM, seed 401 | 642 | 89.04% | 0.2316 | 11 / 26 | 18.4 |
| PM, seed 402 | 647 | 89.74% | 0.2282 | 16 / 31 | 19.5 |
| PM, seed 403 | 644 | 89.32% | 0.2352 | 11 / 26 | 15.5 |

PT has 102,018 parameters and PM 77,058. Peak memory was 0.6 GB.

- **The patch Transformer works** by the rule set in advance. PT reached 90.85% median development accuracy (range 89.60–90.98%) on the split used throughout, above the MLP M's 87.10% (range 87.10–88.07%) and far above the supplied Transformer's 51.32%.
- **Attention helps by the predeclared rule, narrowly.** PT's median accuracy is 1.53 points above PM's (89.32%, range 89.04–89.74%), and PT is higher on all three seeds. Most of the gain over the supplied model comes from patching itself: PM already reaches 89.32% without any exchange between patches.
- **The probabilities do not back the attention gain.** PM has the lower median cross entropy (0.2316 against 0.2534), so PT classifies slightly more series correctly but is less well calibrated. The accuracy verdict stands as defined, with this caveat.
- **PT peaks early.** Its selected epochs are 7 to 10, after which development cross entropy rises. No selected epoch is near the 100-epoch limit.
- **It is not the best model on this split.** MiniRocket (93.07%, range 93.07–93.20%) and the convolutional network FCN (95.56%, range 90.85–96.53%) used their own complete recipes and reached higher medians. PT's median is below MiniRocket's whole range.

| Development references on the same split | Median accuracy (3 seeds) |
| --- | ---: |
| Supplied Transformer (one seed) | 51.32% |
| Supplied Transformer, pooling fixed (one seed) | 84.88% |
| MLP M | 87.10% |
| Patch Transformer without attention (PM) | 89.32% |
| **Patch Transformer (PT)** | **90.85%** |
| MiniRocket | 93.07% |
| FCN | 95.56% |

These compare complete recipes (learning rate, batch, budget), not architectures in isolation.

## Part 1: the supplied model with its pooling fixed

The supplied model with only its pooling changed to `channels_first` (seed 401, batch 8, Adam 1e-4, patience 10) trained for 52 epochs and kept epoch 42: **612 of 721 development series correct, 84.88%**, cross entropy 0.3759. The same model with the original pooling predicted one class for every series (51.32%). It took 5.2 hours of CPU time across 17 sessions of at most 30 minutes, with the laptop asleep in between; peak memory was 1.76 GB.

| Epoch | 1 | 7 | 14 | 20 | 30 | 42 (kept) | 52 (stopped) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development accuracy | 63.25% | 75.45% | 80.72% | 82.39% | 82.94% | 84.88% | 84.47% |

- **Reproducible.** The first seven epochs have exactly the same number of correct series as the October partial run of the same ablation.
- **One setting was the whole failure.** With the classifier given the full sequence, the supplied model learns. 84.88% on development is close to the roughly 85% test accuracy the tutorial page reports, though the tutorial's figure is on the official TEST set with batch 64, so the two are not directly comparable.
- **It is not evidence for attention.** The attention blocks still normalize a single channel, so each block's branch reduces to learned constants and the model is in effect the input sequence fed to the tutorial's MLP head. It lands just below the separate MLP M (87.10% median), which is that kind of model.

[Result, history and selection](corrected-tutorial.json)

## Checks

[E2E receipt](e2e-patch-receipt.json), on a 64/16-series QA subset: 25 patches of 20 readings; PT has three attention layers and PM none; changing the last patch moves the first patch's token in PT but not in PM; the kept epoch has the lowest development cross entropy and the saved model reproduces its predictions; runs are never overwritten; the worker opens FordA TRAIN and never FordA TEST. Per-run results and resource receipts: [patch-runs.json](patch-runs.json), [patch-summary.json](patch-summary.json).

## Limits

- No new TEST score is possible, and the development split was used by every earlier FordA study.
- Three seeds vary starting weights, dropout and shuffle order, not the data.
- Patch length 20, width 64 and three blocks are untuned defaults.
