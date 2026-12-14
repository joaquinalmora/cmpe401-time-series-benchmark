# FordA Transformer, second round

November 30, 2026. In the first full training run, the supplied Keras Transformer predicted class 0 for every FordA development example (51.32% accuracy). I wanted to see if changing the pooling alone would help and how well a newer Transformer would do on the same data.

The comparison rules were fixed before training. I used the same 2,880 training and 721 development examples from the official TRAIN file as in the earlier runs. The official TEST set had already been scored once in October and stayed closed. Since I had used this development split several times, the scores below only describe performance on that split.

## Patch Transformer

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
- PT met the prespecified accuracy criterion. Its median exceeded PM's by 1.53 percentage points, and PT scored higher on all three seeds. PM still reached a median of 89.32% (range 89.04–89.74%) without exchanging information between patches. Both variants changed the supplied model in several ways, and PT had 24,960 more parameters than PM. These comparisons cannot isolate the effect of patching alone.
- PM had lower median cross-entropy (0.2316 versus 0.2534 for PT), despite PT's higher accuracy. The accuracy comparison was specified in advance. Cross-entropy alone cannot establish which model was better calibrated.
- **PT peaks early.** Its selected epochs are 7 to 10, after which development cross entropy rises. No selected epoch is near the 100-epoch limit.
- **It is not the best model on this split.** MiniRocket (93.07%, range 93.07–93.20%) and the convolutional network FCN (95.56%, range 90.85–96.53%) used their own complete recipes and reached higher medians. PT's median is below MiniRocket's whole range.

| Development references on the same split | Development accuracy |
| --- | ---: |
| Supplied Transformer (one seed) | 51.32% |
| Supplied Transformer, pooling fixed (one seed) | 84.88% |
| MLP M | 87.10% |
| Patch Transformer without attention (PM) | 89.32% |
| **Patch Transformer (PT)** | **90.85%** |
| MiniRocket | 93.07% |
| FCN | 95.56% |

The two supplied-model rows each show a single run. All other rows show medians over three seeds. Learning rate, batch size and training budget vary across these comparisons.

## Supplied model with corrected pooling

The supplied model with only its pooling changed to `channels_first` (seed 401, batch 8, Adam 1e-4, patience 10) trained for 52 epochs and kept epoch 42: **612 of 721 development series correct, 84.88%**, cross entropy 0.3759. The same model with the original pooling predicted one class for every series (51.32%). It took 5.2 hours of CPU time across 17 sessions of at most 30 minutes, with the laptop asleep in between; peak memory was 1.76 GB.

| Epoch | 1 | 7 | 14 | 20 | 30 | 42 (kept) | 52 (stopped) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development accuracy | 63.25% | 75.45% | 80.72% | 82.39% | 82.94% | 84.88% | 84.47% |

- **Reproducible.** The first seven epochs have exactly the same number of correct series as the October partial run of the same ablation.
- Changing only the pooling raised development accuracy from 51.32% to 84.88%. The tutorial reports about 85% on official TEST using batch 64. The different split and batch size prevent a direct comparison.
- The residual branches still normalize a single channel, which reduces their contributions to learned constants. Retaining the sequence gives the MLP classifier access to the original temporal pattern. This explains why the model can learn without showing that attention contributed. The separate MLP M reached a median of 87.10%.

[Result, history and selection](corrected-tutorial.json)

## Checks

[E2E receipt](e2e-patch-receipt.json), on a 64/16-series QA subset: 25 patches of 20 readings; PT has three attention layers and PM none; changing the last patch moves the first patch's token in PT but not in PM; the kept epoch has the lowest development cross entropy and the saved model reproduces its predictions; runs are never overwritten; the worker opens FordA TRAIN and never FordA TEST. Per-run results and resource receipts: [patch-runs.json](patch-runs.json), [patch-summary.json](patch-summary.json).

## Limits

- No new TEST score is possible, and the development split was used by every earlier FordA study.
- Three seeds vary starting weights, dropout and shuffle order, not the data.
- Patch length 20, width 64 and three blocks are untuned defaults.

<details>
<summary>Original experiment record</summary>

[November 30 protocol, recorded before training](../../docs/forda-round2-protocol.md)

</details>
