# FordA Transformer, second round

Written November 30, 2026, before any run in this round. The owner asked whether the supplied Transformer can be made to work, and whether a better Transformer design is worth reporting. The FordA TEST set was scored once in October (the MLP, 86.06%) and stays closed, so everything here is judged on the same development split as the earlier FordA work: 2,880 training and 721 development series from the official TRAIN file, seed-401 stratified split. Development accuracy has been seen many times before, so results here are descriptive and are not test claims.

## Part 1: the tutorial with its pooling fixed

The supplied model averages its output over the 500 time steps (`channels_last`). Every FordA series has mean zero, so the classifier sees the same input for every engine, and our reproduction predicted one class for all 721 development series (51.32%). The tutorial page's own model summary shows a 500-wide pooled vector, which is what `channels_first` gives.

A fresh run of the existing pooling runner (`scripts/run_forda_pooling.py`, documented in [forda-pooling-ablation.md](forda-pooling-ablation.md)) changes only that setting: seed 401, batch 8, Adam 1e-4, up to 150 epochs, patience 10 on development cross entropy, 30-minute sessions, 15 cumulative hours. The October partial run of this ablation cannot be resumed, because the shared supervisor file changed for the weather round; it is preserved. With the same seed and settings, the fresh run's first seven epochs should have the same number of correct development series per epoch as the October run (63.25% to 75.45%); any difference is reported, not hidden.

Part 1 answers only whether the supplied model trains once the classifier receives the whole sequence. Its attention blocks still normalize a single channel, so each block's branch reduces to learned constants, and the fixed model is in effect the input sequence fed to the classifier head. Part 1 says nothing about whether the tutorial's attention learns anything.

Part 1 runs after Part 2, because only one heavy job runs at a time.

## Part 2: a patch Transformer

The tutorial treats each of the 500 readings as a token, with one feature per token. Current time-series Transformers such as PatchTST (Nie et al., 2023) instead cut the series into short patches and embed each patch. Part 2 tests that design and asks whether its attention does any work.

| Arm | Model |
| --- | --- |
| PT | Cut each series into 25 patches of 20 readings. Embed each patch with a Dense layer to 64 features and add fixed sine/cosine positions. Three pre-norm encoder blocks: LayerNorm, multi-head attention (4 heads, key size 16, dropout 0.1), dropout 0.1 and residual add; then LayerNorm, Dense 128 ReLU, dropout 0.1, Dense 64, dropout 0.1 and residual add. Final LayerNorm, average over the 25 patches, Dense 2 softmax |
| PM | The same model with each attention layer replaced by a per-patch Dense 64 ReLU and Dense 64, so patches never exchange information before the final average |

Details: patches are non-overlapping and in time order, reshaping each (500, 1) series to (25, 20). Positions are the existing `FixedPosition` layer (length 25, width 64, denominator 10000, scale 1, no √d scaling). Inputs get no extra normalization, since every FordA series is already scaled to mean 0 and standard deviation 1. Label 1 in the file is class 1 and −1 is class 0. Attention uses key and value size 16 and attention dropout 0.1. Training is compiled Keras `train_on_batch`, not eager. Initial weights are not shared between PT and PM, because they have different layers; both parameter counts are reported.

Both arms: Adam at 0.001, batch 32, up to 100 epochs. Each run draws one random generator from its seed and takes a fresh permutation of the training series from it every epoch. Training stops after 15 epochs without a strictly lower development cross entropy, and the epoch with the lowest development cross entropy is kept (the earliest on a tie). Seeds 401, 402 and 403. Each run is capped at 900 seconds and 3 GB on 2 CPU threads, after a timing check of 30 training steps confirms the cap is realistic. A run that hits a cap is reported as incomplete, and its arm then has no median. There is no search over these settings: the recipe is fixed here, and a poor result is reported as it is.

**Reported for each arm:** development accuracy and cross entropy for each seed, the median and range, the selected epoch and the run time.

**The patch Transformer works** if PT's median development accuracy is at least the MLP M's 87.10% on the same split. Below that it is reported as not working.

**Attention helps** if all six runs complete, PT's median accuracy is at least 1 point (about 7 of 721 series) above PM's, and PT is higher on at least two of the three seeds. The reverse is reported as PM ahead, and anything else as no clear difference. This is a description of one development split, not a significance claim.

**Comparison.** The earlier development references on the same split, three seeds each (median): the MLP M 87.10%, MiniRocket 93.07% and a convolutional network (FCN) 95.56%, plus the supplied Transformer at 51.32% and Part 1's single-seed result. Each used its own complete recipe (learning rate, batch, budget), so this compares recipes, not architectures. A difference from a reference is called a difference only when it is larger than that reference's seed range. Results are worded as "PT reached X% median development accuracy (range a–b) on the split used throughout", without claims about other data. Any selected epoch near 100 is flagged.

## Limits stated in advance

- No new TEST score is possible. Any statement about the patch Transformer is a development result on a split that earlier studies also used.
- Three seeds change the starting weights, dropout and shuffle order. They do not measure variation over different data.
- Patch length 20, width 64 and three blocks are reasonable defaults, not tuned values. A different patch length could do better or worse.
