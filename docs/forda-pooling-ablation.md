# FordA pooling ablation and short-session continuation

**November 30, 2026:** a fresh run of this ablation completed: epoch 42 kept, 84.88% development accuracy (612/721), with its first seven epochs identical to the October partial run. [FordA round 2](../reports/forda-round2-20261130/summary.md)

The original 25-epoch reproduction is preserved. Its development accuracy matches the training-majority classifier, and all 721 predictions are class 0. The new run is an independently labelled ablation, not a replacement for that result.

## Why change pooling?

For input `(N, 500, 1)`, the pinned code normalizes each attention/feed-forward residual branch over a singleton final channel. Each branch becomes a learned constant. Residual addition preserves the original sequence plus constants, but `GlobalAveragePooling1D(data_format="channels_last")` then averages the 500 time steps. The normalized FordA signals have nearly zero sequence mean, so the classifier receives almost identical inputs.

Both the exact pinned Python source and notebook contain `channels_last`; this was not introduced by the local runner. The published Keras page's displayed model summary instead has a 500-wide pooled vector and 64,128 parameters in the first Dense layer. That displayed output is inconsistent with the shown code's one-wide vector. Source inspection does not establish which code produced the published metrics.

This ablation changes only that pooling argument to `channels_first`. Although the input remains `(N,500,1)`, pooling now averages the singleton dimension and retains 500 temporal values, matching the displayed summary width. It is equivalent to preserving the sequence for an MLP head. **Singleton-channel normalization is unchanged; this is not evidence that the attention blocks learn temporal relationships.** A feature-projection redesign would be a separate experiment and is not silently included.

The actual inference regression uses two distinct exactly zero-mean signals. Original pooling produces identical one-wide features; corrected pooling produces 500-wide features differing by 2.0. [Feature receipt](../reports/forda-pooling-features-20261015.json).

## Reproduce the mechanism with two signals

The synthetic check isolates feature preservation before the classification head. Each input contains 250 values of +1 and 250 values of −1. Their ordering differs.

```text
Time index       0                  249 250                  499
Signal A         +1 +1 +1 ········· +1  −1 −1 −1 ········· −1
Signal B         +1 −1 +1 −1 ··························· +1 −1
Mean             A = 0                  B = 0

Actual input batch                          (2, 500, 1)
                                                   │
Singleton-channel normalized residual blocks      │
preserve each input sequence plus constants         │
                              ┌────────────────────┴───────────────────┐
                              ▼                                        ▼
Pooling axis                  time (500 steps)                         channel (1 value)
data_format                   channels_last                            channels_first
Feature batch                 (2, 1)                                   (2, 500)
Maximum A/B difference        0.0                                      2.0
```

The differences above come from actual inference through the two models built by the existing [regression](../tests/e2e_forda_pooling_features.py), with seed 401 and dropout disabled for inference. The diagram's intermediate sequence-plus-constants description follows singleton-channel normalization and the residual additions. Learned normalization offsets can change the common pooled value while preserving the collapse for equal-mean inputs.

With the locked project environment installed, run from the project root. This check reads the pinned notebook, constructs the models and uses the two synthetic inputs.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tests/e2e_forda_pooling_features.py
```

Expected JSON includes `passed: true`, `checks.source.feature_shape: [2, 1]`, `checks.corrected.feature_shape: [2, 500]`, and maximum between-sequence differences `0.0` and `2.0`. The [October 15 receipt](../reports/forda-pooling-features-20261015.json) retains those values and source hashes.

The separate [M/P/A/AP comparison](forda-attention-study.md) selected the MLP M, whose frozen final assessment was **86.0606% accuracy (1,136/1,320)**. The October pooling-only ablation's latest complete epoch reached **75.4508% development accuracy** and its run remains partial. These results belong to different experiments and evaluation splits. The synthetic feature check establishes the pooling mechanism; the M/P/A/AP study measures the separately defined model alternatives.

Source: [official Keras example](https://keras.io/examples/timeseries/timeseries_classification_transformer/), pinned revision `09fead820fa3aa993a6b49e62f97030a0452ae81`. Exact fetched source bytes and hashes remain in `reports/forda-pooling-investigation-20261015/`; original prepared notebooks and `notebooks/sources.json` are unchanged.

## Training protocol

`run_forda_pooling.py` retains the original adapted runner's seed 401, TRAIN-only stratified 2,880/721 split, batch 8, Adam 0.0001, eager TensorFlow execution, four blocks, dropout settings, up to 150 epochs, and patience 10. Lowest development cross entropy selects the checkpoint. Official TEST is never read by training. The original notebook uses batch 64 and a different validation split; this is a disclosed adapted reproduction.

A fresh output identity is required because the Dense head shape changes. No baseline optimizer/weights are transferred. Model, optimizer, all 13 dropout generators, shuffle/cursor, patience and best-checkpoint state are restored on continuation. Source/data/runtime bindings must match exactly.

The real-process E2E compares uninterrupted versus mid-epoch and epoch-boundary interruption/resume, including a different session window after resume. Integer state matches exactly; float32 arrays and development predictions match at rtol 1e-5 / atol 1e-6. [Receipt](../outputs/forda-pooling-resume-qa-20261015T181149054193Z/e2e-receipt.json).

## Reproduction

From the project root after environment/data/protocol preparation:

```sh
.venv/bin/python -B tests/e2e_forda_pooling_features.py
.venv/bin/python -B tests/e2e_forda_pooling_resume.py
.venv/bin/python -B scripts/run_forda_pooling.py --output outputs/forda-pooling-NEW --epochs 150 --seconds 600 --total-seconds 54000
.venv/bin/python -B scripts/run_forda_pooling.py --output outputs/forda-pooling-NEW --resume --seconds 1800
```

Windows are at most 30 minutes; the immutable complete-run budget is at most 15 cumulative hours, including startup/validation/checkpoint overhead. `--deadline` may additionally shorten the current window and may differ between sessions. No continuous 14-hour allocation is required. A window boundary pauses cooperatively and saves progress. A separate supervisor enforces wall time and a sampled 3 GB process-tree RSS threshold, two numerical CPU threads and a 15 s saving grace. Brief RSS overshoot is possible between samples. A lock rejects competing corrected trainers; orchestration must still ensure other project trainers/inference are idle.

`state.json` is the committed recovery point and normally says `paused` even while the worker is running. Use the owned process receipt plus checkpoint modification/progress, not that field alone, to determine liveness. `control.json` records cumulative wall time after each session; `sessions/*/{launch,receipt}.json` records each window. `worker.log` appends progress. Never edit bound executable source while the run is active.

If a session ends normally with `result.status=paused` and a session-window reason, a later session can continue it. On resource stop, unexpected failure, corrupt checkpoint or no progress, retain evidence and investigate; do not automatically restart. Budget exhaustion is partial completion. A completed result and `selection-freeze.json` must precede a separately controlled final TEST assessment. Final scores cannot guide further tuning.
