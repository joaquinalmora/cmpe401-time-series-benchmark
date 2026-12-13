# FordA M/P/A/AP development study — October 15, 2026

All four fresh arms completed normally in **3,289.10 seconds (54 min 49 s)**. M/A reached the fixed 50-epoch ceiling; P/AP stopped under the predeclared patience-10 rule. No resource cap was raised or hit. The development-selected candidate is **M**, using minimum development cross entropy; official TEST remains reserved.

| Arm | Parameters | Epochs / selected | Dev accuracy | Balanced accuracy | Dev CE | Wall s | Peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| M | 64,386 | 50 / 50 | 87.1012% | 87.0740% | 0.322233 | 181.96 | 497.8 |
| P | 21,570 | 18 / 8 | 51.3176% | 50.0000% | 0.692620 | 360.46 | 532.1 |
| A | 21,634 | 50 / 49 | 54.5076% | 54.3663% | 0.686111 | 2096.67 | 724.8 |
| AP | 21,634 | 15 / 5 | 51.3176% | 50.0000% | 0.692665 | 648.65 | 728.3 |

All arms use the same disjoint 2,880/721 TRAIN-only split, seed 401, batch 8 and Adam 1e-4. Corresponding projection/FF/head initializations are shared across P/A/AP; A/AP share attention initialization. Pilot checkpoints were not transferred. M is not capacity matched. [Architecture](../docs/methods/forda-attention-study.md) · [frozen plan](forda-study-plan-20261015.json).

![Full learning histories](figures/forda-study-learning-curves-20261015.png)

## Equal-epoch comparison

Epoch 15 is the last epoch common to all four arms. This guards against interpreting M’s advantage solely as additional epochs after P/AP early stopping. It does not equalize parameter count or wall time.

| Arm | Epoch 15 development accuracy | Epoch 15 development CE |
|---|---:|---:|
| M | 81.4147% | 0.433281 |
| P | 51.3176% | 0.694701 |
| A | 54.0915% | 0.690952 |
| AP | 51.3176% | 0.693265 |

## Observations and limits

M correctly classifies 628/721 development examples, versus 370/721 for the TRAIN-majority reference; its confusion matrix is `[[326,44],[49,302]]`. P and AP selected checkpoints predict only class 0. A correctly classifies 393/721 with confusion `[[221,149],[179,172]]`: a small descriptive gain over majority, substantially below M. All confusion matrices use rows=true, columns=predicted.

M still improves development loss at the last allowed epoch; reaching 50 does not establish convergence. A’s selected epoch 49 is also late. P/AP early stopping establishes no further CE improvement under this exact patience/budget, not an inability of those architecture families to learn under other recipes. Training losses accumulate while weights change and dropout is active; development uses epoch-end inference, so the loss gap alone does not classify overfitting.

AP−A tests positions conditional on this attention implementation; AP−P compares attention to the specified pointwise replacement. The measured outcome does not demonstrate a useful gain from attention or added positions under this recipe. P/AP are not another exact representation-collapse bug: their cached class 1 probabilities vary across examples (P 0.48129–0.49860, AP 0.47527–0.48746), although all remain below 0.5. Training losses near 0.693 suggest inadequate learning under this recipe; optimization, regularization, positional scale and readout effects are not isolated. Synthetic nonzero gradients show that attention can operate, not that it learned useful FordA features. Shared initializations improve control, but one seed, different capacities and no full factorial prevent architecture-wide or statistical-significance claims. The supplied baseline’s information bottleneck remains a separate exact source/mechanism finding; it does not explain every new arm’s outcome.

[Independent verification, full histories, selected checkpoint hashes and recomputed metrics](forda-study-20261015-verification.json) · [cached-only analysis method](../docs/methods/forda-study-training.md). All complete receipts, shared row IDs/labels, probability normalization, best-epoch selection and weight hashes passed independent checks. No model call or TEST access occurred in this analysis.

Next: scientific interpretation checkpoint and the guarded one-time final assessment. Final scores cannot replace the development-selected candidate or drive retuning.
