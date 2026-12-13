# FordA AP trainability diagnostic — October 15, 2026

> **October diagnostic** · [Full-data follow-up](forda-ap-lr-20261015/summary.md)

The AP architecture can fit the fixed balanced 32-example TRAIN subset at Adam 1e-3. At the original 1e-4 rate neither dropout condition reaches the prespecified ≥95% gate within 1,000 updates. This identifies learning-rate sensitivity, not improved generalization or attention-specific value.

| Rate | Dropout | Updates | Correct / 32 | CE | Gate |
|---|---|---:|---:|---:|---|
| 0.0001 | on | 1000 | 22 | 0.67597 | fail |
| 0.0001 | off | 1000 | 25 | 0.65995 | fail |
| 0.001 | on | 500 | 32 | 0.05018 | pass |
| 0.001 | off | 300 | 31 | 0.16437 | pass |

All four cells completed normally in 286.85 s, peak sampled worker-tree RSS 694.1 MB, CPU 2. Initial trainable tensors match across cells. Every saved checkpoint reloads to identical cached predictions; independent checks reproduce subset IDs/labels, accuracy, CE and file hashes.

![TRAIN learning histories](figures/forda-trainability-20261015.png)

The dropout-off high-rate cell reached its first passing check sooner. Terminal accuracies are not comparable fixed-budget outcomes: each cell stops at its first scheduled passing check. 500 batch-eight updates represent approximately 125 passes over these 32 examples; the historical full-data AP run stopped after 15 epochs. This small-set fit cannot explain the full-data result by itself, establish useful learned attention, or rank generalization. No development or official TEST was scored. Diagnostic weights will not be transferred.

<details>
<summary>Next steps recorded on October 15</summary>

Astra recommends MiniRocket+ridge and a small CNN timing/trainability reference first, then at most one fresh AP experiment changing only learning rate to 1e-3 with original dropout, full-data shared protocol and a separate 3,600 s cumulative cap if the shared batch budget permits. Verified continuation is required before splitting that fit into sessions; no new AP grid or official TEST reopening.

</details>

[Frozen protocol](../docs/forda-trainability.md) · [Independent verification](forda-trainability-20261015-verification.json) · Raw result (local file `outputs/forda-trainability-20261015/result.json`) · Resource receipt (local file `outputs/forda-trainability-20261015/control.json`).
