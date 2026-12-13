# FordA pooling ablation — first-epoch checkpoint, October 15, 2026

> **October checkpoint** · [Completed pooling experiment](../../reports/forda-round2-20261130/summary.md)

The new full-data ablation completed its first epoch (360 optimizer steps) with development accuracy **456/721 = 63.2455%**, cross entropy **0.6592579**. Historical supplied-source pooling produced majority-only **370/721 = 51.3176%** after 25 epochs. This is interim development evidence, not a completed run or final TEST performance.

The ten-minute initial session is still active at this snapshot. It is bounded independently, uses two numerical CPU threads, and checkpoints every 32 updates/epoch boundaries. A sampled process-tree reading was approximately 1.52 GB. Later sessions can continue with the same immutable recipe and saved stochastic/optimizer state; an uninterrupted overnight allocation is unnecessary.

The correction retains 500 temporal features instead of averaging the sequence to a near-zero scalar. It leaves singleton-channel normalization unchanged and does not prove learned attention. The historical negative result and all weather results remain intact.

Evidence: current state (local file `outputs/forda-pooling-20261015/state.json`), owned launch receipt (local file `outputs/forda-pooling-20261015-launch.json`), [method and continuation](../../docs/forda-pooling-ablation.md), [feature regression](../../reports/forda-pooling-features-20261015.json), real-process resume E2E (local file `outputs/forda-pooling-resume-qa-20261015T181149054193Z/e2e-receipt.json`).

<details>
<summary>Next steps recorded on October 15</summary>

Next: finish the bounded session, inspect its receipt, run frozen YOLO final assessment while training is idle, then resume healthy FordA checkpoints in capped short windows. Learning history must finish or be explicitly declared partial before frozen final TEST assessment. No tuning will follow final scores.

</details>
