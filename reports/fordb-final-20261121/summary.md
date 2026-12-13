# FordB reserved final — November 21, 2026

One saved MiniRocket classifier (seed 401), selected on TRAIN-only development data before TEST was extracted, scored once on the official FordB TEST set. [Frozen and reviewed protocol](../../docs/methods/fordb-final-20261121.md)

| | Development (TRAIN-only, 728 rows) | TEST (810 rows) |
| --- | --- | --- |
| Accuracy | 95.88% | **82.10%** (665/810; Wilson 95%: 79.31–84.59%) |
| Balanced accuracy | 95.86% | 82.11% |
| Recall, class −1 / +1 | — | 83.04% / 81.17% |

TEST confusion counts (rows true −1, +1; columns predicted −1, +1): `[[333, 68], [77, 332]]`.

The saved model reproduced all 728 recorded development predictions before the ledger claim. The final fitted zero rows and predicted in 0.40 s. A repeat against the same ledger is refused.

## Interpretation

TEST accuracy is 13.8 points below development. FordB's TEST series were recorded under noisier conditions than TRAIN, but the gap cannot be attributed to that shift alone. It also contains selection optimism (MiniRocket was the best of three methods on the same 728 development rows) and the fit used only the 2,908-row fitting split. Errors are roughly balanced between the classes. Only one model was scored, so no comparison with other methods is made.

## Evidence

[Final metrics and predictions](final.json) · [Freeze](freeze.json) and [receipt](freeze-receipt.json) · [Dataset registration](register.json) · [Ledger claim](ledger-claim.json) · [Development panel](../external-panel-main-recovered-20261020/summary.md)
