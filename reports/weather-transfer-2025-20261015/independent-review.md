# Independent cached weather audit

An independent agent verified 21 frozen input, source and model hashes, the claim and evaluation settings, 8,581 aligned targets, five prediction hashes and both 68-batch neural prediction sequences. Persistence uses the temperature at forecast time. The daily seasonal baseline uses the temperature 12 hours earlier, a full day before the target. Reconstructing the ridge solution with an unpenalized intercept gave coefficients within 3.40 × 10⁻⁹ of those saved. Of the four prespecified penalties, α = 1 minimized MAE on 8,396 development targets from 2014 after fitting on 43,645 training targets.

The independent calculation reproduced all MAE, RMSE and bias values. A separate prefix-sum implementation of the 14-day block bootstrap gave a C1 minus ridge MAE of −0.049648918 °C with a 95% interval of −0.156414809 to +0.052553396 °C. C1 had the lowest observed MAE. The interval establishes neither superiority nor equivalence. The review found no discrepancy and required no new inference or retuning. The 2026 observations were still reserved at the time of this audit.

[Hash-bound review receipt](independent-review.json) · [Interpretation](interpretation.md) · [Full results](results.json).
