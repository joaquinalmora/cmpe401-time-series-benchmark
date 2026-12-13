# FordA final assessment, October 15, 2026

The selected MLP (M) classified **1,136 of 1,320 official TEST sequences correctly (86.0606%)**. Its conditional 95% Wilson interval was 84.09%–87.82%, with cross-entropy of 0.330268. Both the supplied architecture and the training-majority baseline reached 51.5909%.

Development cross-entropy determined the choice of M before TEST access. All four study checkpoints and the supplied baseline were scored once. The partial pooling experiment was excluded. The selection, classification rule and scores remained fixed throughout the [later development-only work](forda-round2-20261130/summary.md).

| Frozen model | Correct / 1,320 | TEST accuracy | 95% Wilson | TEST CE |
|---|---:|---:|---|---:|
| M | 1136 | 86.0606% | 84.09%–87.82% | 0.330268 |
| P | 681 | 51.5909% | 48.89%–54.28% | 0.692523 |
| A | 711 | 53.8636% | 51.17%–56.54% | 0.690291 |
| AP | 681 | 51.5909% | 48.89%–54.28% | 0.692639 |
| original | 681 | 51.5909% | 48.89%–54.28% | 0.692656 |
| TRAIN majority | 681 | 51.5909% | 48.89%–54.28% | — |

![Frozen final comparison and M confusion matrix](figures/forda-final-20261015.png)

The intervals assume independent TEST rows and condition on the fitted models. They exclude variability across training seeds. M has 64,386 parameters and retains the original temporal coordinates. The projected models have about 21,600 parameters each. This single-seed comparison cannot establish a general ranking of MLPs and attention models.

## Prespecified paired contrasts

| Contrast | Accuracy difference, pp | First correct / second wrong | First wrong / second correct |
|---|---:|---:|---:|
| AP−P | 0.0000 | 0 | 0 |
| AP−A | -2.2727 | 288 | 318 |
| AP−M | -34.4697 | 88 | 543 |

AP−P tests attention against the specified pointwise replacement; AP−A tests the specific positional intervention conditional on attention. AP−M is a practical reference, not a capacity-matched contrast. Outcomes are retained as measured.

## Execution, integrity and recovery

All five processes exited successfully within their resource limits. Each saved full-precision predictions before metric export. Total supervised model time was 78.23 s and peak sampled process-tree memory was 662.4 MB. Limits were two numerical CPU threads, 3 GB of sampled memory, 300 s per model and 900 s overall. The synthetic preflight used actual checkpoints. The recovery and integrity test passed in 94.31 s, with peak memory of 558 MB.

An independent check verified all 1,320 TEST row IDs and labels, prediction, cache and checkpoint hashes, correct counts, cross-entropy, class recalls, confusion matrices and paired disagreement counts. An alternate calculation confirmed the Wilson intervals. SciPy was unavailable. The check used cached results without installing dependencies or rerunning models.

[Metrics/class recalls/confusions](forda-final-20261015-metrics.json) · [immutable pre-TEST manifest](forda-final-20261015-manifest.json) · [independent verification/resource receipts](forda-final-20261015-verification.json) · [synthetic E2E](forda-final-e2e-20261015.json) · [evaluation/recovery method](../docs/methods/forda-final-assessment.md). Original caches, pass-started markers and the used project-wide claim remain in local outputs; they are not replaced by these shareable report copies.

## Scope

This first FordA assessment measured one seed under fixed training budgets. It leaves convergence, optimal hyperparameters and the performance ceiling open. It does not establish a ranking against the strongest published methods. The [development comparisons](results.md#forda-classification) preserve the original TEST results.
