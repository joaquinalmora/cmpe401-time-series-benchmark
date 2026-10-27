# FordA frozen final assessment — phase1, October15,2026

The development-selected MLP **M** correctly classified **1,136/1,320 official TEST sequences (86.0606%)**. Its conditional95% Wilson interval is84.09%–87.82%, CE0.330268. The original supplied architecture and TRAIN-majority reference score51.5909%. This is a completed, bounded single-seed result; **SOTA has not been established**.

The final event was frozen before TEST access. All four study checkpoints and the original negative baseline were scored once; M remains selected by development CE rather than TEST ranking. The partial pooling diagnostic was excluded. The frozen phase-one candidate, classification rule and recorded TEST assessment were not revised. Later development-only model fitting is [reported separately](results.md); no additional official TEST assessment followed.

| Frozen model | Correct /1320 | TEST accuracy | 95% Wilson | TEST CE |
|---|---:|---:|---|---:|
| M | 1136 | 86.0606% | 84.09%–87.82% | 0.330268 |
| P | 681 | 51.5909% | 48.89%–54.28% | 0.692523 |
| A | 711 | 53.8636% | 51.17%–56.54% | 0.690291 |
| AP | 681 | 51.5909% | 48.89%–54.28% | 0.692639 |
| original | 681 | 51.5909% | 48.89%–54.28% | 0.692656 |
| TRAIN majority | 681 | 51.5909% | 48.89%–54.28% | — |

![Frozen final comparison and M confusion matrix](figures/forda-final-20261015.png)

Intervals assume independent TEST rows and condition on the fixed fitted model. They do not measure training-seed variability or establish architecture-level significance. M has64,386 parameters versus~21,600 for the projected controls and preserves temporal coordinates directly. Its superiority here does not establish a general MLP-versus-attention ranking.

## Prespecified paired contrasts

| Contrast | Accuracy difference, pp | First correct / second wrong | First wrong / second correct |
|---|---:|---:|---:|
| AP−P | 0.0000 | 0 | 0 |
| AP−A | -2.2727 | 288 | 318 |
| AP−M | -34.4697 | 88 | 543 |

AP−P tests attention against the specified pointwise replacement; AP−A tests the specific positional intervention conditional on attention. AP−M is a practical reference, not a capacity-matched contrast. Outcomes are retained as measured.

## Execution, integrity and recovery

All five passes completed with return0, no resource stop and full-precision caches committed before metric export. Total supervised model-process time was **78.23s**, peak sampled process-tree RSS **662.4MB**. Limits were two numerical CPU threads, sampled3GB,300s/model and900s aggregate. Every owned worker was verified exited. The preceding actual-checkpoint synthetic preflight passed. The synthetic recovery/integrity E2E passed in94.31s, peak558MB.

Independent cached-only verification checks all1,320 row IDs and labels against official TEST, full-precision prediction/cache/checkpoint hashes, correct counts, CE, class recalls/confusions, Wilson intervals via an alternate algebraic implementation, and paired disagreement counts. SciPy was unavailable; no dependency was installed, and no model was rerun.

[Metrics/class recalls/confusions](forda-final-20261015-metrics.json) · [immutable pre-TEST manifest](forda-final-20261015-manifest.json) · [independent verification/resource receipts](forda-final-20261015-verification.json) · [synthetic E2E](forda-final-e2e-20261015.json) · [evaluation/recovery method](../docs/forda-final-assessment.md). Original caches, pass-started markers and the used project-wide claim remain in local outputs; they are not replaced by these shareable report copies.

## What this closes and what it does not

This closes the first frozen FordA development-and-assessment phase. It does not establish a performance ceiling, a competitive SOTA comparison, optimal hyperparameters or convergence. The user has requested a more ambitious next research phase across all three projects. New hypotheses must be grounded in relevant literature and tested under a prospective protocol; reshuffling or renaming already exposed final data cannot make it pristine. Historical final scores remain preserved. No new experiment is represented as completed here.
