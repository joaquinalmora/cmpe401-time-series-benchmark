# FordA full adapted training — October 14, 2026

## Outcome

Training completed normally at **10:03 p.m. October 14 (America/Vancouver)**, stopping after 25 epochs under the predeclared patience-10 rule. The minimum-development-loss checkpoint is epoch 15. The run made 9,000 Adam updates on all 2,880 prepared training examples. This is a completed adapted training run with an unsuccessful classification outcome, not a useful classifier or a completed time-series submission.

| Development measure | Result |
| --- | ---: |
| Accuracy | 370/721 = 51.3176% |
| Cross entropy | 0.6927999258 |
| Training-majority reference accuracy | 370/721 = 51.3176% |
| Predictions: class 0 / class 1 | 721 / 0 |
| Recall: class 0 / class 1 | 100% / 0% |
| Balanced accuracy | 50% |

The training partition has 1,476 class-0 and 1,404 class-1 examples; the reference class was chosen from these training labels. The development partition has 370 class-0 and 351 class-1 examples. Every selected-checkpoint prediction is class 0. Class-0 probabilities range only from 0.51319867 to 0.51319891. Accuracy remained 51.3176% at every recorded epoch. The result is majority-level performance; the small loss decrease does not demonstrate useful classification.

Confusion matrix (rows true, columns predicted): `[[370, 0], [351, 0]]`.

## Runtime and verification

Total supervised wall time was **8,575.29 seconds (2 h 22 min 55 s)**; peak sampled worker-tree RSS was **1,693,974,528 bytes (1.694 GB)**. No time/memory limit was hit. Two numerical CPU threads, local compute, no paid compute or new data downloads.

The independent verification recomputes development accuracy/cross entropy from retained predictions, checks the original TRAIN row identities and disjoint 2880/721 split, verifies finite normalized probabilities, computes the training-only majority reference, and verifies the selected model/variable/configuration hashes. It does not load a model or run inference while YOLO trains.

[Verification receipt](forda-full-20261014-verification.json) · [run receipt](../outputs/forda-full-20261014/result.json) · [history and continuation state](../outputs/forda-full-20261014/state.json) · [frozen selection](../outputs/forda-full-20261014/selection-freeze.json).

## Recipe and limitations

The hash-checked pinned notebook supplies the architecture and Adam learning rate. Disclosed adaptations: batch 8 instead of 64; stratified official-TRAIN-only development split instead of notebook validation_split; explicit seed-401+epoch shuffling; eager TensorFlow execution and a monitored train_on_batch loop; explicit model/Adam/dropout variable checkpoint restoration. Eager execution was adopted after compiled restart comparisons showed intermittent numerical divergence. The original October 9 pilot remains intact.

The run did not restart during full training; its selected checkpoint reload was verified. Separate bounded E2E checks established mid-epoch/epoch-boundary continuation with exact integer generator state and explicit float32 numerical tolerances. This is a single seed and an adapted reproduction. It does not reproduce a claimed upstream accuracy or establish Transformer-versus-LSTM superiority across different datasets/tasks.

**Official FordA TEST remains unscored.** Frozen selection precedes any later final scoring. No retuning, new architecture, or replacement run was launched in response to this result.

## Static architecture diagnosis

The local pinned model takes `(500, 1)` inputs. Each attention/feed-forward residual branch ends in `LayerNormalization` with its default final-axis normalization while that axis has only one feature. Normalizing a singleton channel yields the learned offset, independent of the signal. Consequently, the residual blocks preserve the original sequence plus learned constants. `GlobalAveragePooling1D(data_format="channels_last")` then averages the 500 time positions, leaving only the sequence mean plus those constants for the classifier.

All 3,601 supplied TRAIN sequences have means near zero: the largest absolute mean in the stored input values is 7.744e-9. This is a structural information bottleneck in the local architecture and accounts for the nearly constant classifier input in exact arithmetic, consistent with the saved majority-only predictions. The intended pooling convention in the supplied/upstream example still needs checking before a separately identified correction. This diagnosis used source inspection and TRAIN input statistics; no new model training or TEST scoring occurred.

## Remaining work

- Check the intended pooling convention against the supplied/original example before a separately labelled correction of the verified local information bottleneck. Preserve this run and its negative outcome.
- If a change is justified, record its hypothesis/recipe and use development data only; do not silently relabel it as this reproduction.
- Complete the frozen-config final assessment, honest Transformer/LSTM reflection and reproducibility/package checks. Weather results and their overlap caveat remain unchanged.
- Obtain the detailed instructor-defined submission-component list before the final submission check.

## Overnight queue at 10:11 p.m. October 14

YOLO 640 started automatically after FordA completed, at 10:03 p.m. It is progressing through its first full-data epoch; no completed-epoch metrics are available yet. YOLO 320 remains queued behind a completed 640 run, subject to the shared 8:45 a.m. cutoff. This checkpoint does not claim either YOLO experiment is complete.
