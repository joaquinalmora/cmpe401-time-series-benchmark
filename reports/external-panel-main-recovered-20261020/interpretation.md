# External classification panel: interpretation

**The prespecified development screen passed.** MiniRocket was within two balanced-accuracy percentage points of FCN on two of the three tasks, with an overall median full-worker cost ratio of 8.237× in its favor. All 27 planned fits completed. Main and Astra independently reproduced cached predictions, metrics, selection and accounting. [Full results](summary.md) · [Main verification](verification.json) · [Independent review](independent-review.json).

| Task | MiniRocket balanced accuracy | FCN balanced accuracy | Difference | FCN / MiniRocket median worker cost |
|---|---:|---:|---:|---:|
| FordB | 95.91% | 91.80% | +4.11 pp | 35.96× |
| Wafer | 95.61% | 100.00% | −4.39 pp | 8.24× |
| ECG200 | 89.29% | 61.51% | +27.78 pp | 0.74× |

Values average three seeds on one fixed development partition. The paired accuracy direction holds for all three seeds on each task. This supports a useful **cost–accuracy tradeoff under the frozen recipes**, with a real accuracy concession on Wafer. FCN is faster on ECG200; the pooled median does not describe every dataset. [Seed points, sample SD and full-worker costs](comparison.png) · [PDF figure](comparison.pdf).

![Three-seed development accuracy and worker cost](comparison.png)

## What the result does and does not establish

MiniRocket is a strong inexpensive reference here. The result does not establish universal superiority, equivalence, SOTA, a best-possible FCN configuration or independent final-set performance. Neural epochs are selected on the same development rows used for the comparison, and different methods use their prescribed optimization/selection recipes. No hyperparameter grid was expanded after observing these results.

ECG200 has only 20 development rows, including six minority examples. FCN balanced accuracy was 50.00%, 83.33% and 51.19%, making its mean sensitive to initialization. MiniRocket's identical scores across seeds do not measure uncertainty from sampling different subjects or examples. Wafer has 19 minority development rows; MiniRocket misses one or two per seed while FCN misses none. The accuracy difference is therefore operationally concrete but based on few minority examples.

Source/machine independence and absence of near duplicates are unestablished; only exact feature duplicates crossing each split were checked. FordB is a related sensor benchmark, not evidence of unrelated-domain transfer. Three tasks and three seeds are a bounded development extension. All official TEST values remain archived/unread; historical FordA/weather finals stay closed. Nothing in a passed descriptive screen authorizes scoring them or retuning on final results.

Cost includes imports/compilation, fitting, development prediction, serialization and reload in the recorded local environments. Median worker time differs from supervised cost, and sampled memory is not a kernel-enforced reservation. The largest sampled process tree was 1,453,604,864 bytes, below the 3 GB ceiling; numerical threads were capped at two.

## Recovery and resource evidence

The original wrapper stopped after the first completed M fit because its MiniRocket bootstrap imported an unavailable identity-check package. That happened before MiniRocket fitting. Original source, failure logs, partial report and the completed fit were preserved. One explicitly reviewed v2 wrapper removed only that dependency; actual synthetic MiniRocket and retained-prefix continuation E2Es passed. The continuation reused the completed fit once and launched only the remaining 26. No packages, fitting engine, recipes or splits were changed.

All 34 ledger entries total **2,137.775994 seconds (35.63 minutes)** before later cached figure/verification work, under the unchanged 7,200-second cap. That total includes the first scientific fit, original/reproduced bootstrap failures, real bootstrap QA, recovery setup and reporting. The separate historical pilot cap was never reset. [Recovery protocol](../../docs/external-panel-bootstrap-recovery-20261020.md). The one pre-existing certifi-only lock difference is recorded with both original/current hashes and does not alter the numerical versions.

All owned training workers, controller and sleep guard exited. No further TS fit is justified merely by remaining overnight availability. Preserve this result and the closed final sets; complete repository/authorship review and publication steps separately. The separate video resource pilot addresses a different unmeasured cost question and does not extend this TS budget.
