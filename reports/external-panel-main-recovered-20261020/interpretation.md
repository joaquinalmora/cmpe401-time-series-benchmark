# External classification panel: interpretation

**MiniRocket met both development criteria.** The rule allowed MiniRocket to trail FCN by at most two percentage points in balanced accuracy on at least two of the three tasks. It beat FCN on FordB and ECG200 but trailed by 4.39 points on Wafer. Across nine runs per method, the median worker time for FCN was 8.237 times that for MiniRocket. All 27 planned fits completed. Two checks independently reproduced the cached predictions, scores, model selection and time accounting. [Full results](summary.md) · [Verification](verification.json) · [Independent review and attribution](independent-review.json).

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

The checks covered exact duplicates across splits. They did not establish that the machines or sources were independent or rule out near duplicates. FordB is another sensor benchmark, so it tells me little about transfer to unrelated domains. I used three tasks and three seeds. At this stage the official TEST sets for those tasks were still unread, and I kept the earlier FordA and weather final results separate from model selection.

Cost includes imports/compilation, fitting, development prediction, serialization and reload in the recorded local environments. Median worker time differs from supervised cost, and sampled memory is not a kernel-enforced reservation. The largest sampled process tree was 1,453,604,864 bytes, below the 3 GB ceiling; numerical threads were capped at two.

## Recovery and resource evidence

The original wrapper stopped after the first completed M fit because its MiniRocket bootstrap imported an unavailable identity-check package. That happened before MiniRocket fitting. Original source, failure logs, partial report and the completed fit were preserved. One explicitly reviewed v2 wrapper removed only that dependency; actual synthetic MiniRocket and retained-prefix continuation E2Es passed. The continuation reused the completed fit once and launched only the remaining 26. No packages, fitting engine, recipes or splits were changed.

All 34 ledger entries total **2,137.775994 seconds (35.63 minutes)** before later cached figure/verification work, under the unchanged 7,200-second cap. That total includes the first scientific fit, original/reproduced bootstrap failures, real bootstrap QA, recovery setup and reporting. The separate historical pilot cap was never reset. [Recovery protocol](../../docs/external-panel-bootstrap-recovery-20261020.md). The one pre-existing certifi-only lock difference is recorded with both original/current hashes and does not alter the numerical versions.

The training processes, controller and sleep guard all stopped when the panel finished. The study ended with the planned fits. The separate video pilot used its own time budget.
