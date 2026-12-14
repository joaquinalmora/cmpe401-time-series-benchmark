# External development panel, October 20

**All 27 of 27 fits finished.** I split the official TRAIN data for FordB, Wafer and ECG200 into training and development sets. The TEST and final sets stayed closed during this comparison. All scores here are exploratory development results.

| Dataset | Method | Seeds | Balanced accuracy mean ± sample SD | Accuracy mean | Median worker seconds | Median supervised seconds | Peak sampled MB |
|---|---|---:|---:|---:|---:|---:|---:|
| FordB | M | 3 | 89.81 ± 1.35 | 89.88% | 141.831 | 142.171 | 540.3 |
| FordB | MiniRocket | 3 | 95.91 ± 0.62 | 95.92% | 11.943 | 12.278 | 1453.6 |
| FordB | FCN | 3 | 91.80 ± 1.80 | 91.80% | 429.396 | 429.859 | 628.4 |
| Wafer | M | 3 | 95.34 ± 1.52 | 98.67% | 42.459 | 42.858 | 480.4 |
| Wafer | MiniRocket | 3 | 95.61 ± 1.52 | 99.17% | 9.058 | 9.392 | 732.1 |
| Wafer | FCN | 3 | 100.00 ± 0.00 | 100.00% | 74.615 | 74.932 | 517.9 |
| ECG200 | M | 3 | 83.73 ± 4.81 | 81.67% | 6.762 | 7.078 | 475.2 |
| ECG200 | MiniRocket | 3 | 89.29 ± 0.00 | 85.00% | 8.744 | 9.053 | 469.5 |
| ECG200 | FCN | 3 | 61.51 ± 18.91 | 68.33% | 6.465 | 6.827 | 490.5 |

Balanced accuracy is shown as a percentage. The sample standard deviation measures variation across three initialization or transform seeds on one fixed split. It does not measure uncertainty across subjects. Each task is reported separately.

MiniRocket met both criteria set before this descriptive comparison. On at least 2 of the 3 tasks, MiniRocket had to beat FCN or trail it by no more than 2 percentage points in balanced accuracy. It beat FCN on FordB and ECG200 and fell short on Wafer. Across nine runs per method, the median worker time for FCN was 8.237 times that for MiniRocket, above the 5× threshold. Worker time includes imports, compilation, training, prediction, saving and reloading. The table also gives supervised time. Meeting the criteria establishes neither statistical significance nor equivalence. The comparison used development data only.

## Evidence and limits

At the time of this report, the runs used 2,137.754 seconds of the 7,200-second budget, including a 90-second allowance for setup and checks. The [updated total](interpretation.md#recovery-and-resource-evidence) includes later reporting. Each stage had its own time limit, two CPU threads, a monitored 3 GB memory limit and a cutoff of 08:45 on October 21 in Vancouver. The earlier 5,400-second pilot budget stayed separate. All fits started from scratch without reusing weights from the timing runs.

The [per-seed results](summary.json) include metrics, histories, selected epochs or regularization settings and run records. Each completed fit retained the model, checkpoints, checks of the predictions after reloading, development predictions and split IDs. The wrapper isolates Numba caches. The manifest records both lockfile hashes. The only difference in the lockfile was the entry for `certifi`. The fitting code, data, splits, settings, run order and numerical package versions stayed the same. Training ran offline.

Only 97 of the 1,000 Wafer training examples belonged to the minority class, so I looked at balanced accuracy and recall for each class. ECG200 had only 20 development examples, so a single mistake could move the score considerably. No rows were shared across splits. The checks covered exact duplicates across splits, but could not rule out near duplicates or establish that subjects or machines were independent. Three tasks and three seeds are too few to claim that one method is generally better. The earlier FordA and weather results, human evaluation materials and YOLO files stayed unchanged.

## Per-seed selection

| Dataset | Method | Seed | Balanced accuracy | Accuracy | Selected epoch / alpha | Worker seconds |
|---|---|---:|---:|---:|---:|---:|
| FordB | M | 401 | 88.2551% | 88.3242% | 49 | 142.209 |
| FordB | MiniRocket | 401 | 95.8590% | 95.8791% | 1000.0 | 11.472 |
| FordB | FCN | 401 | 93.0304% | 92.9945% | 100 | 429.396 |
| Wafer | M | 401 | 94.4606% | 98.5000% | 45 | 42.034 |
| Wafer | MiniRocket | 401 | 94.7368% | 99.0000% | 0.001 | 8.953 |
| Wafer | FCN | 401 | 100.0000% | 100.0000% | 100 | 74.155 |
| ECG200 | M | 401 | 80.9524% | 80.0000% | 18 | 6.608 |
| ECG200 | MiniRocket | 401 | 89.2857% | 85.0000% | 1000.0 | 8.737 |
| ECG200 | FCN | 401 | 50.0000% | 70.0000% | 3 | 6.465 |
| FordB | M | 402 | 90.6125% | 90.6593% | 48 | 140.865 |
| FordB | MiniRocket | 402 | 95.3153% | 95.3297% | 1000.0 | 11.963 |
| FordB | FCN | 402 | 89.7336% | 89.8352% | 36 | 243.764 |
| Wafer | M | 402 | 94.4606% | 98.5000% | 50 | 42.724 |
| Wafer | MiniRocket | 402 | 97.3684% | 99.5000% | 46.41588833612773 | 9.058 |
| Wafer | FCN | 402 | 100.0000% | 100.0000% | 98 | 74.615 |
| ECG200 | M | 402 | 80.9524% | 80.0000% | 17 | 6.998 |
| ECG200 | MiniRocket | 402 | 89.2857% | 85.0000% | 1000.0 | 8.744 |
| ECG200 | FCN | 402 | 83.3333% | 90.0000% | 1 | 6.144 |
| FordB | M | 403 | 90.5763% | 90.6593% | 48 | 141.831 |
| FordB | MiniRocket | 403 | 96.5492% | 96.5659% | 1000.0 | 11.943 |
| FordB | FCN | 403 | 92.6272% | 92.5824% | 99 | 429.737 |
| Wafer | M | 403 | 97.0922% | 99.0000% | 41 | 42.459 |
| Wafer | MiniRocket | 403 | 94.7368% | 99.0000% | 46.41588833612773 | 9.187 |
| Wafer | FCN | 403 | 100.0000% | 100.0000% | 97 | 74.881 |
| ECG200 | M | 403 | 89.2857% | 85.0000% | 14 | 6.762 |
| ECG200 | MiniRocket | 403 | 89.2857% | 85.0000% | 215.44346900318823 | 8.929 |
| ECG200 | FCN | 403 | 51.1905% | 45.0000% | 9 | 6.910 |

The [independent review](independent-review.json) checked the saved results after the runs finished. The comparison ended without any further tuning or final evaluation at this stage.
