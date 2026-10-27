# External development panel — October20overnight

**COMPLETE: 27/27fits.** FordB/Wafer/ECG200 officialTRAIN-only fitting/development splits; allTEST/final sets remain closed. All results below are exploratory development, not independent test performance.

| Dataset | Method | Seeds | Balanced accuracy mean ± sampleSD | Accuracy mean | Median worker seconds | Median supervised seconds | Peak sampled MB |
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

Balanced-accuracy values are percentages. SampleSD is variation over three initialization/transform seeds on one fixed split, not subject-level uncertainty. Task sizes are not pooled.

Prespecified descriptive screen **PASSED**: MiniRocket within2balancedpercentagepoints ofFCN on2/3tasks; median full-worker FCN/MiniRocket cost ratio8.237× (required≥5×). This is not an equivalence or significance claim and does not authorize TEST scoring. Cost includes cold imports/compilation, prediction, save and reload, not just optimization. Supervised costs are also shown.

## Evidence and limits

New immutable7200second ledger currently charges2137.754seconds, including conservative90second setup/QA. A separate reporting debit/ending verification may follow. CPU2/sampled3GB; all stages use owned-process supervision, fixed individual caps and08:45October21Vancouver cutoff. The prior5400second pilot/timings/QA are retained, not reset. Every scientific fit starts fresh, with no timing-weight transfer.

[Full per-seed metrics, histories/selected epochs/alphas and receipts](summary.json). New output retains model/checkpoint, selected-epoch prediction reload checks, development prediction arrays and split IDs for each completed fit. The new wrapper isolates numba caches. Frozen fitting code, data/splits/recipes/order and full numerical versions are preserved. The new manifest documents an exactcertifi-only requirements-lock change with both archived/current hashes; numerical packages/source remain unchanged and fitting is offline.

Wafer is imbalanced (97/1000minority in suppliedTRAIN), so balanced accuracy and per-class recall matter. ECG200development has only20rows, giving coarse, unstable estimates. These are row-disjoint development partitions; subject/machine independence and near-duplicate absence are not established. Only exact cross-split feature duplicates were audited. Three tasks/three seeds do not establish broad superiority or SOTA. All historical FordA/weather finals and human/YOLO materials remain unchanged.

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

No final inference, new grid, recipe changes, publication or submission follows automatically. Astra cached outcome audit is recorded separately after completion.
