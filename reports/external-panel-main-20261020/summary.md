# External development panel — October20overnight

**PARTIAL: 1/27fits.** FordB/Wafer/ECG200 officialTRAIN-only fitting/development splits; allTEST/final sets remain closed. All results below are exploratory development, not independent test performance.

| Dataset | Method | Seeds | Balanced accuracy mean ± sampleSD | Accuracy mean | Median worker seconds | Median supervised seconds | Peak sampled MB |
|---|---|---:|---:|---:|---:|---:|---:|
| FordB | M | 1 | 88.26 ± NA | 88.32% | 142.209 | 142.636 | 527.1 |

Balanced-accuracy values are percentages. SampleSD is variation over three initialization/transform seeds on one fixed split, not subject-level uncertainty. Task sizes are not pooled.

The full-panel screen was not computed on this partial run. Missing fits are not zero scores. No retries, substitutions or extra tuning are authorized by this report.

## Evidence and limits

New immutable7200second ledger currently charges232.752seconds, including conservative90second setup/QA. A separate reporting debit/ending verification may follow. CPU2/sampled3GB; all stages use owned-process supervision, fixed individual caps and08:45October21Vancouver cutoff. The prior5400second pilot/timings/QA are retained, not reset. Every scientific fit starts fresh, with no timing-weight transfer.

[Full per-seed metrics, histories/selected epochs/alphas and receipts](summary.json). New output retains model/checkpoint, selected-epoch prediction reload checks, development prediction arrays and split IDs for each completed fit. The new wrapper isolates numba caches. Frozen fitting code, data/splits/recipes/order and full numerical versions are preserved. The new manifest documents an exactcertifi-only requirements-lock change with both archived/current hashes; numerical packages/source remain unchanged and fitting is offline.

Wafer is imbalanced (97/1000minority in suppliedTRAIN), so balanced accuracy and per-class recall matter. ECG200development has only20rows, giving coarse, unstable estimates. These are row-disjoint development partitions; subject/machine independence and near-duplicate absence are not established. Only exact cross-split feature duplicates were audited. Three tasks/three seeds do not establish broad superiority or SOTA. All historical FordA/weather finals and human/YOLO materials remain unchanged.

## Per-seed selection

| Dataset | Method | Seed | Balanced accuracy | Accuracy | Selected epoch / alpha | Worker seconds |
|---|---|---:|---:|---:|---:|---:|
| FordB | M | 401 | 88.2551% | 88.3242% | 49 | 142.209 |

No final inference, new grid, recipe changes, publication or submission follows automatically. Astra cached outcome audit is recorded separately after completion.
