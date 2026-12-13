# FordB reserved final — protocol (frozen November 21, 2026, before TEST is extracted)

Independent review: approved with changes, all applied below.

The owner authorized one use of the reserved FordB TEST set on November 21, 2026. This protocol is written and reviewed before any TEST byte is extracted from the archive.

## Question

How does one saved FordB classifier, selected on TRAIN-only development data, perform on the official FordB TEST set? FordB's TRAIN series were recorded under typical operating conditions and its TEST series under noisier conditions ([dataset description](https://www.timeseriesclassification.com/description.php?Dataset=FordB)).

FordB is used rather than Wafer or ECG200 because it has the largest development split (728 rows), the clearest development winner, and a documented train/test condition shift. Wafer's development scores are near ceiling and ECG200's development split has only 20 rows. Wafer and ECG200 stay reserved.

## Selection (fixed from the October 20 development panel only)

Source: [external panel summary](../../reports/external-panel-main-recovered-20261020/summary.md), 3 methods × 3 seeds on FordB TRAIN-only fitting/development splits.

- **Method:** highest mean development balanced accuracy on FordB → **MiniRocket** (95.91%; FCN 91.80%, M 89.81%).
- **Seed:** the median-scoring seed of that method, so the single fit is neither the luckiest nor the unluckiest → **seed 401** (95.86%; seeds 402 and 403 scored 95.32% and 96.55%).
- **Training rows:** this fit used the 2,908-row fitting split of TRAIN, not all 3,636 rows. It is scored as saved, without a full-TRAIN refit.
- **Artifact:** `outputs/external-panel-main-continuation-20261020/fits/401-FordB-MiniRocket/fit/model.joblib`, SHA-256 `6d68cccdc6e09c97091a849de92c2325d5bb52b67df2b89f14cc719358a7b1fc`. No refit; the final records zero fitted rows.

No other model, seed or dataset is scored. Wafer and ECG200 TEST stay reserved.

## Data preparation

- Archive `data/external-panel-20261018/FordB.zip`, SHA-256 `a73810d108de24bae741de3b67a5f73286f9913da47d3dfbf73ce55b9386fff8`.
- TEST is materialized from member `FordB_TEST.txt` with the same conversion that produced the fitted TRAIN file: parse with `numpy.loadtxt` and write tab-separated with `%.18e`. Applied to `FordB_TRAIN.txt`, this conversion reproduces the registered TRAIN file byte for byte (SHA-256 `365aa641…da0c`).
- Materialization parses TEST, and `register` hashes it. Before the ledger claim, the only checks are that TEST has 501 columns and that its labels lie in {-1, 1}, so a format error cannot surface after the claim. No TEST statistics, class counts or values are inspected or printed before `final` writes its result.

## Procedure

Run in the rebuilt `.venv-minirocket`, whose 15 numerical package versions match the fit record exactly, with sealedbench 0.3.0:

1. `sealedbench register` FordB TRAIN and TEST.
2. `sealedbench freeze-panel` with the artifact digest above. It must reproduce the recorded development predictions exactly, or the run stops before TEST is claimed.
3. `sealedbench final` once against the fixed ledger `outputs/sealed-ledger-reserved/`. The claim precedes any scoring or label use. A repeat is refused within that ledger; this protocol forbids any other ledger path for FordB.

Known enforcement limits: `final` trusts the unsigned freeze receipt rather than replaying development predictions again, the Python version is compared with the freeze, not the original fit (the fit record has none), and the ledger refuses repeats only within its own directory. The freeze and final run back to back in one session to keep these gaps narrow.

## Reporting

Report accuracy with its Wilson 95% interval, balanced accuracy, per-class recall and the confusion counts, next to the seed-401 development result. Describe any development-to-TEST gap without attributing it to one cause: it mixes the condition shift with selection optimism (best of three methods on the same 728 development rows) and the smaller fitting set. A failure after the claim is reported as a failure; TEST is not rescored. No significance claim is made against other methods, because only one model is scored.
