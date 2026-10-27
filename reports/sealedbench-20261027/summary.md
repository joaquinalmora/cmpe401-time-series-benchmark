# sealedbench: verified engineering stage, October 27, 2026

**Outcome:** a new, self-contained evaluation harness ([README](../../sealedbench/README.md)) that turns this project's leakage rules into enforced steps. **No TEST set was scored.** No historical runner, protocol, data file or result changed. This is engineering, not a new experimental result.

## Verification

| Check | Result |
| --- | --- |
| Process E2E, `outputs/sealedbench-QA-20261027` | 10/10 groups passed ([receipt](process-QA.json)) |
| Refusal reasons | Each refusal failed for its intended reason: four TEST/network access routes reported `SEALED:`, plus repeat final, final after a crash, pre-closed set, edited record, all-failed development, changed TRAIN and overwrite. |
| Packaging | The wheel built offline from a source copy and installed into a fresh Python 3.12 virtual environment without NumPy. `sealedbench --help` ran from the console script there. Data commands need NumPy, which the wheel declares as a dependency. |
| Data identity | The FordA TRAIN/TEST hashes match `reports/data-audit.json`. |

Source hashes are in [source-sha256.txt](source-sha256.txt).

## FordA demonstration (TRAIN only)

The ledger closure was recorded **before** registration: FordA TEST was scored once on October 15 ([final report](../forda-final-2026-10-15.md)). The development run then scored three built-in references on a seeded TRAIN-only split (2,880 train / 721 development, 370/351 by class):

| Candidate | Development accuracy | Balanced accuracy | Fit + predict | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| majority | 51.32% | 50.00% | <0.01 s | 173 MB |
| 1-NN, z-normalized | 66.57% | 66.43% | 0.03 s | 216 MB |
| ridge, α=10 | 50.35% | 50.20% | 0.01 s | 186 MB |

`freeze` selected 1-NN by the declared rule. `final` then refused before creating any output: "TEST set already closed". [Development record](forda-development.json), [freeze](forda-freeze.json), [ledger closure](forda-ledger-closure.json), [refusal](forda-final-refusal.log).

These are descriptive development numbers for simple references. They are not comparable to the historical study's development split (a different seeded split procedure) and are not a FordA result. The majority figure equals the historical majority reference only because the class counts are the same.

## Limits

- An exact copy of TEST made before development is undetectable, and the development receipt is a checksum, not a signature.
- The built-ins are deliberately simple; MiniRocket/FCN can be plugged in as file candidates but were not run here.
- FordB/Wafer/ECG200 TEST files stay inside their archives and were not registered or opened.
