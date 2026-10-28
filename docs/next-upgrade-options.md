# Next upgrade options (recorded October 27, 2026)

These are candidate next steps to make this project stronger as a portfolio piece. **None is approved yet.** Each research option needs a short reviewed protocol before it runs. The video project stays the first priority.

## Where it stands

FordA's best test result is 86.1% (MLP). Strong published methods (ROCKET family, InceptionTime, HIVE-COTE) reach roughly the mid-90s; that figure is approximate, from memory, so verify it before quoting. The gap is mostly method strength, but **FordA TEST, the historical weather finals and 2025 are already used**. New claims must come from data not yet touched:

- FordB, Wafer and ECG200 TEST (reserved, unopened)
- 2026 weather (collected after the models were frozen)
- the rest of the UCR archive (about 128 datasets)

## Options

| # | Option | Why it is worth doing | Cost | Prerequisites |
| --- | --- | --- | --- | --- |
| 1 | **Reserved final:** one-shot `sealedbench` final on FordB, Wafer and ECG200 TEST for the already-frozen 27-fit panel selection | Finishes the external panel with real held-out numbers | Minutes of CPU | Freeze the panel's selection in sealedbench; the ledger claim precedes reading TEST |
| 2 | **UCR reproducibility study:** MiniRocket and simple baselines across many UCR datasets through `sealedbench`, compared with published numbers | Shows ML rigour ("reproduced published results across N datasets under an enforced protocol") and the tool working at scale | A few CPU hours | Download the public UCR archive; pre-declare datasets, models and tolerance before any test |
| 3 | **2026 weather test:** prospective evaluation of the frozen forecasters | "Evaluated on data that did not exist when the model was frozen" | Small | Check that the Jena station has published 2026 data; reuse the frozen preprocessing |
| 4 | **Engineering polish:** GitHub Actions CI for the tests, and publishing `sealedbench` as a package | Signals engineering quality; makes the harness a standalone tool | Free | Repo stays private until the owner decides otherwise |

Recommended order: 1 → 2 → 3 (if data exists) → 4. Paid compute is not needed for any of these.
