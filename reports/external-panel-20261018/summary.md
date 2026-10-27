# External reference panel preflight — October 18, 2026

**Pilot stopped at its resource gate before any of the27 scientific development fits.** All nine timing preflights completed normally. The conservative full-panel projection is104.96minutes, exceeding85.53minutes remaining in the immutable90-minute pilot ceiling. Every individual fit passes its own ceiling. This is a feasibility-budget stop, not a measured model-performance result. No development accuracy was computed by these preflights.

| Dataset | Recipe | Conservative minutes per fit | Individual ceiling minutes |
| --- | --- | ---: | ---: |
| FordB | M | 5.88 | 10 |
| FordB | MiniRocket | 0.70 | 10 |
| FordB | FCN | 16.32 | 20 |
| Wafer | M | 2.78 | 10 |
| Wafer | MiniRocket | 0.59 | 10 |
| Wafer | FCN | 4.01 | 20 |
| ECG200 | M | 1.73 | 10 |
| ECG200 | MiniRocket | 0.60 | 10 |
| ECG200 | FCN | 1.89 | 20 |

The aggregate projection includes three seeds per recipe/task plus90seconds reporting/QA reserve. Neural estimates use2×the timing-based projection+90seconds; MiniRocket uses2×the measured entire-fitting-partition solve+30seconds. These safety estimates are not observed full-fit durations. Do not quietly relax the gate or change the recipes to fit the old cap. A separately approved two-hour main batch could reuse these checks with a new immutable budget; no such batch has started.

Training-only audit: FordB3636rows/500values, fitting/development2908/728; Wafer1000/152,800/200; ECG200100/96,80/20. All prescribed split seeds/class allocations match; no exact float32 feature duplicate crosses a development boundary. FordBTRAIN has no exact feature match to the retained FordATRAIN. These checks do not establish independent subjects/machines or exclude near duplicates. Downloaded WaferTRAIN has97/1000minority rows(9.7%), differing from the website’s10.7% summary; actual archived values are preserved unchanged.

Official public archives are checksummed. Only named TRAIN members were extracted/read; all new TEST values remain archived/unread. Existing FordATEST, VisDrone test-dev and weather finals remain closed. No normalization, resampling, substitution, model selection on timing accuracy, paid compute or new final scoring occurred.

Synthetic real-process E2E passed for lengths96/152/500, M/FCN/MiniRocket, sorted binary labels, disjoint deterministic splits, same-seed predictions, save/reload, forbiddenTEST and overwrite refusal. A development-feature mutation leaves MiniRocket’s TRAIN-fitted transform/scaler/ridge state unchanged. Neural checkpoints are compared against their actual pre-serialization selected-epoch probabilities and CE history. Interrupted scientific fits, if later launched, preserve partial checkpoints but do not promise resume.

Evidence: [Gate](feasibility-gate.json) · [Verification](verification.json). Detailed timing/source receipts remain in `outputs/external-panel-20261018`; synthetic receipts in `outputs/external-panel-qa*-20261018`. Initial synthetic guard failures are retained and charged, not overwritten.
