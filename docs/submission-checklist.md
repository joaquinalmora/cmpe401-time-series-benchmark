# Time-series assignment readiness

In the shared course workspace, use the [submission to-do](../../HANDOFF.md#submission-to-do) for open actions, owners and deadlines. This checklist records the evidence for this project.

The brief requires both supplied examples, at least three meaningful changes to one, a benchmark summary and reflection. Lecture recap page 12 requires a complete documented GitHub repository with source, trained models **or reproduction instructions**, experimental results and a comprehensive README. A separate paper/video requirement was not found for these two instructor-defined projects. Both are required, worth 30% combined and due December 13.

| Requirement | Evidence | State |
|---|---|---|
| Train supplied Transformer example | [Adapted FordA reproduction](../reports/forda-full-2026-10-14.md): 25 epochs, selected15; majority-only outcome preserved, source/recipe departures disclosed | Complete, negative outcome |
| Train supplied LSTM example | [Raw weather reproduction](../reports/weather-experiments-20261003T034110177251Z.md): 6 epochs, selected1, original data/window recipe plus bounded-loop adaptation | Complete |
| Three meaningful changes to one model | Weather C1 context72, C2 units64, C3 learning rate0.0003, individually against B0 with common targets | Complete, all outcomes retained |
| Quantitative benchmark and observations | [Results and figures](../reports/results.md), [weather final comparison](../reports/final-weather-and-forda-pilot-2026-10-09.md) | Phase1 complete |
| Model clarity/modification reflection | [Benchmark/reflection](../reports/benchmark-reflection-2026-10-15.md) | Draft supported by measured results; final FordA discussion added; human review remains |
| Additional depth | Supplied-code information bottleneck diagnosis, partial pooling control and new [M/P/A/AP family](forda-attention-study.md) | Diagnosis/control and family complete |
| Frozen final assessment | [Protocol and exactly-once cache design](forda-final-assessment.md) | Complete; frozen final assessment and cached verification passed |
| Source, setup and use | [README](../README.md), pinned notebooks/provenance, dependency lock, data setup, [bounded study recovery](forda-study-training.md) | Prepared; local artifact/readiness checks complete; full clean-clone retraining unverified |
| Trained models OR reproduction instructions | Reproduction instructions selected; weights/data/large outputs remain local and ignored | Prepared; fixed protocol path supplied by the verified no-overwrite installer |
| Shareable result figures | Byte-identical weather figures under `reports/figures`, [copy hashes](../reports/weather-figure-copies-20261015.json); completed FordA study/final curves | Weather and FordA figures prepared |

The partial pooling ablation is intentionally paused; it must not resume automatically or be represented as completed attention learning. M/P/A/AP comparisons are single-seed exploratory evidence, with M not capacity matched and no complete factorial claim. Raw weather validation exposes most cleaned final dates; the existing caveat and all completed weather results remain intact.

Remaining technical steps:

- [x] Complete all study arms and verify receipts, stopping reasons, histories and predictions.
- [x] Interpret paired controls, retain negative outcomes and freeze before TEST.
- [x] Pass synthetic E2E/actual-checkpoint preflight and complete the one official TEST assessment with all trainers idle.
- [x] Save final outcomes, conditional uncertainty, paired counts, figures and artifact verification without retuning.
- [x] Complete and independently verify three-seed M/MiniRocket/FCN references and the single AP learning-rate follow-up; retain negative results and optimization/seed limitations. [Comparison](../reports/forda-references-20261015/summary.md) · [AP follow-up](../reports/forda-ap-lr-20261015/summary.md).
- [x] Complete the frozen2025weather transfer assessment:8,581targets, C1−ridgeMAE−0.04965°C with14-day95%intervalcrossingzero. [Results](../reports/weather-transfer-2025-20261015/summary.md) · [Interpretation](../reports/weather-transfer-2025-20261015/interpretation.md).

- [x] Complete and independently audit the27-fit externalTRAIN-only development panel, including task-specific cost/accuracy tradeoffs, allseed results and closedTEST status. [Interpretation](../reports/external-panel-main-recovered-20261020/interpretation.md).

Phase2 improves the evidence; it does not establish SOTA. The official FordA TEST and historicalweatherfinals stay closed.

Remaining human steps:

- [ ] Review conclusions/reflection/authorship and the explicit single-seed, reproduction and evaluation limitations.
- [ ] Review the files for grading, package the selected local changes in the course repository and verify grader access.
- [ ] Submit both instructor-defined projects through the course's GitHub/Canvas workflow by December13 and verify links.

No full clean-clone retraining has been claimed. Local `outputs/` links are inspection evidence on this machine, not uploaded assets. Source/report files remain uncommitted; no GitHub publication or Canvas submission has occurred.

October 23 local preparation: [interpretation/attribution and actual export review](packaging-review-20261023.md) completed without new fits. The hash-listed sibling-layout ZIP and omitted-link classifications are a local review candidate; publication/submission and full clean-clone retraining are not claimed.

Current portability evidence: [isolated-source verification](../reports/isolated-source-20261023/summary.md) passed synthetic/CLI/config/report checks. Subsequent [fresh main-environment installation and source acceptance](../reports/fresh-main-environments-20261023/summary.md) passed; full scientific retraining is unverified. No additional Terminal action is pending.


October27 portability improvement: the [canonical-protocol installer](protocol-install.md) replaces manual copying with retained-hash/metadata verification, exclusive destination creation and a check-only mode. Synthetic boundary checks and relocated actual-byte installation passed without numerical/model dependencies. This adds setup reliability, not new training/final evidence.
