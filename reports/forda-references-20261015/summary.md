# FordA temporal references — October 15, 2026

All predeclared seeds are complete.

| Recipe | Seed | Status | Correct / 721 | Accuracy | Supervised seconds | Peak GB | Selected epoch / alpha |
|---|---:|---|---:|---:|---:|---:|---|
| M | 401 | complete | 628 | 87.101% | 181.96 | 0.498 | 50 |
| M | 402 | complete | 628 | 87.101% | 149.26 | 0.545 | 50 |
| M | 403 | complete | 635 | 88.072% | 152.56 | 0.558 | 50 |
| MiniRocket | 401 | complete | 671 | 93.065% | 6.44 | 1.334 | 1000.0 |
| MiniRocket | 402 | complete | 672 | 93.204% | 6.53 | 1.339 | 1000.0 |
| MiniRocket | 403 | complete | 671 | 93.065% | 5.74 | 1.562 | 1000.0 |
| FCN | 401 | complete | 696 | 96.533% | 429.52 | 0.614 | 91 |
| FCN | 402 | complete | 655 | 90.846% | 249.21 | 0.616 | 38 |
| FCN | 403 | complete | 689 | 95.562% | 428.26 | 0.634 | 98 |

Three-seed median development accuracy: M 87.101%, MiniRocket 93.065%, FCN 95.562%. FCN ranges from 90.846% to 96.533%; seeds 401/403 reached the 100-epoch ceiling with selected epochs 91/98, while seed 402 stopped at 58 with selected epoch 38. This is meaningful recipe sensitivity, not uniform convergence. All methods use the same canonical TRAIN-derived 2,880/721 split; official FordA TEST stays closed.

![Accuracy and recorded compute](reference-comparison.png)

MiniRocket uses 9,996 PPV features from a TRAIN-fitted seeded convolutional transform, then TRAIN-fitted scaling and ridge classification. Alpha 1,000 was selected at the upper endpoint of the declared grid for all three seeds; that fact is retained without expanding this completed search. Analytic leave-one-out selects ridge regularization conditional on the TRAIN-fitted feature map/scaler, not by refitting the entire pipeline. Development rows and labels never enter those fits. Margins are not probabilities, so no arbitrary sigmoid cross entropy is reported.

The observed full MiniRocket jobs took 5.74–6.53 seconds with an existing compilation cache, including process setup, fitting, development prediction, export and reload checks. The initial two-process synthetic QA took 15.46 seconds overall; its first subprocess took 11.00 seconds, including a 6.23-second transform-fitting interval with any JIT work. Those measurements do not isolate compilation alone. Dependency download/install cost is separate. Historical M401 took 181.96 seconds. These are recorded complete-recipe costs on this Mac, with warm MiniRocket compilation, not hardware-independent algorithm benchmarks. Memory is a tradeoff: MiniRocket peaked at 1.33–1.56 GB versus historical M at approximately 0.50 GB.

The M replications preserve its original model, batch 8, Adam 1e-4, max 50 epochs, patience 10 and seed+epoch shuffle. FCN uses three Conv1D 64/kernel 3 + BatchNorm + ReLU blocks, time pooling and softmax, batch 32/Adam 1e-3, max 100 epochs, halved LR after 10 non-improvements and stopping after 20. These compare complete declared recipes rather than isolating architecture with optimization held fixed. Fresh initializations are used; no pilot weights transfer.

Both model families passed a real uninterrupted-versus-cross-process-resume E2E, including BatchNorm/Adam/dropout, mid-epoch cursor, reduced LR and nonzero stopping counters. FCN feasibility used five warmups plus 32 timed real updates, checkpoint reload and 721-row forwarding without accuracy selection; the conservative projection passed its 1,200 second gate. Every production run is supervised under CPU 2/sampled 3 GB and the shared/family budgets. No failed or partial fit may be silently restarted.

Three seeds describe initialization/transform sensitivity on this one exposed development split, not sampling uncertainty, independent confirmation or SOTA. Model selection and historical development exposure limit generalization claims. Paired correctness counts, per-class recalls/confusions, all completed learning histories and partial statuses are retained in results.json. The prespecified practical gate compares three-seed medians: at least three median accuracy points above M or within one point at five-times lower recorded complete-recipe cost; it is descriptive, not significance.

Prespecified three-seed gates: {"MiniRocket": {"median_accuracy_delta": 0.0596393897364772, "observed_complete_recipe_speed_ratio": 23.689077575171357, "practical_development_gate_passed": true}, "FCN": {"median_accuracy_delta": 0.08460471567267691, "observed_complete_recipe_speed_ratio": 0.3562258013489908, "practical_development_gate_passed": true}}

[MiniRocket protocol](../../docs/forda-minirocket.md) · [M/FCN protocol](../../docs/forda-reference-training.md) · [Runtime lock/provenance](../minirocket-environment-20261015.json) · [Cached verification](verification.json) · [All results and histories](results.json). Recreate this report without model work with `.venv/bin/python -B scripts/report_forda_references.py`.
