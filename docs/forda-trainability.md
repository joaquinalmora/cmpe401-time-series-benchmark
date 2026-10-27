# Phase2 AP trainability diagnostic

Question: can the existing AP architecture fit one fixed32-example training subset under a small optimizer/regularization change? The immutable implementation recipe was saved before each cell's first update; the gate and four-cell design come from the [phase2 research program](../../RESEARCH-PHASE2-2026-10-15.md). This is a trainability diagnostic, not a generalization or SOTA score.

Use16 examples from each class, sampled only from the canonical2,880-row TRAIN partition with NumPy seed1401. Development rows and official TEST are not loaded or scored. Preserve raw float32(500,1) values. All four fresh AP models share identical initial trainable tensors, seed401 and the same deterministic minibatch shuffles (`2401+cycle`), batch8. Width32 feature normalization and fixed positions remain unchanged.

| Cell | Adam learning rate | Dropout |
|---|---:|---|
| 1 | 0.0001 | Original: attention/encoder0.1, head0.4 |
| 2 | 0.0001 | All Dropout and attention-probability dropout disabled |
| 3 | 0.001 | Original |
| 4 | 0.001 | All disabled |

The dropout-off model clones the original configuration and assigns every corresponding initial trainable tensor. Actual effective rates and identical initialization hashes are retained. Each condition has at most1,000 optimizer updates. Full-subset inference-mode training accuracy/CE are checked at update0, every25 and the end. A condition passes the diagnostic at≥95% accuracy (at least31/32), stopping at the first scheduled passing check. Identical selection gates apply to all four cells. A failure means this bounded recipe did not fit the subset; it does not prove attention cannot learn.

Production command:

```sh
.venv/bin/python -B scripts/run_forda_trainability.py --output outputs/forda-trainability-20261015
```

The recorded output already exists: never overwrite or rerun it. A fresh reproduction uses a new output identity with a verified remaining batch budget. This stage has a900-second cap, within≤30-minute sessions and the shared14,400-second phase2 budget. CPU2, GPU disabled, sampled3GB process-tree RSS; one heavy job at a time. The supervisor records PID/create-time, progress, return status, elapsed time and memory. The shared compute lock and conservative active-stage marker block concurrent or unaudited continuation. QA/verification model work is charged too; the counter never resets per heartbeat/day.

The worker can stop cooperatively and save its current Keras model, optimizer, predictions and update history; this diagnostic does **not** advertise exact stochastic resume. Existing output identities are refused. Unexpected failures/resource stops preserve evidence and stop; no silent restart or cap increase. Idle-sleep prevention is tied to the owned stage supervisor.

The real E2E passed all four two-update cells, source/shared-subset checks, actual weight changes, dropout switching, serialization/reload agreement, compute-lock refusal, overwrite refusal and ledger accounting. QA took8.08s, peak719MB: [receipt](../outputs/forda-trainability-qa-20261015T234351206366Z/e2e-receipt.json). Independent checks confirm16/16 labels, all32 IDs within TRAIN and disjoint from development. Original phase1 models/results and used final claims stay untouched. Exact source snapshots are retained for historical inspection.

After completion, compare all curves and pass/fail outcomes. A passing condition can justify a separately frozen full development comparison only after checking its resource projection and scientific purpose. It cannot justify promoting a model using old final scores. Convolutional/random-kernel baselines remain planned independent references.
