# Frozen FordA final assessment

The development family has completed; official TEST is still reserved pending the frozen final assessment. This protocol closes development before final scoring. It is separate from the completed weather assessment and does not reopen YOLO test-dev.

## Checkpoints and candidate

After the M/P/A/AP queue ends, include each arm's minimum-development-cross-entropy checkpoint and the preserved original negative baseline's selected epoch-15 checkpoint. Include the class-0 TRAIN-majority reference without a model call. Exclude the intentionally partial pooling-only diagnostic; M is the cleaner functional reference.

An arm stopped by a fixed resource cap may contribute its best checkpoint only when a complete development epoch, history and checkpoint hashes verify; mark its training status partial. An unstarted or invalid arm remains missing, with no replacement or invented score. Contrasts requiring missing arms are omitted. Candidate selection uses minimum development CE among eligible study arms, exact ties in fixed order M/P/A/AP. The historical original baseline is outside candidate selection. A model that scores better on TEST does not become a replacement candidate.

Do not refit on TRAIN+development. Inputs retain original row order and numerical values as float32 (500,1), with labels -1→0 and +1→1. Batch 8, inference `training=False`, argmax with ties to class0. The immutable manifest precedes TEST access and binds expected data hash, checkpoint and variable-sidecar bytes, training evidence, study plan, source/runtime, candidate, metrics and limits.

## One pass, durable caches

The real-model synthetic E2E passed in 94.31s with peak sampled process-tree RSS 558MB and no resource stop: [retained verification](../../reports/forda-final-e2e-20261015.json). It covers serialized models, integrity checks, known metrics, a different final winner retaining the development candidate, ambiguous/duplicate pass refusal, cache-only export recovery, accounted pending-only continuation, detached trainer refusal and between-pass SIGTERM. It used synthetic data only. Production freeze/evaluation still follows the completed study's interpretation and actual-checkpoint synthetic preflight.

Planned commands from the project root, only with the heavy-compute slot idle and a fresh assessment output:

```sh
.venv/bin/python -B tests/e2e_forda_final.py
.venv/bin/python -B scripts/score_forda_final.py freeze --study outputs/forda-study-20261015 --output outputs/forda-final-20261015
.venv/bin/python -B scripts/score_forda_final.py preflight --assessment outputs/forda-final-20261015
.venv/bin/python -B scripts/score_forda_final.py evaluate --assessment outputs/forda-final-20261015
```

Preflight loads every real frozen archive on synthetic signals without reading TEST. The final evaluator requires that successful preflight and unchanged source/runtime/checkpoint/data hashes. It holds the study and pooling compute locks, consumes a durable project-wide final claim, and commits a per-model started marker before launching each sequential supervised worker. Each worker atomically saves full-precision probabilities, original row IDs, labels and a hashed cache receipt before metric/report export. Two numerical CPU threads, sampled 3 GB worker-tree RSS, at most 300 seconds per final model and 900 aggregate supervised seconds. Failed queues or uncertain cleanup block readiness; receipt-owned supervisor/worker identities must have exited. The registered model-builder hash and runtime versions must match training, rather than merely being frozen anew at assessment time. Never run another trainer/inference process alongside it.

A failed Markdown/JSON export permits cache-only recovery:

```sh
.venv/bin/python -B scripts/score_forda_final.py report --assessment outputs/forda-final-20261015
```

A started pass with no complete verified cache is ambiguous and must never be rerun. Preserve the failure and report partial evidence. Explicit `--continue-pending` is restricted to the same manifest and provably never-started models after inspection; it is not an automatic recovery command. Every started cached pass also needs a complete process-time receipt before further inference; a missing accounting receipt permits cache reporting but blocks continuation until inspected. Do not delete the claim or started markers. Exactly-once execution cannot be guaranteed across a crash between inference and durable output, so ambiguous work remains partial.

## Metrics and interpretation

Primary accuracy is correct / 1,320 with a 95% Wilson interval. Secondary outputs are clipped cross entropy (probabilities clipped to [1e-7,1]), per-class recall and confusion matrix (rows true / columns predicted). Report AP−P, AP−A and AP−M accuracy differences in percentage points, plus paired disagreement counts, whether positive, neutral or negative. Intervals condition on a fixed trained model and independent test rows; they do not measure training-seed variability. This single-seed study does not support architecture-level significance or general superiority claims.

Final results are for reporting. Preserve the development-selected candidate and all outcomes; no tuning or additional seed selection may follow TEST exposure. Additional seeds were optional before exposure, not necessary for an honest review-ready submission with the stated limitations. Human review, publication and submission remain separate unperformed actions.
