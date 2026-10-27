# FordA M/P/A/AP training and recovery

This is a new development study; neither the original negative baseline nor the partial pooling ablation is replaced. The [architecture specification](forda-attention-study.md) and [resource pilots](forda-study-pilots.md) define the four arms. Official TEST remains reserved. Pilot checkpoints never initialize these runs.

## Frozen training and selection

The family uses fresh seed 401, batch 8, Adam 0.0001, eager execution, at most 50 epochs and patience 10 on development cross entropy. Strictly lower cross entropy replaces the selected checkpoint; a tie retains the earlier epoch. Each epoch shuffles the 2,880 official-TRAIN training row IDs with `default_rng(401 + epoch)`. The same 721 disjoint TRAIN-derived development rows are used throughout. Targets map original +1 to class 1, and inputs retain the supplied per-sequence numerical values as float32 (500,1); no new scaling is fit.

A source-bound plan freezes these settings before main training, with arm caps M 600, P 2,400, A 5,700 and AP 5,700 seconds; four aggregate hours including coordinator elapsed time. These caps derive from measured cost, not pilot accuracy. The common epoch ceiling is equal; differing hard resource caps reflect measured architecture costs. Early stopping, a resource-limited partial run and reaching 50 epochs have different meanings and must be reported separately. Compare equal-epoch curves as well as development-selected checkpoints. This first seed is exploratory; it cannot establish across-seed significance.

`run_forda_study_queue.py` runs M, P, A, AP sequentially and resumes only normally ended `session_window` pauses. Each session is at most 30 minutes with two numerical CPU threads, no GPU, and sampled 3 GB worker-tree RSS. The coordinator refuses near-cap launches and allows time to save and terminate. The worker starts cooperative shutdown 25 seconds before its session boundary; the supervisor also reserves time for termination. Memory/time limits are sampled operational controls, not instantaneous OS allocation or real-time guarantees.

Main invocation, after a frozen plan has been prepared and the single compute slot verified free:

```sh
.venv/bin/python -B scripts/run_forda_study_queue.py --plan outputs/forda-study-20261015/plan.json
```

The plan binds executable source hashes and pilot evidence. Historical output paths must not be overwritten. Reproducing elsewhere requires a new plan and output identity with the same declared recipe, current source/data hashes and explicit cost limits; it does not reuse the historical frozen plan's machine paths or hashes.

## Checkpoints and interruption

Generation-based Keras archives and explicit model/Adam/dropout-variable arrays are hashed before the atomic state pointer commits. Only superseded generations owned by this run are pruned, preserving latest and development-best. Restoration reconstructs the fixed builder and checks every array's shape, cursor, iteration, best state, patience and source/data/runtime bindings. The selected archive is independently reloaded before development predictions and selection freeze are exported. Completion is committed only after those artifacts exist.

To stop a running queue, send SIGTERM only to its receipt-verified PID/create time. The coordinator forwards termination, verifies the supervisor and separately sessioned worker have exited, and records a clean pause or failure. Forced/uncertain cleanup is a failure requiring inspection, never an automatic continuation. Resource stops, missing/corrupt checkpoints, unexpected errors and stalled progress must preserve evidence and stop the queue.

A clean user-interrupted worker requires explicit `--resume --resume-interrupted` after inspection; ordinary auto-resume accepts only normal session-window pauses. If training is finished but prediction/freeze export failed, `--resume --finalize-only` retries finalization without optimizer updates. Neither flag changes the immutable run budget or source. A queue that is itself cleanly paused may use `--resume`, but interrupted arm evidence still requires the explicit inspected recovery above. No silent restart of failed long runs is permitted.

## Verification evidence

Real-process mid-epoch and epoch-boundary checks passed for all arms; the final runner AP rerun also passed after recovery changes: [receipt](../outputs/forda-study-resume-qa-20261015T201339523661Z/e2e-receipt.json). Integer stochastic state matches exactly; float32 weights, Adam and development predictions match within rtol 1e-5 / atol 1e-6. [Recovery E2E](../outputs/forda-study-recovery-qa-20261015T200914971872Z/e2e-receipt.json) covers bounded termination, failed final export, explicit interrupted continuation, checkpoint preservation and owned-worker exit. [Queue E2E](../outputs/forda-study-queue-qa-20261015T201312388365Z/e2e-receipt.json) covers sequencing, normal window continuation, failures, duplicate lock, detached-worker cleanup, near-cap refusal and changed-plan rejection. These are real subprocess/model checks with saved artifacts, not official task performance.

The current FordA data protocol has a historical canonical output path; fresh-clone recreation and that portability limitation are disclosed in the README. Full clean-clone retraining has not been claimed. This runner never reads official TEST; final assessment requires a separate frozen evaluator after the family ends.

## Cached-only study analysis

After the queue has ended, independently verify complete receipts, selected checkpoint hashes, shared development rows and labels, probabilities, cross entropy, accuracy and balanced accuracy, then export learning curves:

```sh
.venv/bin/python -B scripts/analyze_forda_study.py --study outputs/forda-study-20261015 --output outputs/forda-study-analysis-20261015
```

This makes no model call and never reads official TEST. It refuses a live queue, changed identities, corrupt checkpoints and existing analysis output. Partial arms retain completed-epoch curves and stopping evidence but exclude stale final-prediction exports. [Cached-analysis E2E receipt](../outputs/forda-study-analysis-qa-20261015T201950528654Z/e2e-receipt.json) verifies known metrics, selection/hash checks, invalid probabilities, row mismatch, overwrite refusal and partial handling.
