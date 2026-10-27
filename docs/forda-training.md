# Bounded FordA training

The October 9 one-epoch pilot remains intact. The full run starts fresh because that pilot did not save the dropout generator state needed for the verified continuation path.

The model is built from the hash-checked pinned notebook: four Transformer blocks, head size 256, four heads, feed-forward dimension 4, MLP 128, encoder dropout 0.25, MLP dropout 0.4, Adam 0.0001. The resource-adapted recipe uses batch 8 instead of the notebook's 64, a stratified official-TRAIN-only 2880/721 train/development split, and deterministic per-epoch shuffling with seed 401+epoch. Eager TensorFlow execution is an additional runtime adaptation for reliable continuation; the earlier graph-mode timing projection is not verified for this execution mode. These are disclosed adaptations, not an identical notebook reproduction. At most 150 epochs, with early stopping after ten development-loss non-improvements and the lowest-development-cross-entropy checkpoint selected.

```sh
.venv/bin/python -B scripts/run_forda.py --output outputs/forda-full-20261014 --epochs 150 --seconds 43200 --deadline 2026-10-15T08:45:00-07:00
```

Use the same command with `--resume` to continue a committed checkpoint before its original absolute deadline and within its cumulative duration cap. A new future training window needs a separately reviewed continuation plan; the current command deliberately cannot silently extend its deadline or budget. Do not reuse an output directory for a fresh run.

The worker uses local CPU, two numerical threads, and no dataset downloads. The independent supervisor samples process-tree RSS against 3 GB and bounds total wall time, including import, validation and saving. It requests graceful saving before forced termination; the absolute deadline reserves 20 seconds for termination. Sampling can briefly miss a transient memory peak.

Whole-model `.keras` archives and explicit model/Adam variable arrays are saved in immutable generations every 32 updates, on a requested stop, and at epoch boundaries. The atomic `state.json` pointer identifies a matching checksummed generation. The current and best generations are retained; superseded generations created by this run are pruned after the pointer commits. Abrupt termination rolls back unsaved work to the last committed generation. Epoch offset, weighted loss sum, shuffle rule, history, best selection and patience survive a restart. Validation interrupted after the last training batch restarts without replaying those updates.

All 13 attention/encoder/MLP dropout generator states are explicitly tracked. Keras archives omit those generator variables, and training directly through a deserialized model showed restart discrepancies in bounded checks. Reconstruction alone did not eliminate the intermittent discrepancy. The verified continuation path uses eager TensorFlow training and reconstructs the training architecture from the pinned source, then assigns the complete saved model and Adam variables before training. Structural seed paths, shapes and dtypes must match. The sidecar variables and `.keras` archive are both checksummed, and the archive is independently reloaded when verifying the selected checkpoint.

Recovery acceptance compares uninterrupted and separate-process resumed real Transformer training, mid-epoch and at an epoch boundary, with exact integer generator states and float32 tolerance (`rtol=1e-5`, `atol=1e-6`) for numerical state, development predictions and losses. This is a bounded continuation check, not a promise of bit-identical floating-point behavior on other hardware or versions.

```sh
.venv/bin/python -B tests/e2e_forda_resume.py
```

The test leaves `outputs/forda-resume-qa-*/e2e-receipt.json`, checkpoints, histories and predictions. Only a receipt marked passed confirms acceptance. QA uses 24 training and 16 development examples for two epochs and never scores official TEST.

Full-run evidence includes `config.json`, `seed-layout.json`, `state.json`, `worker.log`, `control.json`, `result.json`, `development-predictions.npz`, and a `selection-freeze.json` only after complete training. Partial work remains incomplete. Official TEST is never read by this training command; final evaluation follows frozen selection separately.
