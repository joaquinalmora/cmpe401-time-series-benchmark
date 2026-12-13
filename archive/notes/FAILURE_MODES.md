# Setup and smoke-check failure modes

Written before implementation, September 25, 2026.

- Dependency/backend import fails on Apple Silicon; report the actual failure rather than assuming GPU support.
- Downloads are truncated, unexpectedly large, unavailable, or use an unsafe archive path. Bound sizes, hash retained files, check expected archive member, and do not extract arbitrary paths.
- FordA has unexpected shapes, labels, or nonfinite input. Require 500 samples, known labels, expected split counts, and finite values.
- Weather data has missing/sentinel values or irregular timestamps. Record these; validate selected numerical features and preserve raw data without silent cleaning.
- Train/evaluation samples overlap; normalization uses evaluation values; targets precede the input window. Record indices, use training-only statistics, and assert disjoint partitions and target order.
- Smoke accidentally runs full training. Fix small sample counts and one epoch, two CPU threads, with an external time limit in the E2E runner.
- Training reports finite loss but weights never update. Compare weights before/after and require optimizer steps.
- Saved model cannot reload, changes predictions, or predicts nonfinite output. Reload each saved artifact and check numerical agreement on saved inputs.
- Tiny-sample scores are mistaken for model quality. Mark all outputs as pipeline feasibility, not baseline or test performance.
- A repeat overwrites evidence. Require a fresh output directory for every smoke invocation.

The repeatable E2E acceptance test runs the smoke command and checks data provenance, trained/saved/reloaded models, recorded dimensions, finite results, and runtime bounds. It leaves a JSON receipt and saved model artifacts.

## Evaluation preparation and throughput pilot — September 26

Before implementation: timestamp sorting/duplicate retention could change raw data; preserve raw hashes and write only derivatives. Missing wind values or time gaps could enter model windows; omit affected windows, with no future interpolation. Splits or normalization could use future information; use fixed calendar target boundaries and train-only statistics. Different context lengths could change scored targets; reserve common eligible anchors for every variant. Window indexing could silently change the forecast horizon; assert timestamp differences. Notebook adaptation could change the architecture/training recipe; change only setup/data-loading cells and retain hashes. Timing may include tracing or be extrapolated to an unmeasured batch size; separate warm-up and steady batches, disclose the measured recipe. A pilot could run too long or allocate excessive attention tensors; fixed bounded steps, CPU threads, modest batch and an external timeout. Previous evidence could be overwritten; require new output directories. Never evaluate the final holdout during preparation or timing.

## Bounded weather training — October 2, 2026

Recorded before implementation. Full arrays of raw overlapping windows could exceed memory: materialize only one batch at a time. Backend imports, training, evaluation or checkpoint writes could stall: supervise wall time and process-tree RSS independently, signal a graceful save then kill after a bounded grace interval. Polling can briefly overshoot the RSS threshold; retain measured peak and termination reason. CPU threads must be fixed before TensorFlow initialization. No network calls, GPU or paid services.

Resume could repeat optimizer updates, lose Adam state, reset early stopping, change data/order/configuration, or pair a new state with old weights: save whole models and immutable checkpoint generations with an atomic state pointer; bind configuration and input/source hashes; retain epoch, batch cursor, aggregate loss and patience. Interrupted validation can restart without training again. Abrupt kills recover the last committed checkpoint, not uncommitted batches.

Raw reproduction could silently fix notebook indexing, windows, sentinels, normalization or shuffle: preserve the original row-based loaders/normalization/architecture/recipe, and disclose the replacement batched training loop plus resource controls. Controlled variants must have identical eligible targets, chronological target splits, train-only normalization, fixed seed/order/horizon, and isolated parameter changes. Never access final-test predictions during development comparisons.

Partial or tiny QA runs could be called full baselines: label them explicitly. Stop on nonfinite data/loss/predictions, changed source hashes, save failures, or exhausted budget; preserve outputs. Use fresh directories, do not overwrite raw data or notebook sources, and verify saved/reloaded predictions. Original reproduction and cleaned scores cannot be compared as architecture gains. Selection uses development data only; keep negative results.

Timestamp regression found in post-run verification: pandas may return datetime64[us] by default; casting to int64 then labeling it time_ns silently changes units. Require an explicit datetime64[ns] conversion and E2E comparison with source dates. Preserve the original completed-run artifact and write a separately checksummed corrected timestamp derivative; scores and model weights must not change.

## Final weather evaluation and FordA pilot — October 9, 2026

Before implementation: final scoring could use an unfrozen checkpoint/configuration or development targets, update weights, retune from test results, score only favorable variants, or lose the raw-validation overlap caveat. Validate the freeze and derivative hashes, reproduce known development metrics through the same evaluation path, score all predeclared variants plus persistence on identical final targets, preserve source checkpoints, and retain a single final-evaluation claim and immutable outputs. Do not use final scores to change selection.

FordA could accidentally run the original 150-epoch notebook or touch official TEST; cap this pilot to one epoch using the existing TRAIN-only protocol. Batch8 and the stratified development split are disclosed departures from the original batch64/notebook split. Use the pinned architecture and optimizer, measure actual updates, save optimizer/partial progress and verify reload predictions. Dropout randomness makes exact interrupted continuation a separate verification need before long training; this pilot must not claim complete reproducibility of resumed stochastic trajectories. Reuse the independent time/RSS supervisor, two CPU threads and one job at a time. Preserve any resource-stopped run as incomplete.
