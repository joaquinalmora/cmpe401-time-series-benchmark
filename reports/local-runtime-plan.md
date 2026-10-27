# Local runtime plan — September 26, 2026

No paid compute is available. Both bounded CPU throughput checks passed using the existing local environment and datasets. These measurements are not full baselines or quality scores. Training used two CPU threads; no final-test predictions or scores were produced.

| Measure | FordA Transformer | Weather LSTM |
| --- | ---: | ---: |
| Training examples processed | 192 | 8,192 |
| Batch size | 8 | 256 |
| Optimizer steps | 24 | 32 |
| Training loop, including warm-up | 20.24 s | 0.81 s |
| Process interval including imports/preparation | 28.44 s | 3.77 s |
| Peak process memory | 1.19 GB | 0.57 GB |
| Steady batch p10 / median / p90 | 0.729 / 0.740 / 0.784 s | 0.0142 / 0.0154 / 0.0200 s |
| Estimated training batches per full epoch | 360 | 171 |
| Estimated training-only epoch | 4.37–4.70 min | 2.43–3.41 s |

Each sample completed actual optimizer updates, changed weights and maintained finite losses. The receipt includes selected training indices, data-protocol hash, all batch timings, memory, software versions and E2E acceptance. The process intervals exclude environment installation and data preparation from earlier stages.

**Estimate limits:** projections multiply short steady-batch p10/p90 timings by the planned number of batches. These are arithmetic ranges, not confidence intervals. Validation, data-pipeline iteration, disk I/O, model saving and thermal effects are excluded. Weather inputs were pre-materialized, so its seconds-per-epoch estimate especially understates an end-to-end notebook run. The weather estimate covers the 43,645-window cleaned benchmark, not the approximately 300,000-window raw example. The original Transformer's batch64 was not measured; batch8 limits memory and changes the training recipe if used for reproduction.

The Transformer's 150-epoch ceiling is approximately 10.9–11.8 hours of training batches at batch8, before overhead. Early stopping might shorten that, but its stopping epoch is not known. No several-hour run has started. The cleaned weather model and three controlled changes are the cheapest next experiments.

## Proposed next-run limits, not launched

- Original weather reproduction: first launch through a checkpointing runner with a 10-minute wall-clock cap. Preserve original model/recipe and label time-cap termination incomplete. Establish validation/data-pipeline costs before extending the cap.
- Cleaned weather B0/C1/C2/C3: at most 10 epochs each, patience3, batch256, two CPU threads, and an initial 10-minute wall-clock cap per run. Save best development checkpoint and results; no final-test evaluation until configurations are frozen.
- Transformer: first measure a complete epoch including validation in a bounded 15-minute checkpointing session. Keep the original architecture and record batch8 as a resource adaptation unless a separate batch64 memory check succeeds. Any later multi-hour run needs an agreed time window. A short run must not be labelled a converged baseline.
- No simultaneous model training. Stop on nonfinite results, process memory above a proposed 3 GB ceiling, saving failure, or time cap. The memory ceiling needs enforcement in the full-run wrapper; the throughput tests only measured peak RSS and imposed subprocess time limits.
- Before long runs, verify saving/resume behavior and record optimizer state, current epoch and original planned schedule. Do not silently restart learning-rate schedules when resuming. Steps 7–10 require this runner work; it was not needed for the completed short pilots.

## Reproduce the bounded timing checks

First run `.venv/bin/python -B tests/e2e_protocol.py` and note its new output directory. Then run each command separately, replacing `<protocol-directory>` with that path:

```sh
.venv/bin/python -B tests/e2e_throughput.py --model transformer --protocol <protocol-directory>
.venv/bin/python -B tests/e2e_throughput.py --model lstm --protocol <protocol-directory>
```

Each wrapper enforces a 240-second hard subprocess timeout and writes a fresh timestamped output directory with log, selected rows, result JSON and E2E receipt. The training loop stops at batch boundaries after 150 seconds or its fixed 24/32 steps. No trained checkpoint from a timing pilot is used as a project baseline.

Measured artifacts: [Transformer](../outputs/throughput-transformer-20260926T181603935098Z/result.json), [LSTM](../outputs/throughput-lstm-20260926T181748800735Z/result.json), [retained receipts](throughput-receipts.json). Data rules and experiment matrix: [evaluation protocol](../docs/evaluation-protocol.md).
