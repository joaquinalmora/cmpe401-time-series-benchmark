# Notebook sources

Official Keras examples at revision `09fead820fa3aa993a6b49e62f97030a0452ae81`. Downloaded September 25, 2026. See [machine-readable provenance](sources.json) for exact URLs and SHA-256 hashes.

The local copies retain the original model and training cells and their author credits. Preparation cleared published output and execution counts and added a notice and a setup cell. The setup directs caches to `data/` and checkpoints and extracted files to `outputs/`. Use a fresh kernel for each notebook. [Upstream license](KERAS-LICENSE)

## How the examples were trained

Both supplied architectures completed training through local Python scripts after the [setup checks](../archive/notes/setup-smoke-2026-09-25.md). The original notebooks were never run end to end locally.

- **FordA.** The [runner](../scripts/run_forda.py) loads `transformer_encoder` and `build_model` from the [pinned notebook](01_forda_transformer.ipynb). It uses batches of 8 instead of 64, a stratified split of official TRAIN, and a checkpointed training loop. The selected model predicted class 0 on all 721 development examples. [Training report](../reports/forda-full-2026-10-14.md)
- **Jena.** The [weather worker](../scripts/weather_worker.py) implements the [example's](02_weather_lstm.ipynb) LSTM, feature selection, normalization and row offsets with a chronological training loop. Its raw configuration predicts 78 ten-minute rows after the final reading, nominally 13 hours ahead. The separate controlled benchmark fixes the horizon at exactly 12 hours. [Baseline and development results](../reports/weather-experiments-20261003T034110177251Z.md)

[Environment and reproduction](../README.md#environment-and-reproduction) · [Benchmark and reflection](../reports/benchmark-reflection-2026-10-15.md)
