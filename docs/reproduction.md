# Reproducing the benchmark

Use Python 3.12 with the TensorFlow backend. The original Keras notebooks are pinned to revision `09fead820fa3aa993a6b49e62f97030a0452ae81` ([sources and license](../notebooks/SOURCES.md)). Run these commands from the project root. If the environment is already set up as described in the README, start with the data restoration command.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -B scripts/restore_data.py --output outputs/data-restoration
.venv/bin/python -B scripts/prepare_data.py --check
.venv/bin/python -B tests/e2e_protocol.py
```

Data restoration checks pinned URLs, sizes and hashes and refuses to overwrite mismatched files. Use a new output directory each time. The last command checks the 12-hour targets, split boundaries, normalization and notebook changes without training a model.

On a fresh clone, use the output path printed by the last command as the source for the [protocol installer](protocol-install.md). The FordA scripts read the installed copy from a fixed path.

## Training

Training recipes are in [FordA training](methods/forda-training.md), [study training](methods/forda-study-training.md), [pooling ablation](forda-pooling-ablation.md) and [weather training](methods/weather-training.md). Always use a fresh output path and never resume a completed run. [Later recipes and limits](methods/phase2-reproduction.md).

The October FordA command records the original deadline. Use a new output directory and a future deadline with a UTC offset for a fresh run.

For the later studies, see the [LSTM selection and training settings](../reports/weather-round2-20261130/summary.md#how-the-model-was-chosen), [2026 snapshot and hashes](../reports/weather-round2-20261130/summary.md#data-and-checks) and [FordA patch and pooling settings](../reports/forda-round2-20261130/summary.md). The station updates its ZIP in place. An exact rerun requires the November 30 snapshot.

## Verification and limits

Fresh installation and selected source checks passed ([verification](../reports/fresh-main-environments-20261023/summary.md)). Full retraining from a clean clone has not been verified. Models, environments, downloaded data and large outputs stay out of Git.
