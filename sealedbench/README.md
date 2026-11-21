# sealedbench

Time-series classification benchmarking that keeps the TEST set sealed until one recorded final evaluation.

Most leakage in small benchmark studies is procedural: someone peeks at TEST while choosing a model, or reruns the final after a disappointing number. `sealedbench` turns those rules into enforced steps instead of good intentions. It came out of the CMPE 401 time-series project, where these rules were previously enforced separately in each runner.

```text
register ──► develop ──► freeze ──► final (once) ──► compare
 hash TRAIN   TRAIN-only   declared    ledger claim     paired exact
 and TEST     dev split,   rule picks  before TEST is   McNemar test
 bytes        TEST sealed  the model   read; never reset
```

## What is enforced

| Risk | Mechanism |
| --- | --- |
| A candidate reads TEST while being developed | Each candidate runs in a fresh process with an irremovable audit hook. Opening any path that resolves to the TEST file's inode, including symlinks and hard links, aborts the entire development run. |
| A candidate downloads something | Network connections abort development the same way. |
| Leakage through the development split | The 20% development split is drawn from TRAIN only. It is stratified and seeded, and exact duplicate series stay on one side. |
| Picking the model after seeing results | The selection rule and tie order are declared in the candidates file before development. `freeze` applies them mechanically. |
| Data or code changes after freezing | `final` re-hashes TRAIN, TEST and the selected candidate's source before doing anything. |
| Repeated final scoring | The ledger holds one claim per TEST hash, created exclusively before TEST is read. A crash keeps the claim, and nothing in the tool removes one. TEST sets used before the harness existed can be recorded with `close`. |
| Over-reading a small test set | The final reports a Wilson 95% interval, and `compare` gives an exact McNemar test on paired predictions. |

**Limits.** A byte-for-byte copy of TEST made before development cannot be detected. The receipt check in `freeze` catches accidental edits, not a determined forger. The ledger is a local directory, not a signed log. These tools enforce a protocol you mean to follow; they do not defend against yourself acting in bad faith.

## Use

```bash
pip install ./sealedbench        # Python ≥3.11, NumPy
sealedbench register --name FordA --train FordA_TRAIN.tsv --test FordA_TEST.tsv --output forda.json
sealedbench develop  --dataset forda.json --candidates examples/forda-candidates.json --output dev
sealedbench freeze   --development dev --output freeze
sealedbench final    --freeze freeze --ledger ledger --output final
sealedbench compare  --a final --b other-final
```

Candidates are `builtin:majority`, `builtin:nearest_neighbor` (1-NN, optional z-normalization), `builtin:ridge`, or any class with `fit(x, y)` and `predict(x)` loaded as `file:path.py:ClassName`. Data uses the UCR text format: label first, tab- or comma-separated.

## Verification

`tests/e2e_sealedbench.py` drives the installed CLI through 10 process-level groups on synthetic data. Covered: TEST access refused directly, by symlink, by hard link and over the network; deterministic stratified splitting; declared tie order; edited records refused; one final per TEST set, including after a crash and for pre-closed sets; exact Wilson and McNemar arithmetic; no overwrites.

```bash
PYTHONDONTWRITEBYTECODE=1 python -B tests/e2e_sealedbench.py --output /tmp/sealedbench-QA
```

On the real FordA data, a TRAIN-only development run of the three built-in references took about 1.2 s. The selected 1-NN scored 66.6% on the 721-series development split, and `final` refused because FordA TEST was already used on October 15. These are development numbers for the reference models, not a new FordA result. See [the report](../reports/sealedbench-20261027/summary.md).

## Score a previously fitted panel model

The external-panel runner saves a selected Keras checkpoint for M or FCN and a fitted transform, scaler and ridge classifier for MiniRocket. For one prospectively chosen model and seed, `freeze-panel` checks the original training identity, numeric class order, input width, checkpoint digest and recorded development predictions. The final worker loads those same weights and records zero new fit rows. Its existing per-TEST ledger still applies. This path imports one already selected fit. A comparison of several models on the same reserved set needs its own reviewed paired protocol.

Use a trusted local fit directory and a SHA-256 digest taken from its verified inventory. A joblib checkpoint contains executable Python objects. Use the original model's numerical environment on both commands, with this version of sealedbench installed. The freeze binds the adapter source and runtime versions. Registering a dataset hashes the TEST file. Only use these commands with a dataset already approved for final assessment.

```sh
sealedbench freeze-panel --dataset toy.json --fit path/to/fit \
  --artifact-sha256 "$CHECKPOINT_SHA256" --output frozen-model
sealedbench final --freeze frozen-model --ledger ledger --output final-model
```

For synthetic verification from the time-series repository, run one example per environment. Each creates its own model and data. The tests compare reloaded predictions with the fixture, refuse changed evidence or checkpoint bytes, and confirm a successful final consumes exactly one claim.

```sh
.venv/bin/python -B sealedbench/tests/e2e_panel_artifact.py --model M --output /tmp/sealed-panel-keras-new
.venv-minirocket/bin/python -B sealedbench/tests/e2e_panel_artifact.py --model MiniRocket --output /tmp/sealed-panel-rocket-new
```

[Recorded synthetic results](../reports/sealed-panel-artifacts-20261117/summary.md)

## Audit a forecasting pipeline for look-ahead

At hour 2, a demand reading of 12 was public. It was corrected to 99 at hour 5. Can an hour-2 forecast change because of that correction? `audit-forecast` replays a user-supplied pipeline on a full archive and on the subset of rows available at each forecast origin. It then changes one class of unavailable values at a time to localize any dependence. The setup combines rolling forecast origins with publication timestamps of the kind used for economic-data revisions. [Rolling-origin evaluation](https://otexts.com/fpp3/tscv.html) · [FRED and ALFRED real-time periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html)

Run from this directory after installing the package. The example intentionally produces exit code 1 and writes a report.

```bash
sealedbench audit-forecast \
  --series examples/forecast/observations.csv \
  --pipeline examples/forecast/adapters.py:latest_revision \
  --origins 2 3 4 --horizon 1 --unit hour --output revision.json
```

The CSV columns are `series,event_time,available_at,value`. Express both timestamps, origins and horizon as integer ticks on the same clock. Give each revision its own release time. Rows published exactly at the origin are available, including schedules for future events. For a feed with end-of-day publication, encode the actual publication tick. If the source overwrites releases in place, reconstruct its revision history before interpreting the audit.

The trusted adapter is a Python function `forecast(rows, origin, horizon)` returning one finite scalar forecast for `origin + horizon`. Rows are dictionaries ordered by release time, series and event time. Include every transformation and fit you want to test inside the adapter. If the production code collapses successive revisions to the latest known vintage, reproduce that choice in the adapter. Dependencies must be installed in the Python environment running the CLI. The adapter runs as ordinary local code.

Each origin's JSON record includes the full-archive forecast, the forecast with all unavailable rows removed (`as_of`), and forecasts obtained after changing only one group of unavailable values. Future events comprise the first group. For current and historical events, an unpublished initial reading is a late release and subsequent unpublished readings are late revisions. Values within each group are replaced with opposite-sign probes. The two prefix views also detect dependencies on row existence or count.

- Exit 0 means every exercised comparison agreed within the specified absolute and relative tolerances. Defaults are both `1e-9`.
- Exit 1 means at least one stable forecast changed. Inspect the first affected origin and the individual interventions to identify the input dependency.
- Exit 2 indicates incomplete evidence, an adapter error, invalid input or an existing output file. Each comparison runs twice in fresh Python processes with a fixed standard-library random seed. Seed other libraries inside the adapter. A timeout, domain error on a probe or disagreement between replays is reported in the JSON. An origin with no unavailable rows supplies no evidence of invariance.

Sampling a few origins and probes can miss dependencies that cancel out or do not affect those particular forecasts. A pretrained artifact or precomputed feature can already contain information from the future. Replays cannot diagnose that information without its underlying inputs and fit or construction step. Source publication timestamps and revisions must reflect what the forecasting system actually received. Use `--atol` and `--rtol` in line with the model's numerical precision.

```bash
python tests/e2e_forecast_audit.py --output /tmp/forecast-audit-example
```

The E2E produces JSON forecasts and a receipt using a nine-row synthetic archive. Four adapters use unavailable information, while the historical mean and preannounced schedule are causal controls.
