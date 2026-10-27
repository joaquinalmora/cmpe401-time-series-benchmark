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
