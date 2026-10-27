# FordA attention/control architecture freeze

`forda_study_models.build_model(arm, seed=401)` builds M, P, A or AP without loading any data. This is a new development study, separate from the preserved pinned-source reproduction and pooling ablation. It does not use official TEST or select architecture from pilot accuracy.

| Arm | Frozen mechanism |
|---|---|
| M | Flatten 500×1 → Dense 128/ReLU → Dropout 0.4 → Dense 2/softmax |
| P | Projection 32 → fixed positions → two residual tokenwise MLP / FF blocks → time average → shared head |
| A | Projection 32 → two residual attention / FF blocks → time average → shared head |
| AP | A plus the same fixed positions as P |

All inputs have shape (500,1). P/A/AP project each scalar token to 32 features. Each of two blocks uses pre-normalization LayerNorm across the 32 features (epsilon 1e-6), then attention or a tokenwise replacement, dropout 0.1 and residual addition; a second feature normalization precedes Dense 64/ReLU → Dropout 0.1 → Dense 32 → Dropout 0.1 and residual addition. A/AP attention uses two heads, key_dim 16, attention probability dropout 0.1 and output branch dropout 0.1. P substitutes Dense 64/ReLU → Dropout 0.1 → Dense 32 followed by branch dropout 0.1. The common projected head is time-axis global average → Dense 128/ReLU → Dropout 0.4 → Dense 2/softmax. M is deliberately not capacity matched.

P/AP positions are classic sine/cosine encoding with frequency denominator 10000, width 32, sequence length 500 and scale 1, added before the encoder. They have no random or trainable positional weights. `FixedPosition` is a registered Keras layer with explicit serializable configuration; no Lambda closures are used. Attention output passes through an identity Rescaling layer solely to enable a controlled zero-output intervention in the mechanism check.

Seeded corresponding projection, feed-forward, normalization and projected-head layers start identically across P/A/AP. A/AP additionally share all corresponding attention kernels and dropout seeds. Q/K/V/output kernels have distinct deterministic seeds. M's hidden input dimension differs (500 versus 32), so its hidden matrix is not shared; its final 128→2 output layer is shape-compatible and identically seeded. These choices improve initialization control but do not make this a complete factorial or capacity-matched experiment. Measured parameter counts: M 64,386; P 21,570; A 21,634; AP 21,634. P differs from A/AP by 64 parameters; M is not capacity matched. Counts are recorded by the real model E2E receipt, not estimated from nominal widths.

Public model verification, only when the parent grants the heavy-compute slot:

```sh
.venv/bin/python -B tests/e2e_forda_study_models.py
```

The standalone supervisor caps the entire real TensorFlow/Keras verification at 300 seconds and sampled 3 GB process-tree RSS, with two CPU numerical threads and no GPU visibility. Synthetic data only: output probability shape, nonconstant normalized features, real Adam updates, per-arm save/reload equivalence, shared initialization, nonzero finite attention Q/K/V gradients, inference permutation invariance of A, signal permutation sensitivity of AP with fixed positions, and AP attention-output intervention. Float32 comparisons use explicit measured tolerances (rtol 1e-5 / atol 1e-6), not bitwise continuation claims. Artifacts retain model archives, mechanism measurements, parameter counts, log and supervisor receipt.

AP signal permutation with positions fixed and attention zeroing are interventions, not task accuracy or proof of useful temporal reasoning. The separate parent-owned runner freezes data split/processing, optimizer, batch, shuffle, budgets and development-selection policy before pilots. No full training or pilot benchmark is authorized by the builder itself.

Verified synthetic E2E: [receipt](../outputs/forda-study-models-qa-20261015T123333828312/e2e-receipt.json) and [supervisor](../outputs/forda-study-models-qa-20261015T123333828312/supervisor.json). All four arms passed real optimizer update and save/reload checks. AP query/key/value kernel gradient L1 norms were 0.2686 / 0.2913 / 11.9446; fixed-position signal permutation changed predictions by 0.00356 maximum, attention-output zeroing by 0.06920. A inference permutation invariance passed at the stated tolerance. Total supervised runtime was 10.30 seconds and peak sampled process-tree RSS 716 MB. Synthetic losses are verification signals, not a task-performance comparison or pilot selection criterion.
