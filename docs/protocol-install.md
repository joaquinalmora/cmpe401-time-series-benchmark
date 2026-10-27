# Install a verified protocol without manual copying

Historical FordA runners deliberately retain `outputs/protocol-20260926T181423583378Z` as their input path. The new installer supplies that layout on a fresh source copy without modifying those frozen runners. It does not make the historical launchers generic or reopen completed/expired experiments.

After restoring the pinned data and running `tests/e2e_protocol.py`, use the freshly printed protocol directory:

```sh
python3.12 -B scripts/install_protocol.py --source outputs/protocol-NEW --output outputs/protocol-install-NEW
```

Replace both placeholders with actual fresh paths. The installer needs only standard-library Python; preparation/semantic QA still needs the project’s locked numerical environment and retained raw-data provenance. It validates the three files against `reports/evaluation-protocol-receipt.json` and `reports/evaluation-protocol-data.json`, creates the canonical destination exclusively, and records exact hashes. It copies `protocol-data.npz`, `protocol.json` and `e2e-receipt.json` only. It never loads arrays or models, derives a split, trains or scores.

To verify an existing canonical directory without changing it:

```sh
python3.12 -B scripts/install_protocol.py --check-only --output outputs/protocol-check-NEW
```

Existing targets are never merged, replaced or repaired automatically. If a copy is interrupted, retain its incomplete directory for diagnosis; do not delete an existing historical directory merely to make installation pass. A successful receipt is evidence of copied-byte/metadata equality to the retained protocol, not fresh semantic QA or training reproducibility. Local inputs/outputs remain ignored; the code and compact receipts can accompany the repository.

Repeat the source-only synthetic process proof with a fresh output:

```sh
python3.12 -I -B tests/e2e_protocol_install.py --output outputs/protocol-install-QA-NEW
```

[Actual synthetic and relocated-cache evidence](../reports/protocol-install-20261027/summary.md). No original canonical file was changed and no scientific cohort was reopened.
