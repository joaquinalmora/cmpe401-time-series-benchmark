# Local packaging review — October 23, 2026

> **October packaging notes** · [Project checklist](submission-checklist.md)

Interpretation/reflection review retained the negative supplied FordA baseline, non-capacity-matched single-seed M/P/A/AP limits, partial pooling status, raw-weather overlap and inconclusive C1–ridge superiority. The 27-fit external development panel is complete; MiniRocket passed a descriptive screen, FCN won Wafer and ECG200 is small/seed-sensitive. The October 15 reflection’s closing future-phase wording is historical; the current handoff/checklist supersede that status. No additional fit is needed.

Source, attribution and reproduction instructions were reviewed against the current README/checklist and shared reproduction contract (outside this repository, `../../SHARED-REPRODUCTION.md`). Existing pinned third-party notices/licenses remain in the selected project inventory. Model weights are replaced by reproduction instructions; full fresh-install retraining remains unverified.

## Concrete source export

The current local review candidate is `../../outputs/cmpe401-studio-routing-complete-20261027/`. The earlier `cmpe401-studio-routing-prepared-20261026` and `cmpe401-studio-engineering-reviewed-20261026` snapshots remain preserved. Its `source/EXPORT-INVENTORY.json` lists every actual included file with bytes/SHA-256, each project's current Git status, and explicit exclusions. `source/LINK-CLASSIFICATION.json` classifies ordinary inline local Markdown link occurrences. `cmpe401-source.zip` contains the same sibling-project/shared-parent layout; `verification.json` checks file/ZIP equality and hashes. These local parent artifacts are not automatically included in a standalone remote repository.

The export includes current tracked and nonignored untracked source/docs/tests/locks, notebooks/configuration where applicable, selected reports/figures, attribution files, and the reviewed video PDFs. Shared parent orchestration/memos, the handoff/history and shared reproduction contract accompany all three siblings. It excludes raw data, models, caches, operational outputs/ledgers/locks, generated intermediates, hidden runtime files and participant-related report paths without reading those excluded contents. Exclusions are explicit: the source candidate does not reproduce every historical command without its local artifacts.

An `included_file` or `included_directory` link resolves inside this bundle. `local_evidence_not_exported` identifies deliberately absent local artifacts; `shared_parent_not_selected` identifies omitted parent documents; participant/restricted/outside-workspace classifications are not accessed. Other omitted targets require an explicit destination decision before publication. A locally existing link is not proof that a remote clone supplies it. The scanner does not cover every Markdown syntax or external URL.

## Reproduce and verify packaging

From the parent implementation directory, use a fresh output name:

```sh
python3 -B scripts/export_course_sources.py --output outputs/source-export-NEW
python3 -B scripts/verify_course_export.py --output outputs/source-export-NEW
```

This performs source copying, hashing and link classification only. It never starts training, scoring or public upload. Existing source and historical exports remain untouched. Human review of authorship, claims, attribution and the exact inventory remains necessary before separately authorized publication/submission.

[Isolated-source checks](../isolated-source-20261023/summary.md) now verify disposable source/config/CLI/report paths with stated environment limits. The subsequent [fresh main-environment receipt](../../reports/fresh-main-environments-20261023/summary.md) verifies actual normal-Terminal installation and selected source acceptance. The main-installation blocker is resolved; optional environments/full retraining remain outside scope.

The prepared fresh-dependency verifier deliberately retains the earlier 712-file diagnostic snapshot. The newer horizon-ready candidate additionally includes the prepared/active YOLO horizon launcher, protocol, tests and startup documentation. Neither source bundle contains running model/data/ledger outputs.
