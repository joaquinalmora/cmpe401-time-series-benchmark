# Next upgrade options (updated November 17, 2026)

These are candidate next steps to make this project stronger as a portfolio piece. The FordA walkthrough and [saved-checkpoint scoring path](../reports/sealed-panel-artifacts-20261117/summary.md) are implemented. Each proposed real-data evaluation needs a reviewed protocol and permission for the reserved final. The video project stays the first priority.

## Where it stands

The selected MLP achieved 86.1% on FordA TEST. FordA TEST, historical weather finals and 2025 weather are closed. FordB, Wafer and ECG200 TEST are reserved inside archives. The [2026 Jena proposal](weather-2026-transfer.md) applies the earlier comparison to the complete calendar year after its release.

## Options

| # | Option | Why it is worth doing | Cost | Prerequisites |
| --- | --- | --- | --- | --- |
| 1 | One prespecified saved classifier and seed on a reserved dataset | Answers a held-out question about that exact fitted model. FordB tests performance under noisier conditions than training. | One inference run | Owner decides whether to use the set. Specify model and seed first. A multi-model paired comparison needs a separate design. |
| 2 | UCR reproducibility study on additional datasets | Measures how the MiniRocket speed/accuracy trade-off varies by task | Depends on the prespecified cohort | Select datasets, baselines, metrics and tolerances before inspecting outcomes |
| 3 | [2026 weather transfer](weather-2026-transfer.md) | Repeats the comparison of the frozen forecast models at the same station | Small inference budget after the completed annual release | Owner authorizes the reserved year |
| 4 | Package distribution | Makes the already installable tool available outside the private repo | Release work | Owner chooses distribution; a data-free CI workflow already exists |

[FordB dataset description](https://www.timeseriesclassification.com/description.php?Dataset=FordB)
