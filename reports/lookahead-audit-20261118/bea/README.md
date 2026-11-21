# Replaying a U.S. GDP revision with data available on April 26

A persistence forecast issued April 26, 2024 would have carried forward **1.6%**, the published estimate of annualized U.S. real GDP growth for the first quarter. Feeding the same adapter all three releases changed its forecast to **1.4%**, a drop of **0.2 percentage points**. The value of 1.4% became public on June 27. [Audit output](report.json) · [BEA advance release](https://www.bea.gov/news/2024/gross-domestic-product-first-quarter-2024-advance-estimate) · [BEA third release](https://www.bea.gov/news/2024/gross-domestic-product-third-estimate-corporate-profits-revised-estimate-and-gdp-industry)

| BEA vintage for 2024 Q1 | Published at 8:30 a.m. Eastern | Annualized real GDP growth |
| --- | --- | ---: |
| [Advance estimate](https://www.bea.gov/news/2024/gross-domestic-product-first-quarter-2024-advance-estimate) | April 25, 2024 | 1.6% |
| [Second estimate](https://www.bea.gov/news/2024/gross-domestic-product-first-quarter-2024-second-estimate-and-corporate-profits) | May 30, 2024 | 1.3% |
| [Third estimate](https://www.bea.gov/news/2024/gross-domestic-product-third-estimate-corporate-profits-revised-estimate-and-gdp-industry) | June 27, 2024 | 1.4% |

The controlled adapter copies the latest release it receives as a forecast of the number that will be available the next day. On April 26 it sees one row in the available-only view and three in the archive. Perturbing the two later revisions also changes the forecast. On June 28 both views contain all three rows and both return 1.4%. The June origin has no hidden rows left to perturb. [Frozen protocol](protocol.md) · [Three-row input](gdp.csv) · [Adapter](persistence.py)

This retrospective software demonstration uses BEA's published observations with a deliberately controlled adapter. Its scope excludes outside production pipelines, economic forecast accuracy and financial guidance.

## Reproduce

From the time-series project root, install the local package in a Python 3.11+ virtual environment and run the verifier. Choose an unused output filename. The verifier expects the CLI to find a forecast change (exit 1), checks both origins and returns success.

```bash
python -m pip install ./sealedbench
python reports/lookahead-audit-20261118/bea/verify.py --output /tmp/gdp-replay.json
cmp reports/lookahead-audit-20261118/bea/report.json /tmp/gdp-replay.json
```

The pre-run protocol SHA-256 is `c432f7c890d9a55883359c37c478c580e0110c72e433e082f122e81ddf9225b8`. Two runs with the same installed CLI produced a byte-identical report with SHA-256 `f8b0aacf1d0a1a759fde86d05e25e76c2d9468e7256a0672a2e2f76d2ea9eb61`.
