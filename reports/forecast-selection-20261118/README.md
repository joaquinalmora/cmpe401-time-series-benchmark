# Did GDP revisions change the chosen forecaster?

Using later GDP releases made both forecasters look more accurate over **10 historical forecasts**. Both versions of the backtest still selected persistence at **all seven subsequent model-selection dates**, giving the same deployed mean absolute error of **1.257 percentage points**.

| Model | Historical MAE with the inputs available at issue | Historical MAE with later third estimates | Apparent improvement |
| --- | ---: | ---: | ---: |
| Last quarter's growth (persistence) | 1.440 | 1.400 | 0.040 |
| Mean of the last two quarters | 1.525 | 1.455 | 0.070 |

All errors are percentage points of annualized real GDP growth. The narrowest contest came on July 26, 2024. Across eight completed forecasts, persistence led the mean by **0.00625** points on the as-issued record (1.73750 versus 1.74375). Using revised history widened the lead to **0.025** (1.625 versus 1.650). Both rules selected persistence that day and forecast 2.8%, matching the next advance release. [All dates, inputs, forecasts, labels, losses and choices](results.json)

The third releases used to reconstruct the older forecasts were already public by each later selection date. The hindsight enters when recreating what the older forecasts would have said on their original issue dates.

## What each forecast could see

The panel covers twelve quarters from 2022 Q1 through 2024 Q4. Each issue falls one calendar day after the current quarter's advance release. Its target is next quarter's advance growth estimate. In both histories the preceding quarter's third estimate was already public. Only the current quarter's input changes between histories. Both histories always predict the same first-published target. A model first becomes eligible for selection after three paired past forecasts have published targets. Once selected, it forecasts on the **same available inputs** under both rules. [Protocol fixed before collecting the panel](protocol.md)

The archive contains the headline advance and third editions for each named quarter. The second-quarter third editions in 2022, 2023 and 2024 coincided with annual or comprehensive updates. The named quarter's figure and actual publication date are retained. Updates to other quarters and subsequent benchmark revisions fall outside this two-edition feed. The result describes these candidates and these seven decisions on one U.S. series. The independently exercised synthetic case does change the winner. [Synthetic verification](e2e-receipt.json)

## BEA release ledger

Each link opens the dated headline release. Percentages are quarter-to-quarter changes in U.S. real GDP at annual rates, rounded as first published. [Machine-readable ledger](releases.csv)

| GDP quarter | Advance release and growth | Third release and growth |
| --- | --- | --- |
| 2022Q1 | [2022-04-28, -1.4%](https://www.bea.gov/news/2022/gross-domestic-product-first-quarter-2022-advance-estimate) | [2022-06-29, -1.6%](https://www.bea.gov/news/2022/gross-domestic-product-third-estimate-gdp-industry-and-corporate-profits-revised-first) |
| 2022Q2 | [2022-07-28, -0.9%](https://www.bea.gov/news/2022/gross-domestic-product-second-quarter-2022-advance-estimate) | [2022-09-29, -0.6%](https://www.bea.gov/news/2022/gross-domestic-product-third-estimate-gdp-industry-and-corporate-profits-revised-2nd) |
| 2022Q3 | [2022-10-27, 2.6%](https://www.bea.gov/news/2022/gross-domestic-product-third-quarter-2022-advance-estimate) | [2022-12-22, 3.2%](https://www.bea.gov/news/2022/gross-domestic-product-third-estimate-gdp-industry-and-corporate-profits-revised-third) |
| 2022Q4 | [2023-01-26, 2.9%](https://www.bea.gov/news/2023/gross-domestic-product-fourth-quarter-and-year-2022-advance-estimate) | [2023-03-30, 2.6%](https://www.bea.gov/news/2023/gross-domestic-product-fourth-quarter-and-year-2022-third-estimate-gdp-industry-and) |
| 2023Q1 | [2023-04-27, 1.1%](https://www.bea.gov/news/2023/gross-domestic-product-first-quarter-2023-advance-estimate) | [2023-06-29, 2.0%](https://www.bea.gov/news/2023/gross-domestic-product-third-estimate-corporate-profits-revised-estimate-and-gdp-industry) |
| 2023Q2 | [2023-07-27, 2.4%](https://www.bea.gov/news/2023/gross-domestic-product-second-quarter-2023-advance-estimate) | [2023-09-28, 2.1%](https://www.bea.gov/news/2023/gross-domestic-product-third-estimate-corporate-profits-revised-estimate-second-quarter) |
| 2023Q3 | [2023-10-26, 4.9%](https://www.bea.gov/news/2023/gross-domestic-product-third-quarter-2023-advance-estimate) | [2023-12-21, 4.9%](https://www.bea.gov/news/2023/gross-domestic-product-third-estimate-corporate-profits-revised-estimate-and-gdp) |
| 2023Q4 | [2024-01-25, 3.3%](https://www.bea.gov/news/2024/gross-domestic-product-fourth-quarter-and-year-2023-advance-estimate) | [2024-03-28, 3.4%](https://www.bea.gov/sites/default/files/2024-03/gdp4q23-3rd.pdf) |
| 2024Q1 | [2024-04-25, 1.6%](https://www.bea.gov/news/2024/gross-domestic-product-first-quarter-2024-advance-estimate) | [2024-06-27, 1.4%](https://www.bea.gov/news/2024/gross-domestic-product-third-estimate-corporate-profits-revised-estimate-and-gdp-industry) |
| 2024Q2 | [2024-07-25, 2.8%](https://www.bea.gov/news/2024/gross-domestic-product-second-quarter-2024-advance-estimate) | [2024-09-26, 3.0%](https://www.bea.gov/news/2024/gross-domestic-product-third-estimate-corporate-profits-revised-estimate-and-gdp-0) |
| 2024Q3 | [2024-10-30, 2.8%](https://www.bea.gov/news/2024/gross-domestic-product-third-quarter-2024-advance-estimate) | [2024-12-19, 3.1%](https://www.bea.gov/news/2024/gross-domestic-product-third-estimate-corporate-profits-revised-estimate-and-gdp-1) |
| 2024Q4 | [2025-01-30, 2.3%](https://www.bea.gov/news/2025/gross-domestic-product-4th-quarter-and-year-2024-advance-estimate) | [2025-03-27, 2.4%](https://www.bea.gov/news/2025/gross-domestic-product-4th-quarter-and-year-2024-third-estimate-gdp-industry-and) |

## Reproduce from the project root

Use unused output paths. The replay and test use Python's standard library.

```sh
python3 sealedbench/forecast_selection/replay.py \
  --releases reports/forecast-selection-20261118/releases.csv \
  --start 2022Q1 --end 2024Q4 --output /tmp/gdp-selection.json
cmp reports/forecast-selection-20261118/results.json /tmp/gdp-selection.json
python3 sealedbench/forecast_selection/e2e.py --output /tmp/gdp-selection-e2e
```

The executable reproduced identical JSON on two local Python versions. A separate rational-arithmetic calculation reproduced all 14 selections, all four ten-origin historical MAEs, and the seven-origin deployed MAE of 44/35. The end-to-end test first failed on the missing executable, then verified a constructed ranking reversal, shared deployment inputs, tie-breaking, refusal of an incomplete archive and rejection of a revision unavailable at issue. [Replay CLI](../../sealedbench/forecast_selection/replay.py) · [E2E](../../sealedbench/forecast_selection/e2e.py)
