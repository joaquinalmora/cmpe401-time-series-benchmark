# A correction that arrived three hours too late

An hour-2 demand forecast used a reading of 99. At the time, the only published reading for that event was 12. In this synthetic example, intervening on newly arriving future events leaves the forecast unchanged. Intervening only on the correction published at hour 5 changes the forecast. The audit localizes the dependency to the revision history. [Per-origin evidence](latest_revision.json)

The archive has nine rows. Six adapters were evaluated over three forecast origins (hours 2, 3 and 4), each targeting the following hour. Each view ran twice in fresh processes. The following are predictions in arbitrary units.

| Adapter | Full archive at origin 2 | Available at origin 2 | First affected origin | Classes of hidden values that changed the prediction at origin 2 |
| --- | ---: | ---: | --- | --- |
| [Latest revised demand](latest_revision.json) | 99 | 12 | Hour 2 | Historical revision |
| [Backlog report](backlog.json) | 3 | 0 | Hour 2 | Late first release |
| [Centered window](centered.json) | 35 | 13 | Hour 2 | Future event and historical revision |
| [Full-sample mean](full_mean.json) | 27.43 | 12 | Hour 2 | Future event and historical revision |
| [Causal mean](causal_mean.json) | 12 | 12 | None detected | None |
| [Published promo schedule](scheduled_promo.json) | 0 | 0 | None detected | None |

The backlog dependency disappears at hour 4, when its report arrives. The hour-4 promotion was announced at hour 0. Both full-archive and available-only forecasts at hour 3 correctly include its value of 7. These are deliberate positive and negative controls. Accuracy and false-positive rates on outside pipelines are unmeasured.

A companion replay uses three official U.S. real GDP releases and shows a 0.2 percentage-point change from supplying a revision before publication. [BEA vintage replay](bea/README.md)

## Reproduce

From the `time-series-benchmark` project root using an interpreter with NumPy installed, run the following with a new output path.

```bash
python sealedbench/tests/e2e_forecast_audit.py --output /tmp/lookahead-replay
diff reports/lookahead-audit-20261118/latest_revision.json /tmp/lookahead-replay/latest_revision.json
```

The test also exercises stochastic output, an unavailable required input, refusal to overwrite a report, and insufficient evidence when all rows have already been published. [Verification receipt](receipt.json) · [Input archive](../../sealedbench/examples/forecast/observations.csv) · [Forecast adapters](../../sealedbench/examples/forecast/adapters.py) · [CLI contract and limitations](../../sealedbench/README.md#audit-a-forecasting-pipeline-for-look-ahead)
