# CMPE 401 time-series benchmark

**[Read the benchmark and both reflections](reports/benchmark-reflection-2026-10-15.md)**

I trained two models from the Keras examples. The LSTM predicts the temperature in Jena, and the Transformer classifies engine signals from FordA. For the LSTM, I measured how much each change helped or hurt in degrees Celsius.

| Project requirement | Where to find it |
| --- | --- |
| Train both models | [Baseline settings and observations](reports/benchmark-reflection-2026-10-15.md#what-was-trained) |
| Try three changes to one model | [History length, number of units and learning rate](reports/benchmark-reflection-2026-10-15.md#three-changes-and-what-they-teach) |
| Compare results | [Scores and learning curves](reports/results.md) |
| Reflect on the models | [Which was easier to understand?](reports/benchmark-reflection-2026-10-15.md#which-example-is-easier-to-understand-and-why) |
| Reflect on the experiments | [What did I try and what did I learn?](reports/benchmark-reflection-2026-10-15.md#what-improvement-did-you-try-and-what-did-you-learn) |

## Results

The original weather example predicts about 13 hours ahead. For a consistent 12-hour forecast, I put the readings on an hourly grid and split the data by the time each prediction was for. I changed one setting at a time. Only shortening the input from 120 to 72 hours reduced mean absolute error (MAE), from 2.1452 °C to 2.1368 °C. Doubling the number of units and lowering the learning rate both made the predictions worse.

That first comparison used one run per setting. In the second round, I used three random seeds per setting and chose the model on development data before downloading the 2026 observations. I kept the 72-hour window, allowed more training, added the time of day and year, and predicted the change in temperature. On the same 7,835 hourly targets in 2026, the original 72-hour model scored **2.31 °C MAE** and the revised model scored **2.06 °C**. Averaging three forecasts accounted for about 0.06 °C of that improvement.

The supplied Transformer predicted the same class for all 721 development examples and scored **51.59% on the official FordA test set**. Changing how it pooled the 500 readings raised development accuracy from 51.32% to 84.88%. That follow-up used development data only. In a separate comparison, the MLP scored 86.06% on the official test set. [Why pooling mattered](docs/forda-pooling-ablation.md#why-change-pooling)

## Code and notebooks

I trained both architectures with local Python scripts. The [notebook sources and adaptations](notebooks/SOURCES.md) explain how these runs differed from the original examples.

| Task | Keras notebook | Scripts |
| --- | --- | --- |
| Weather | [LSTM](notebooks/02_weather_lstm.ipynb) | [First round](scripts/run_weather.py) · [Second round](scripts/run_weather_round2.py) · [2026 evaluation](scripts/assess_weather_2026.py) |
| FordA | [Transformer](notebooks/01_forda_transformer.ipynb) | [Baseline](scripts/run_forda.py) · [Pooling experiment](scripts/run_forda_pooling.py) · [Model comparison](scripts/run_forda_study.py) |

## Environment and reproduction

Use Python 3.12 from the project root. The [reproduction guide](docs/reproduction.md) covers the datasets, training settings and checks. To see why pooling mattered, run this check with two synthetic signals. It uses the original FordA notebook and requires no dataset download or training.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -B tests/e2e_forda_pooling_features.py
```

Both signals have the same average, but the readings come in a different order. The original pooling gives them identical features. The modified pooling keeps all 500 readings, so the classifier can tell the signals apart.

## AI assistance

I used [ChatGPT and Codex](https://openai.com/), [Claude](https://claude.ai/) and [Grammarly](https://www.grammarly.com/) to review and edit my writing. I also used AI to help prepare notes, draft parts of the reflection, run follow-up experiments and check the results.
