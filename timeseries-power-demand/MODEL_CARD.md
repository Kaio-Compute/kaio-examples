---
license: mit
pipeline_tag: time-series-forecasting
datasets:
- kaio-compute/us-grid-demand-hourly
tags:
- time-series-forecasting
- pytorch
- energy
- electricity
---

# Group transformer: next-day hourly demand for 49 US grid areas

A 228,888-parameter transformer that forecasts the next 24 hours of electricity demand for 49 US grid areas at once. It was trained from scratch on one T4 GPU on [Kaio](https://kaion5.com), in 16 minutes for $0.21, as S7 of the time-series example in [Kaio Examples](https://github.com/Kaio-Compute/kaio-examples/tree/dev/timeseries-power-demand).

| | |
| --- | --- |
| **Input** | Per area, the last 336 hours (14 days) of demand with 7 calendar features (336 × 8), and the calendar for the 24 hours ahead (24 × 7) |
| **Predicts** | Demand in MW for each of the next 24 hours, for all 49 areas: a 49 × 24 forecast, made each day at 00:00 UTC |
| **Data** | [kaio-compute/us-grid-demand-hourly](https://huggingface.co/datasets/kaio-compute/us-grid-demand-hourly), from EIA-930, January 2022 to November 2026 |
| **Metric** | MASE, lower is better: mean absolute error over a weekly-naive forecast's error on train |

## Scores

Test is January to November 2026, scored once; val picked the epoch.

| Model | Test MASE [95% CI] | Test MAPE |
| --- | --- | --- |
| **This model** | **0.416** [0.409, 0.424] | 4.5% |
| Chronos-2, fine-tuned | 0.435 [0.427, 0.445] | 4.4% |
| LSTM, 285k parameters | 0.471 [0.462, 0.481] | 4.8% |
| Tomorrow repeats today | 0.671 [0.652, 0.691] | 6.7% |
| The grid operators' own day-ahead forecasts | 0.785 [0.772, 0.800] | 7.8% |

It beats fine-tuned Chronos-2 in 44 of the 49 areas, and the LSTM in all 49.

## How it works

- **A token a day:** each area's 14 days become 14 tokens, each window scaled on its own.
- **Attention two ways:** across each area's days, then across the 49 areas on each day, so one grid's last days inform another's.
- **Code:** the `GroupForecaster` class in the example's [`train.py`](https://github.com/Kaio-Compute/kaio-examples/blob/dev/timeseries-power-demand/train.py); its layers are in [PIPELINE.md](https://github.com/Kaio-Compute/kaio-examples/blob/dev/timeseries-power-demand/PIPELINE.md#s7-group-transformer).

## Use

The weights need the example's code, which builds the model and scales the inputs:

```bash
git clone https://github.com/Kaio-Compute/kaio-examples && cd kaio-examples/timeseries-power-demand
pip install -r requirements-local.txt
hf download kaio-compute/us-grid-demand-hourly --repo-type dataset --include "*.parquet" --local-dir data/splits
hf download kaio-compute/group-transformer-us-grid-demand group_transformer.pt --local-dir models
```

```python
import torch

import prepare
import score
import train

if __name__ == "__main__":
    a = prepare.arrays(prepare.load())
    model = train.build("group_transformer", len(a["areas"])).to(train.DEVICE)
    model.load_state_dict(torch.load("models/group_transformer.pt", map_location=train.DEVICE, weights_only=True))
    pred = train.forecast(model, a, "test", train.loader(a, "test", together=True))  # MW: (days, areas, 24 hours)
    print(score.score(pred, score.targets(a, "test"), a["mase_scale"])["mase"])  # 0.416 and its 95% CI
```

## Training

- **Data:** every forecast start in train (January 2022 to mid-March 2025), all 49 areas at once, 10 starts a step.
- **Settings:** AdamW at 1e-3, L1 loss on each area's scaled demand, `ReduceLROnPlateau` on val MASE, up to 20 epochs. The best val MASE (0.357) came at epoch 19, 47 seconds an epoch.
- **Limits:** one training run, so the CIs cover days, not seeds. It has no weather inputs; the operators' forecasts do.

## Licence

MIT. EIA data is in the public domain.
