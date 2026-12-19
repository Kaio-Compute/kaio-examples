---
license: other
license_name: public-domain
license_link: https://www.eia.gov/about/copyrights_reuse.php
pretty_name: US grid demand, hourly, 2022 to November 2026
task_categories:
- time-series-forecasting
tags:
- energy
- electricity
- eia-930
size_categories:
- 1M<n<10M
configs:
- config_name: default
  data_files:
  - split: train
    path: train.parquet
  - split: val
    path: val.parquet
  - split: test
    path: test.parquet
---

# US grid demand, hourly, 2022 to November 2026

Hourly electricity demand of 49 US grid areas (balancing authorities), split by time into train, val and test. It is the data of the time-series example in [Kaio Examples](https://github.com/Kaio-Compute/kaio-examples), where LSTMs, a group transformer and Chronos-2 forecast the next 24 hours.

**Source:** the U.S. Energy Information Administration's [EIA-930 Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/), six-month balance files, columns `Demand (MW) (Adjusted)` and `Demand Forecast (MW)`. EIA data is in the public domain; please cite EIA as the source.

**Rows:** one per area and hour.

| Column | Type | What |
| --- | --- | --- |
| `area` | string | The balancing authority's EIA code, e.g. `PJM`, `ERCO` |
| `timestamp` | timestamp (UTC) | The start of the hour |
| `local_time` | timestamp | The same hour in the area's local time |
| `demand` | float32 | Demand in MW; missing where EIA has none, or zero or less |
| `operator_forecast` | float32 | The area's own day-ahead forecast of that hour's demand, as reported to EIA; missing the same way |

**Areas:** the 49 with demand in at least 99% of hours and an average of at least 100 MW.

**Splits:** by time, never shuffled.

| Split | From | To | Rows |
| --- | --- | --- | --- |
| train | 2022-01-01 | 2025-03-14 | 1,374,744 |
| val | 2025-03-15 | 2025-12-31 | 343,392 |
| test | 2026-01-01 | 2026-11-30 | 392,784 |

Test is 2026, after Chronos-2's release, so it can't be in that model's pretraining. The days before it go 80/20 into train and val.

**Download** into the example's `data/splits/`, in place of running `prepare.py`:

```bash
hf download kaio-compute/us-grid-demand-hourly --repo-type dataset --include "*.parquet" --local-dir data/splits
```

**Built by** [`prepare.py`](https://github.com/Kaio-Compute/kaio-examples/blob/dev/timeseries-power-demand/prepare.py) in the example's folder.
