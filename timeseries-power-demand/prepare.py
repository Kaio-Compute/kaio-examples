"""Hourly electricity demand of 49 US grid areas, 2022 to November 2026, split by time into train, val and test.

python prepare.py  builds data/splits/{train,val,test}.parquet from the EIA-930 hourly files

Jobs read the splits with load(): from a Kaio dataset in datasets/, else data/splits/.
"""
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

EIA = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{}.csv"
FILES = [f"{y}_{h}" for y in range(2022, 2027) for h in ("Jan_Jun", "Jul_Dec")]
START, END = "2022-01-01", "2026-12-01"  # whole months, UTC
VAL_FROM = "2025-03-15"  # the last 20% of the days before the test period
TEST_FROM = "2026-01-01"  # 2026: after Chronos-2's release (October 2025), so never in its pretraining
MAX_MISSING, MIN_MEAN_MW = 0.01, 100  # an area is kept with demand in 99% of hours, averaging at least 100 MW
SPLITS = ("train", "val", "test")
CONTEXT, HORIZON = 336, 24  # every model sees the last 14 days and forecasts the next 24 hours
DATA = Path("data")
SPLIT_DIR = DATA / "splits"
TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def download(name):
    path = DATA / "raw" / f"EIA930_BALANCE_{name}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(EIA.format(name), path.with_suffix(".part"))  # nosec B310: a fixed https URL
        path.with_suffix(".part").replace(path)
    return path


def read(path):
    cols = {"Balancing Authority": "area", "UTC Time at End of Hour": "utc_end",
            "Local Time at End of Hour": "local_end", "Demand (MW) (Adjusted)": "demand",
            "Demand Forecast (MW)": "operator_forecast"}
    df = pd.read_csv(path, usecols=list(cols), thousands=",", dtype=str).rename(columns=cols)
    hour = pd.Timedelta(hours=1)
    return pd.DataFrame({
        "area": df.area,
        "timestamp": pd.to_datetime(df.utc_end, format=TIME_FORMAT, utc=True) - hour,  # the hour's start
        "local_time": pd.to_datetime(df.local_end, format=TIME_FORMAT) - hour,
        "demand": pd.to_numeric(df.demand, errors="coerce"),
        "operator_forecast": pd.to_numeric(df.operator_forecast, errors="coerce"),
    })


def build():
    """One row per area and hour: demand in MW (NaN where EIA has none, or zero or less), the operator's own
    day-ahead forecast of it (the same), and the hour in local time."""
    with ThreadPoolExecutor(len(FILES)) as pool:
        df = pd.concat(pool.map(read, pool.map(download, FILES)), ignore_index=True)
    hours = pd.date_range(START, END, freq="h", inclusive="left", tz="UTC")
    df = df[df.timestamp.isin(hours)].drop_duplicates(["area", "timestamp"])
    df["demand"] = df.demand.where(df.demand > 0)
    df["operator_forecast"] = df.operator_forecast.where(df.operator_forecast > 0)
    stats = df.groupby("area").demand.agg(["count", "mean"])
    areas = sorted(stats.index[(stats["count"] >= (1 - MAX_MISSING) * len(hours)) & (stats["mean"] >= MIN_MEAN_MW)])
    full = pd.MultiIndex.from_product([areas, hours], names=["area", "timestamp"])
    df = df.set_index(["area", "timestamp"]).reindex(full).reset_index()
    offset = (df.local_time - df.timestamp.dt.tz_localize(None)).groupby(df.area).transform(lambda s: s.ffill().bfill())
    df["local_time"] = df.timestamp.dt.tz_localize(None) + offset  # hours EIA left out get their neighbours' offset
    return df.astype({"demand": "float32", "operator_forecast": "float32"})


def split(df):
    """By time, never shuffled: test is 2026; the years before it go 80/20 into train and val."""
    t = df["timestamp"]
    return {"train": df[t < VAL_FROM], "val": df[(t >= VAL_FROM) & (t < TEST_FROM)], "test": df[t >= TEST_FROM]}


def find(name):
    """A split's parquet file: from a Kaio dataset in datasets/, else data/splits/."""
    for path in [*Path("datasets").glob(f"*/**/{name}.parquet"), SPLIT_DIR / f"{name}.parquet"]:
        if path.exists():
            return path
    raise FileNotFoundError(f"no {name}.parquet in datasets/ or {SPLIT_DIR}/: run python prepare.py")


def load():
    """All three splits in time order, with a split column; a model's inputs may reach back into an earlier split."""
    return pd.concat([pd.read_parquet(find(s)).assign(split=s) for s in SPLITS], ignore_index=True)


def calendar(local_time):
    """Hour of day, day of week and day of year as sine and cosine pairs, and a US federal holiday flag, all in the
    area's local time: known for any future hour."""
    t = pd.DatetimeIndex(local_time)
    parts = [(t.hour, 24), (t.day_of_week, 7), (t.day_of_year - 1, 365.25)]
    cyc = [f(2 * np.pi * np.asarray(v) / p) for v, p in parts for f in (np.sin, np.cos)]
    days = holidays.US(years=range(t.year.min(), t.year.max() + 1))
    return np.stack([*cyc, np.isin(t.date, list(days)).astype(float)], -1).astype("float32")


def arrays(df):
    """The series as (area, hour) arrays, train-only stats, and each split's forecast origins (00:00 UTC)."""
    wide = df.pivot(index="timestamp", columns="area", values="demand")
    areas, times = list(wide.columns), wide.index
    local = df.pivot(index="timestamp", columns="area", values="local_time")[areas]
    demand = wide.to_numpy().T
    operator = df.pivot(index="timestamp", columns="area", values="operator_forecast")[areas].to_numpy().T
    train = np.asarray(times < VAL_FROM)
    split_of = df.drop_duplicates("timestamp").set_index("timestamp")["split"].reindex(times).to_numpy()
    origins = {s: np.flatnonzero((split_of == s) & (times.hour == 0)) for s in SPLITS}
    origins = {s: o[(o >= CONTEXT) & (o + HORIZON <= len(times))] for s, o in origins.items()}
    weekly_diff = np.abs(demand[:, 168:] - demand[:, :-168])[:, train[168:]]
    return {
        "areas": areas, "times": times, "demand": demand, "operator_forecast": operator, "origins": origins,
        "calendar": np.stack([calendar(local[a].to_numpy()) for a in areas]),  # (area, hour, 7)
        "mean": np.nanmean(demand[:, train], 1), "std": np.nanstd(demand[:, train], 1),
        "mase_scale": np.nanmean(weekly_diff, 1),  # each area's weekly-naive error on train: MASE's denominator
    }


def ffill(x):
    """Carry the last reading forward along the last axis, so inputs never use a later reading."""
    idx = np.where(np.isnan(x), 0, np.arange(x.shape[-1]))
    np.maximum.accumulate(idx, axis=-1, out=idx)
    return np.take_along_axis(x, idx, -1)


def main():
    splits = split(build())
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        tmp = SPLIT_DIR / f"{name}.parquet.part"
        d.to_parquet(tmp, index=False)
        tmp.replace(SPLIT_DIR / f"{name}.parquet")
        print(f"{name}: {d.area.nunique()} areas, {len(d):,} rows, {d.timestamp.min():%Y-%m-%d} to "
              f"{d.timestamp.max():%Y-%m-%d}, {d.demand.isna().mean():.2%} of hours without demand")


def demo():
    x = np.array([[1, np.nan, np.nan, 4, np.nan]])
    assert np.array_equal(ffill(x), [[1, 1, 1, 4, 4]])
    days = len(pd.date_range(START, TEST_FROM, freq="D", inclusive="left"))
    assert round(len(pd.date_range(START, VAL_FROM, freq="D", inclusive="left")) / days, 2) == 0.80
    cal = calendar(pd.to_datetime(["2026-11-26 13:00", "2026-11-27 13:00"]))  # Thanksgiving, then the day after
    assert cal[:, -1].tolist() == [1, 0] and np.allclose(cal[0, :2], [np.sin(2 * np.pi * 13 / 24), np.cos(2 * np.pi * 13 / 24)])


if __name__ == "__main__":
    demo()
    main()
