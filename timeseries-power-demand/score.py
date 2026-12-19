"""Scores day-ahead forecasts: MASE (the metric) and MAPE, with bootstrap 95% CIs over forecast days.

python score.py val|test  scores every results/<model>_<split>.npy, with each model's paired gap to the daily naive
"""
import sys
import warnings
from pathlib import Path

import numpy as np

import prepare

RESULTS = Path("results")
REFERENCE = "daily_naive"  # the stronger baseline: tomorrow repeats today


def targets(a, split):
    """The true demand (day, area, hour) in MW for each of the split's forecast origins."""
    o = a["origins"][split]
    return np.stack([a["demand"][:, t:t + prepare.HORIZON] for t in o])


def per_day(pred, true, scale):
    """Each (day, area) forecast's MAE over the hours with a reading, over the area's MASE scale; and its APE."""
    err = np.abs(pred - true)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a day with no readings scores NaN
        return np.nanmean(err, -1) / scale, np.nanmean(err / true, -1) * 100


def bootstrap(per_day_values, n=2000, seed=0):
    """Mean and 95% CI, resampling whole days, so a day's areas move together."""
    days = np.nanmean(per_day_values, 1)
    draws = np.random.default_rng(seed).integers(0, len(days), (n, len(days)))
    means = np.nanmean(days[draws], 1)
    return float(np.nanmean(days)), *np.percentile(means, [2.5, 97.5]).tolist()


def score(pred, true, scale):
    mase, ape = per_day(pred, true, scale)
    return {"mase": bootstrap(mase), "mape": bootstrap(ape)}


def table(split):
    a = prepare.arrays(prepare.load())
    true = targets(a, split)
    preds = {p.name.removesuffix(f"_{split}.npy"): np.load(p) for p in sorted(RESULTS.glob(f"*_{split}.npy"))}
    ref = per_day(preds[REFERENCE], true, a["mase_scale"])[0] if REFERENCE in preds else None
    print(f"{split}: {len(true)} days x {len(a['areas'])} areas")
    print(f"{'model':28} {'MASE [95% CI]':24} {'MAPE % [95% CI]':24} gap to {REFERENCE} [95% CI]")
    for name, pred in sorted(preds.items(), key=lambda kv: np.nanmean(per_day(kv[1], true, a["mase_scale"])[0])):
        s = score(pred, true, a["mase_scale"])
        gap = bootstrap(per_day(pred, true, a["mase_scale"])[0] - ref) if ref is not None else None
        fmt = lambda m, lo, hi: f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
        print(f"{name:28} {fmt(*s['mase']):24} {fmt(*s['mape']):24} {fmt(*gap) if gap else ''}")


def demo():
    true = np.full((10, 2, 24), 100.0)
    assert per_day(true, true, np.ones(2))[0].sum() == 0
    mase, ape = per_day(true + 10, true, np.array([10.0, 5.0]))
    assert np.allclose(mase[0], [1, 2]) and np.allclose(ape, 10)
    true[0, 0, :12] = np.nan  # hours without a reading are left out, not counted as errors
    assert np.allclose(per_day(true + 10, true, np.ones(2))[0][0, 0], 10)
    m, lo, hi = bootstrap(np.arange(20.0).reshape(10, 2))
    assert lo < m < hi and m == 9.5


if __name__ == "__main__":
    demo()
    if len(sys.argv) > 1:
        table(sys.argv[1])
