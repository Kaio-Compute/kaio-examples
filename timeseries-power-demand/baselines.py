"""S0 baselines, nothing learned: tomorrow repeats today (daily naive) or the same day last week (weekly naive).
Also the published bar: each grid operator's own day-ahead forecast, as reported to EIA.

python baselines.py  writes results/{daily_naive,weekly_naive,operator_forecast}_{val,test}.npy
"""
import numpy as np

import prepare
from score import RESULTS


def naive(a, split, lag):
    """Each hour's forecast is the demand `lag` hours earlier, carried forward over missing readings."""
    demand = prepare.ffill(a["demand"])
    return np.stack([demand[:, t - lag:t - lag + prepare.HORIZON] for t in a["origins"][split]])


def main():
    a = prepare.arrays(prepare.load())
    RESULTS.mkdir(exist_ok=True)
    for split in ("val", "test"):
        for name, lag in (("daily_naive", 24), ("weekly_naive", 168)):
            np.save(RESULTS / f"{name}_{split}.npy", naive(a, split, lag).astype("float32"))
        operator = np.stack([a["operator_forecast"][:, t:t + prepare.HORIZON] for t in a["origins"][split]])
        np.save(RESULTS / f"operator_forecast_{split}.npy", operator.astype("float32"))
    print("wrote", sorted(p.name for p in RESULTS.glob("*.npy")))


if __name__ == "__main__":
    main()
