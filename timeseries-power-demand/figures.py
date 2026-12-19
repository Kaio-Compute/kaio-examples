"""The README's figures (light and dark PNGs in figures/) and the notebook's, from the splits, results/ and runs/.

python figures.py  writes every figure
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager, rc_context
from matplotlib.dates import DateFormatter, HourLocator
from matplotlib.figure import Figure

import prepare
import score

FIGURES, RUNS = Path("figures"), Path("runs")
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "shade": "#f3f3f3", "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "gray": "#b8b8b8"},
    "dark": {"surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "axis": "#474747",
             "shade": "#242424", "blue": "#338ced", "orange": "#e76624", "aqua": "#00a888", "gray": "#5e5e5e"},
}
NAMES = {"group_transformer": "S7 group transformer", "lstm_attention_group": "S8 S6 and S7 combined",
         "chronos2_finetune": "S4 Chronos-2 fine-tuned", "lstm_attention": "S6 small LSTM + attention",
         "lstm": "S1 LSTM", "lstm_small": "S5 small LSTM", "bilstm": "S2 BiLSTM",
         "chronos2_zeroshot": "S3 Chronos-2 zero-shot", "daily_naive": "S0 daily naive",
         "operator_forecast": "Operators' forecasts"}
COLOUR = {"group_transformer": "blue", "chronos2_finetune": "orange", "lstm": "aqua"}  # the rest are gray
AREA = "ERCO"  # ERCOT, Texas: the example forecast's area


def rc(t):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    return {"figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "text.color": t["ink"],
            "axes.labelcolor": t["muted"], "xtick.color": t["muted"], "ytick.color": t["muted"],
            "axes.edgecolor": t["axis"], "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.6,
            "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
            "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titlecolor": t["ink"],
            "font.family": [f for f in ("Segoe UI", "Helvetica Neue", "Arial") if f in fonts] or ["DejaVu Sans"],
            "font.size": 10, "lines.linewidth": 2, "legend.frameon": False, "legend.labelcolor": t["ink"]}


def colour(t, name):
    return t[COLOUR.get(name, "gray")]


@lru_cache
def data():
    a = prepare.arrays(prepare.load())
    return a, {s: score.targets(a, s) for s in ("val", "test")}


@lru_cache
def errors(name, split="test"):
    """MASE of each (day, area) forecast."""
    a, true = data()
    return score.per_day(np.load(score.RESULTS / f"{name}_{split}.npy"), true[split], a["mase_scale"])[0]


def splits(t):
    a, _ = data()
    total = np.where(np.isnan(a["demand"]).any(0), np.nan, np.nansum(a["demand"], 0))  # hours with every area
    daily = pd.Series(total / 1e3, a["times"]).resample("D").mean()
    fig = Figure(figsize=(9, 3))
    ax = fig.subplots()
    val, test = (pd.Timestamp(d, tz="UTC") for d in (prepare.VAL_FROM, prepare.TEST_FROM))
    for start, end, label in [(daily.index[0], val, "train"), (val, test, "val"), (test, daily.index[-1], "test")]:
        ax.axvspan(start, end, color={"train": t["surface"], "val": t["shade"], "test": t["grid"]}[label], lw=0)
        ax.text(start + (end - start) / 2, 1.02, label, transform=ax.get_xaxis_transform(), ha="center",
                color=t["muted"])
    ax.plot(daily.index, daily, color=t["blue"], lw=1.2)
    ax.set_ylabel("GW, all 49 areas, daily mean")
    ax.margins(x=0)
    return fig


def task(t):
    """One test forecast for ERCOT, on the day S7's error is its median there."""
    a, true = data()
    c = a["areas"].index(AREA)
    e = errors("group_transformer")[:, c]
    d = int(np.nanargmin(np.abs(e - np.nanmedian(e))))
    t0 = a["origins"]["test"][d]
    past, ahead = a["times"][t0 - prepare.CONTEXT:t0], a["times"][t0:t0 + prepare.HORIZON]
    fig = Figure(figsize=(10, 3.4))
    left, right = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [2.4, 1], "wspace": 0.06})
    left.plot(past, a["demand"][c, t0 - prepare.CONTEXT:t0] / 1e3, color=t["muted"], lw=1.2)
    left.set_title(f"Input: ERCOT's last 14 days ({prepare.CONTEXT} hours) and the calendar", color=t["ink"])
    left.set_ylabel("GW")
    left.margins(x=0)
    right.plot(ahead, true["test"][d, c] / 1e3, color=t["ink"], label="actual")
    for name in ("group_transformer", "chronos2_finetune", "lstm"):
        right.plot(ahead, np.load(score.RESULTS / f"{name}_test.npy")[d, c] / 1e3, color=colour(t, name),
                   label=NAMES[name])
    right.set_title(f"Output: the next 24 hours, {ahead[0]:%d %b %Y}")
    right.xaxis.set_major_locator(HourLocator(byhour=[0, 6, 12, 18]))
    right.xaxis.set_major_formatter(DateFormatter("%H:00"))
    right.set_xlabel("UTC")
    fig.legend(*right.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    right.margins(x=0)
    left.xaxis.set_major_formatter(DateFormatter("%d %b"))
    return fig


def results(t):
    rows = sorted(NAMES, key=lambda n: np.nanmean(errors(n)))
    stats = {n: score.bootstrap(errors(n)) for n in rows}
    fig = Figure(figsize=(8, 4.2))
    ax = fig.subplots()
    y = np.arange(len(rows))[::-1]
    for yi, n in zip(y, rows):
        m, lo, hi = stats[n]
        ax.barh(yi, m, height=0.62, color=colour(t, n))
        ax.plot([lo, hi], [yi, yi], color=t["ink"], lw=1)
        ax.text(hi + 0.01, yi, f"{m:.3f}", va="center", color=t["ink"], fontsize=9.5,
                fontweight="bold" if n == rows[0] else "normal")
    ax.set_yticks(y, [NAMES[n] for n in rows])
    ax.tick_params(axis="y", length=0, labelcolor=t["ink"])
    ax.set_xlabel("Test MASE, 2026: lower is better (lines: 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(s[2] for s in stats.values()) * 1.1)
    return fig


def curves(t):
    """Val MASE per epoch of the models trained from scratch, with fine-tuned Chronos-2's best as a line."""
    fig = Figure(figsize=(8, 3.8))
    ax = fig.subplots()
    for path in sorted(RUNS.glob("*/results/*_history.json")):
        name = path.name.removesuffix("_history.json")
        h = json.loads(path.read_text())
        epochs, val = [r["epoch"] for r in h], [r["val_mase"] for r in h]
        key = name in COLOUR
        ax.plot(epochs, val, color=colour(t, name), lw=2 if key else 1.3, zorder=3 if key else 2)
        best = int(np.argmin(val))
        if key:
            ax.plot(epochs[best], val[best], "o", ms=6, color=colour(t, name), mec=t["surface"], mew=1.5, zorder=4)
        ax.text(epochs[-1] + 0.3, val[-1], NAMES[name].split(" ")[0], va="center", fontsize=9,
                color=colour(t, name) if key else t["muted"])
    chronos = np.nanmean(errors("chronos2_finetune", "val"))
    ax.axhline(chronos, color=t["orange"], lw=1.5)
    ax.text(21.3, chronos, "S4, fine-tuned Chronos-2's best", va="bottom", ha="right", fontsize=9, color=t["orange"])
    ax.set_xlabel("epoch")
    ax.set_ylabel("val MASE, lower is better")
    ax.set_xlim(0.5, 21.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    return fig


def per_area(t):
    s4, s7 = (np.nanmean(errors(n), 0) for n in ("chronos2_finetune", "group_transformer"))
    fig = Figure(figsize=(5.2, 5))
    ax = fig.subplots()
    hi = max(s4.max(), s7.max()) * 1.05
    ax.plot([0, hi], [0, hi], color=t["axis"], lw=1)
    for won, c, label in [(s7 < s4, "blue", "S7 better"), (s7 >= s4, "orange", "S4 better")]:
        ax.scatter(s4[won], s7[won], s=36, color=t[c], edgecolor=t["surface"], linewidth=1.2, zorder=3,
                   label=f"{label}: {won.sum()} of {len(s4)} areas")
    ax.legend(loc="lower right")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("S4 Chronos-2 fine-tuned, test MASE")
    ax.set_ylabel("S7 group transformer, test MASE")
    return fig


def hard_days(t):
    """Test MASE on days grouped by how far demand moved from the day before (daily naive's error)."""
    names = ["daily_naive", "lstm", "lstm_attention", "chronos2_zeroshot", "chronos2_finetune", "lstm_attention_group",
             "group_transformer"]  # the (day, area) pairs all of these have, as in the notebook's checks
    ok = np.all([~np.isnan(errors(n)) for n in names], 0)
    dn = errors("daily_naive")
    lo, hi = np.quantile(dn[ok], [0.25, 0.75])
    groups = {"calmest quarter": dn <= lo, "middle half": (dn > lo) & (dn < hi), "hardest quarter": dn >= hi}
    shown = ["lstm", "chronos2_finetune", "group_transformer"]
    fig = Figure(figsize=(8, 3.4))
    ax = fig.subplots()
    width = 0.26
    for j, n in enumerate(shown):
        vals = [errors(n)[ok & sel].mean() for sel in groups.values()]
        x = np.arange(len(groups)) + (j - 1) * width
        ax.bar(x, vals, width=width - 0.03, color=colour(t, n), label=NAMES[n])
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5, color=t["ink"])
    ax.set_xticks(np.arange(len(groups)), list(groups))
    ax.tick_params(axis="x", length=0, labelcolor=t["ink"])
    ax.set_ylabel("test MASE, lower is better")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=9)
    return fig


FIGS = {"splits": splits, "task": task, "results": results, "curves": curves, "per_area": per_area,
        "hard_days": hard_days}


def plot(name, theme="light"):
    t = THEMES[theme]
    with rc_context(rc(t)):
        return FIGS[name](t)


def main():
    FIGURES.mkdir(exist_ok=True)
    for name in FIGS:
        for theme in THEMES:
            plot(name, theme).savefig(FIGURES / f"{name}-{theme}.png", dpi=200, bbox_inches="tight",
                                      facecolor=THEMES[theme]["surface"])
        print("wrote", name)


if __name__ == "__main__":
    main()
