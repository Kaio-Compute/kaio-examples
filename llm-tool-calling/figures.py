"""The README's figures (light and dark PNGs in figures/) and the notebook's, from the splits, results/ and runs/.

python figures.py  writes every figure
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure

import prepare
import score

FIGURES, LOG = Path("figures"), Path("runs/tool-calling/logs/algo-1/stdout.log")
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "lora": "#257de0", "zeroshot": "#f47230", "seen": "#b8b8b8"},
    "dark": {"surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "axis": "#474747",
             "lora": "#338ced", "zeroshot": "#e76624", "seen": "#5e5e5e"},
}
NAMES = {"lora": "S1 with LoRA", "zeroshot": "S0 as released"}
MISSES = ("no readable call", "wrong functions", "right functions,\nan argument differs")


def rc(t):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    return {"figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "text.color": t["ink"],
            "axes.labelcolor": t["muted"], "xtick.color": t["muted"], "ytick.color": t["muted"],
            "axes.edgecolor": t["axis"], "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.6,
            "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
            "axes.titlelocation": "left", "axes.titlesize": 10.5, "axes.titlecolor": t["ink"],
            "font.family": [f for f in ("Segoe UI", "Helvetica Neue", "Arial") if f in fonts] or ["DejaVu Sans"],
            "font.size": 10, "lines.linewidth": 2, "legend.frameon": False, "legend.labelcolor": t["ink"]}


@lru_cache
def scored(model, split):
    """Each answered request's (exact match, well-formed, right functions)."""
    outputs = score.read(score.RESULTS / f"{model}_{split}.jsonl")
    truth = prepare.load(split)
    return score.per_example(outputs, truth[truth.id.isin(outputs.keys())])


def results(t):
    """Val and test exact match of each model, with test's 95% CI."""
    fig = Figure(figsize=(8, 2.4))
    ax = fig.subplots()
    for y, model in enumerate(["zeroshot", "lora"]):
        val = scored(model, "val")[:, 0].mean()
        test, lo, hi = score.bootstrap(scored(model, "test")[:, 0])
        ax.plot([test, val], [y, y], color=t["axis"], lw=2, zorder=1)
        ax.plot([lo, hi], [y, y], color=t[model], lw=4, solid_capstyle="butt", zorder=2)
        ax.plot(test, y, "o", ms=10, color=t[model], mec=t["surface"], mew=1.5, zorder=3)
        ax.plot(val, y, "o", ms=10, mfc=t["surface"], mec=t[model], mew=2, zorder=3)
        ax.text(test - 0.004, y + 0.22, f"test {test:.3f}", ha="right", fontsize=9, color=t["ink"])
        ax.text(val + 0.004, y + 0.22, f"val {val:.3f}", ha="left", fontsize=9, color=t["muted"])
    ax.set_yticks([0, 1], [NAMES["zeroshot"], NAMES["lora"]])
    ax.tick_params(axis="y", length=0, labelcolor=t["ink"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlim(0.55, 0.95)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("exact match, higher is better (filled: test, with its 95% CI; hollow: val)")
    return fig


def misses(t):
    """Test requests each model got wrong, by what went wrong."""
    fig = Figure(figsize=(8, 2.8))
    ax = fig.subplots()
    y, h = np.arange(len(MISSES)), 0.36
    for k, model in enumerate(["zeroshot", "lora"]):
        r = scored(model, "test")
        counts = [(r[:, 1] == 0).sum(), ((r[:, 1] == 1) & (r[:, 2] == 0)).sum(), ((r[:, 2] == 1) & (r[:, 0] == 0)).sum()]
        bars = ax.barh(y + (k - 0.5) * h * 1.1, counts, h, color=t[model], label=NAMES[model])
        ax.bar_label(bars, padding=4, fontsize=9, color=t["ink"])
    ax.set_yticks(y, MISSES)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelcolor=t["ink"])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    ax.set_xlabel("test requests answered wrong, of 1,000")
    ax.legend(loc="upper right")
    return fig


def curves(t):
    """S1's train and val loss at each val-loss check, from the job's log."""
    steps = [json.loads(line[line.index("{"):]) for line in LOG.read_text(encoding="utf-8").splitlines()
             if '{"model": "lora", "step"' in line]
    step = [s["step"] for s in steps]
    best = int(np.argmin([s["val_loss"] for s in steps]))
    fig = Figure(figsize=(8, 3.2))
    ax = fig.subplots()
    ax.plot(step, [s["train_loss"] for s in steps], color=t["seen"], label="train loss, the last 50 steps")
    ax.plot(step, [s["val_loss"] for s in steps], color=t["lora"], label="val loss, 500 val requests")
    ax.plot(step[best], steps[best]["val_loss"], "o", ms=7, color=t["lora"], mec=t["surface"], mew=1.5)
    ax.annotate(f"best, step {step[best]}: kept", (step[best], steps[best]["val_loss"]), xytext=(0, -16),
                textcoords="offset points", ha="center", fontsize=9, color=t["lora"])
    drop = next(step[i - 1] for i, s in enumerate(steps) if s["lr"] < steps[0]["lr"])  # cut after that check
    ax.axvline(drop, color=t["axis"], lw=1)
    ax.text(drop + 4, ax.get_ylim()[1], "learning rate x0.3", va="top", fontsize=9, color=t["muted"])
    ax.set_xlabel(f"training step (stopped early at {step[-1]} of {steps[0]['of']})")
    ax.set_ylabel("loss")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.85))
    return fig


FIGS = {"results": results, "misses": misses, "curves": curves}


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
