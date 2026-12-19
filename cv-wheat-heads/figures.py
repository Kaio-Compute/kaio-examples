"""The README's figures (light and dark PNGs in figures/) and the notebook's, from the splits, results/ and runs/.

python figures.py  writes every figure
"""
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

import prepare
import score

FIGURES, RUNS = Path("figures"), Path("runs")
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "medium": "#257de0", "nano": "#f47230", "seen": "#b8b8b8"},
    "dark": {"surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "axis": "#474747",
             "medium": "#338ced", "nano": "#e76624", "seen": "#5e5e5e"},
}
BOXES = {"found": "#338ced", "false alarm": "#ec4647", "missed": "#f2a600"}  # on photos, in both themes
NAMES = {"medium": "S1 RF-DETR Medium", "nano": "S0 RF-DETR Nano"}
NEW = ("Mexico", "Sudan", "US")  # test countries train never saw
WINNER = 0.700  # randomTeamName, the Global Wheat Challenge 2021's final leaderboard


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
def split(name):
    return prepare.load(name)


@lru_cache
def threshold(model):
    return score.threshold_on_val(model)


@lru_cache
def predictions(model, name):
    return json.loads((score.RESULTS / f"{model}_{name}.json").read_text())


@lru_cache
def scored(model, name):
    """Each photo's accuracy and count error, at the model's val threshold."""
    return score.per_photo(predictions(model, name), split(name), threshold(model))


def detections(t):
    """One test photo from each country train never saw: the one nearest the country's median accuracy."""
    test, (acc, _) = split("test"), scored("medium", "test")
    fig = Figure(figsize=(12, 4.9))
    fig.subplots_adjust(left=0, right=1, bottom=0.08, top=0.86)
    for ax, country in zip(fig.subplots(1, 3, gridspec_kw={"wspace": 0.04}), NEW):
        rows = np.where(test.country == country)[0]
        i = rows[np.argmin(np.abs(acc[rows] - np.median(acc[rows])))]
        row, p = test.iloc[i], predictions("medium", "test")[test.iloc[i].image_id]
        boxes, hit, found = score.match(p["boxes"], p["scores"], row.boxes, threshold("medium"))
        heads = np.asarray(row.boxes.tolist(), float).reshape(-1, 4)
        ax.imshow(Image.open(io.BytesIO(row.image)))
        for group, kind in [(boxes[hit], "found"), (boxes[~hit], "false alarm"), (heads[~found], "missed")]:
            for x, y, w, h in group:
                ax.add_patch(Rectangle((x, y), w, h, fill=False, color=BOXES[kind], lw=1.3))
        ax.set_title(f"{country}, {row.location.strip()}: accuracy {acc[i]:.2f}\n"
                     f"{found.sum()} of {len(heads)} heads found, {(~hit).sum()} false alarms")
        ax.axis("off")
    fig.legend([Line2D([], [], color=c, lw=3) for c in BOXES.values()],
               ["box on a head", "false alarm", "head missed"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0))
    return fig


def results(t):
    """Val and test ADA of each model, with test's 95% CI, against the challenge winner."""
    fig = Figure(figsize=(8, 2.6))
    ax = fig.subplots()
    for y, model in enumerate(["nano", "medium"]):
        val = score.ada(scored(model, "val")[0], split("val").domain.to_numpy())
        test, lo, hi = score.bootstrap(scored(model, "test")[0], split("test").domain.to_numpy())
        ax.plot([test, val], [y, y], color=t["axis"], lw=2, zorder=1)
        ax.plot([lo, hi], [y, y], color=t[model], lw=4, solid_capstyle="butt", zorder=2)
        ax.plot(test, y, "o", ms=10, color=t[model], mec=t["surface"], mew=1.5, zorder=3)
        ax.plot(val, y, "o", ms=10, mfc=t["surface"], mec=t[model], mew=2, zorder=3)
        ax.text(test, y + 0.22, f"test {test:.3f}", ha="center", fontsize=9, color=t["ink"])
        ax.text(val, y + 0.22, f"val {val:.3f}", ha="center", fontsize=9, color=t["muted"])
    ax.axvline(WINNER, color=t["muted"], lw=1.2)
    ax.text(WINNER + 0.004, 1.6, f"challenge winner, test {WINNER:.3f}", fontsize=9, color=t["muted"])
    ax.set_yticks([0, 1], [NAMES["nano"], NAMES["medium"]])
    ax.tick_params(axis="y", length=0, labelcolor=t["ink"])
    ax.set_ylim(-0.5, 1.75)
    ax.set_xlim(0.45, 0.9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ADA, higher is better (filled: test, with its 95% CI; hollow: val)")
    return fig


def per_session(t):
    """Test ADA in each of test's 18 sessions, Medium against Nano; (new) marks a country train never saw."""
    test = split("test")
    rows = []
    for d, g in test.groupby("domain", sort=False):
        idx = np.where(test.domain == d)[0]
        rows.append({"label": f"{g.country.iloc[0]}{' (new)' if g.country.iloc[0] in NEW else ''}, "
                              f"{g.location.iloc[0].strip().replace(',', ' ')}, {g.development_stage.iloc[0].lower()}: {d}",
                     "photos": len(g), **{m: scored(m, "test")[0][idx].mean() for m in NAMES}})
    rows = pd.DataFrame(rows).sort_values("medium")
    fig = Figure(figsize=(8, 6.2))
    ax = fig.subplots()
    y = np.arange(len(rows))
    ax.hlines(y, rows.nano, rows.medium, color=t["axis"], lw=2)
    for m in ("nano", "medium"):
        ax.plot(rows[m], y, "o", ms=7, color=t[m], mec=t["surface"], mew=1.2, label=NAMES[m])
    ax.set_yticks(y, rows.label)
    ax.tick_params(axis="y", length=0, labelcolor=t["ink"], labelsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test ADA in the session, higher is better")
    ax.legend(loc="lower right")
    return fig


def counts(t):
    """Heads found against heads there, per test photo, for Medium."""
    test, (_, error) = split("test"), scored("medium", "test")
    true = test.boxes.map(len).to_numpy()
    new = test.country.isin(NEW).to_numpy()
    fig = Figure(figsize=(5.4, 5))
    ax = fig.subplots()
    hi = max(true.max(), (true + error).max()) * 1.05
    ax.plot([0, hi], [0, hi], color=t["axis"], lw=1)
    for sel, c, label in [(~new, "seen", "countries in train"), (new, "medium", "countries train never saw")]:
        ax.scatter(true[sel], true[sel] + error[sel], s=14, color=t[c], alpha=0.7, lw=0,
                   label=f"{label}: off by {np.abs(error[sel]).mean():.1f} a photo")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("heads in the photo")
    ax.set_ylabel("heads RF-DETR Medium boxed")
    ax.legend(loc="upper left", fontsize=9)
    return fig


def curves(t):
    """Val mAP 50:95 of the weights' moving average after each epoch, from RF-DETR's metrics.csv."""
    fig = Figure(figsize=(8, 3.4))
    ax = fig.subplots()
    for m in ("nano", "medium"):
        path = sorted(RUNS.glob(f"*/models/{m}/metrics.csv"))[-1]
        val = pd.read_csv(path).dropna(subset=["val/ema_mAP_50_95"])
        epochs, mAP = val.epoch.to_numpy() + 1, val["val/ema_mAP_50_95"].to_numpy()
        best = int(np.argmax(mAP))
        ax.plot(epochs, mAP, color=t[m], label=NAMES[m])
        ax.plot(epochs[best], mAP[best], "o", ms=7, color=t[m], mec=t["surface"], mew=1.5)
        ax.annotate(f"best {mAP[best]:.3f}, epoch {epochs[best]}; stopped at {epochs[-1]}", (epochs[best], mAP[best]),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=t[m])
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mAP 50:95")
    ax.legend(loc="lower right")
    return fig


FIGS = {"detections": detections, "results": results, "per_session": per_session, "counts": counts,
        "curves": curves}


def plot(name, theme="light"):
    t = THEMES[theme]
    with rc_context(rc(t)):
        return FIGS[name](t)


def main():
    FIGURES.mkdir(exist_ok=True)
    for name in FIGS:
        photo = name == "detections"  # JPEG: a tenth of the PNG's size
        for theme in THEMES:
            plot(name, theme).savefig(FIGURES / f"{name}-{theme}.{'jpg' if photo else 'png'}", dpi=150 if photo else 200,
                                      bbox_inches="tight", facecolor=THEMES[theme]["surface"],
                                      pil_kwargs={"quality": 88} if photo else None)
        print("wrote", name)


if __name__ == "__main__":
    main()
