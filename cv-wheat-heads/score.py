"""Scores wheat-head detections as the Global Wheat Challenge 2021 did: Average Domain Accuracy (ADA).

Per photo, accuracy = TP / (TP + FP + FN): a head counts as found when a detection overlaps it with IoU of at least
0.5, each head matched once, most confident detection first. A photo with no heads and no detections scores 1. ADA is
the mean of the photos in each domain, then of the domains. 95% CIs resample photos within each domain.

python score.py val|test  scores every results/<model>_<split>.json at the confidence threshold that is best on val
"""
import json
import sys
from pathlib import Path

import numpy as np

import prepare

RESULTS = Path("results")
IOU = 0.5
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)
REFERENCE = "nano"  # S0


def iou(a, b):
    """IoU of every box in a against every box in b, both [x, y, width, height]: shape (len(a), len(b))."""
    a, b = (np.array(list(x), float).reshape(-1, 4) for x in (a, b))  # parquet stores boxes as arrays of arrays
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = np.clip(hi - lo, 0, None).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter)


def match(boxes, scores, heads, threshold):
    """The detections at or above threshold, most confident first; which of them found a head; which heads were found."""
    keep = np.asarray(scores) >= threshold
    boxes = np.asarray(boxes, float).reshape(-1, 4)[keep][np.argsort(-np.asarray(scores)[keep], kind="stable")]
    overlap, free, hit = iou(boxes, heads), np.ones(len(heads), bool), np.zeros(len(boxes), bool)
    for i, row in enumerate(overlap):
        candidates = np.where(free & (row >= IOU))[0]
        if len(candidates):
            free[candidates[np.argmax(row[candidates])]], hit[i] = False, True
    return boxes, hit, ~free


def accuracy(boxes, scores, heads, threshold):
    """One photo's TP / (TP + FP + FN) for the detections at or above threshold."""
    boxes, hit, found = match(boxes, scores, heads, threshold)
    if len(boxes) == 0 and len(found) == 0:
        return 1.0
    return hit.sum() / (len(boxes) + len(found) - hit.sum())


def per_photo(pred, truth, threshold):
    """Each photo's accuracy and count error (detections minus heads), in the split's order."""
    acc, count = [], []
    for image_id, heads in zip(truth.image_id, truth.boxes):
        p = pred[image_id]
        acc.append(accuracy(p["boxes"], p["scores"], heads, threshold))
        count.append(int((np.asarray(p["scores"]) >= threshold).sum()) - len(heads))
    return np.array(acc), np.array(count)


def ada(acc, domains):
    return float(np.mean([acc[domains == d].mean() for d in np.unique(domains)]))


def bootstrap(acc, domains, n=2000, seed=0):
    """ADA and its 95% CI, resampling photos within each domain."""
    rng = np.random.default_rng(seed)
    groups = [acc[domains == d] for d in np.unique(domains)]
    draws = [np.mean([g[rng.integers(0, len(g), len(g))].mean() for g in groups]) for _ in range(n)]
    return ada(acc, domains), *np.percentile(draws, [2.5, 97.5]).tolist()


def threshold_on_val(name):
    """The confidence threshold with the best val ADA."""
    pred, truth = json.loads((RESULTS / f"{name}_val.json").read_text()), prepare.load("val")
    domains = truth.domain.to_numpy()
    return max(THRESHOLDS, key=lambda t: ada(per_photo(pred, truth, t)[0], domains))


def table(split):
    truth = prepare.load(split)
    domains = truth.domain.to_numpy()
    rows = {}
    for path in sorted(RESULTS.glob(f"*_{split}.json")):
        name = path.name.removesuffix(f"_{split}.json")
        t = threshold_on_val(name)
        acc, count = per_photo(json.loads(path.read_text()), truth, t)
        rows[name] = (t, acc, count)
    print(f"{split}: {len(truth)} photos, {len(np.unique(domains))} domains")
    print(f"{'model':10} {'threshold':>9}  {'ADA [95% CI]':24} {'count error / photo':>19}  gap to {REFERENCE} [95% CI]")
    for name, (t, acc, count) in rows.items():
        m, lo, hi = bootstrap(acc, domains)
        gap = bootstrap(acc - rows[REFERENCE][1], domains) if REFERENCE in rows and name != REFERENCE else None
        print(f"{name:10} {t:9.2f}  {m:.3f} [{lo:.3f}, {hi:.3f}]    {np.abs(count).mean():19.1f}  "
              + (f"{gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}]" if gap else ""))


def demo():
    heads = [[0, 0, 10, 10], [20, 20, 10, 10]]
    assert accuracy([[0, 0, 10, 10], [20, 20, 10, 10]], [0.9, 0.8], heads, 0.5) == 1
    assert accuracy([[0, 0, 10, 10], [50, 50, 5, 5]], [0.9, 0.8], heads, 0.5) == 1 / 3  # 1 TP, 1 FP, 1 FN
    assert accuracy([[0, 0, 10, 10], [50, 50, 5, 5]], [0.9, 0.3], heads, 0.5) == 1 / 2  # the FP is under threshold
    assert accuracy([[1, 1, 10, 10], [0, 0, 10, 10]], [0.9, 0.8], heads[:1], 0.5) == 1 / 2  # one head, matched once
    assert accuracy([], [], [], 0.5) == 1 and accuracy([[0, 0, 5, 5]], [0.9], [], 0.5) == 0
    assert np.isclose(iou([[0, 0, 10, 10]], [[5, 0, 10, 10]])[0, 0], 50 / 150)
    assert accuracy([[0, 0, 10, 10]], [0.9], np.array([np.array([0, 0, 10, 10])], dtype=object), 0.5) == 1
    acc, domains = np.array([1.0, 0.0, 0.5, 0.5]), np.array(["a", "a", "b", "b"])
    assert ada(acc, domains) == 0.5 and bootstrap(acc, domains)[1] <= 0.5


if __name__ == "__main__":
    demo()
    if len(sys.argv) > 1:
        table(sys.argv[1])
