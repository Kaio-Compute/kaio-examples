"""Scores tool calls: an answer is right when it makes exactly the true calls, the same names with the same arguments.

Order doesn't matter; repeats do. Values compare as Qwen's format carries them: as text, read back as JSON where they
parse, so "5" and 5 are the same. Also reported: the share of answers that are well-formed calls, and of those with
the right functions named. 95% CIs resample examples.

python score.py val|test  scores every results/<model>_<split>.jsonl
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

import prepare

RESULTS = Path("results")
REFERENCE = "zeroshot"  # S0
CALL = re.compile(r"<tool_call>\s*<function=(?P<name>[^>\n]*)>\n?(?P<body>.*?)</function>\s*</tool_call>", re.DOTALL)
PARAMETER = re.compile(r"<parameter=(?P<key>[^>\n]*)>\n(?P<value>.*?)\n</parameter>", re.DOTALL)


def value(v):
    """A value as it reads back from Qwen's text format."""
    text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    try:
        return json.loads(text)
    except ValueError:
        return text


def parse(text):
    """The calls in a model's reply, as [{name, arguments}]; None when it has no well-formed call."""
    calls = [{"name": m["name"].strip(), "arguments": {p["key"]: value(p["value"]) for p in PARAMETER.finditer(m["body"])}}
             for m in CALL.finditer(text)]
    return calls or None


def canonical(calls):
    return sorted(json.dumps({"name": c["name"], "arguments": {k: value(v) for k, v in c["arguments"].items()}},
                             sort_keys=True, ensure_ascii=False) for c in calls)


def per_example(outputs, truth):
    """Each example's (exact match, well-formed, right functions), in the split's order."""
    rows = []
    for id_, answers in zip(truth.id, truth.answers):
        calls, true = parse(outputs[id_]), json.loads(answers)
        rows.append((calls is not None and canonical(calls) == canonical(true), calls is not None,
                     calls is not None and sorted(c["name"] for c in calls) == sorted(c["name"] for c in true)))
    return np.array(rows, dtype=float)


def bootstrap(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    draws = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), *np.percentile(draws, [2.5, 97.5]).tolist()


def read(path):
    return {r["id"]: r["output"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def table(split):
    rows = {}
    for path in sorted(RESULTS.glob(f"*_{split}.jsonl")):
        outputs = read(path)
        truth = prepare.load(split)
        truth = truth[truth.id.isin(outputs.keys())]  # val and test are scored on fixed samples
        rows[path.name.removesuffix(f"_{split}.jsonl")] = per_example(outputs, truth)
    print(f"{split}: {', '.join(f'{k} on {len(v):,}' for k, v in rows.items())} examples")
    print(f"{'model':10} {'exact match [95% CI]':24} {'well-formed':>11} {'right functions':>15}  gap to {REFERENCE} [95% CI]")
    for name, r in rows.items():
        m, lo, hi = bootstrap(r[:, 0])
        same = REFERENCE in rows and name != REFERENCE and len(rows[REFERENCE]) == len(r)
        gap = bootstrap(r[:, 0] - rows[REFERENCE][:, 0]) if same else None
        print(f"{name:10} {m:.3f} [{lo:.3f}, {hi:.3f}]     {r[:, 1].mean():11.3f} {r[:, 2].mean():15.3f}  "
              + (f"{gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}]" if gap else ""))


def demo():
    reply = ("<think>\n\n</think>\n\n<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n"
             "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=time>\n"
             "</function>\n</tool_call><|im_end|>")
    calls = parse(reply)
    assert calls == [{"name": "weather", "arguments": {"city": "Paris", "days": 3}}, {"name": "time", "arguments": {}}]
    true = [{"name": "time", "arguments": {}}, {"name": "weather", "arguments": {"days": "3", "city": "Paris"}}]
    assert canonical(calls) == canonical(true)  # order and "3" vs 3 don't matter
    assert canonical(calls) != canonical(true[1:]) and parse("I can't help with that.") is None
    assert canonical([{"name": "f", "arguments": {"xs": [1, 2]}}]) == canonical(
        parse("<tool_call>\n<function=f>\n<parameter=xs>\n[1, 2]\n</parameter>\n</function>\n</tool_call>"))
    assert bootstrap(np.array([1.0, 0.0, 1.0, 1.0]))[0] == 0.75


if __name__ == "__main__":
    demo()
    if len(sys.argv) > 1:
        table(sys.argv[1])
