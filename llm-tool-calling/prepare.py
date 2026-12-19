"""xLAM function calling 60k: a user's request, the tools on offer, and the calls that answer it, split three ways.

python prepare.py  writes data/splits/{train,val,test}.parquet from Salesforce/xlam-function-calling-60k

Jobs call load(), which reads a Kaio dataset in datasets/, else data/splits/, and chat(), which turns a row into Qwen's
tool format.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "Salesforce/xlam-function-calling-60k"  # gated: accept its terms on Hugging Face once; CC BY 4.0
REVISION = "26d14ebfe18b1f7b524bd39b404b50af5dc97866"
SPLITS = ("train", "val", "test")
TEST_SIZE, VAL_SHARE, SEED = 3000, 0.2, 0
DATA = Path("data")
SPLIT_DIR = DATA / "splits"


def build():
    """Test is 3,000 examples drawn first; the rest go 80/20 into train and val. All at random, seed 0."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(SOURCE, "xlam_function_calling_60k.json", repo_type="dataset", revision=REVISION,
                           local_dir=DATA / "source")
    d = pd.DataFrame(json.loads(Path(path).read_text(encoding="utf-8")))[["id", "query", "tools", "answers"]]
    order = np.random.default_rng(SEED).permutation(len(d))
    test, rest = order[:TEST_SIZE], order[TEST_SIZE:]
    n_val = round(VAL_SHARE * len(rest))
    parts = {"train": rest[n_val:], "val": rest[:n_val], "test": test}
    return {name: d.iloc[np.sort(idx)].reset_index(drop=True) for name, idx in parts.items()}


def find(name):
    """A split's parquet file: from a Kaio dataset in datasets/, else data/splits/."""
    for path in [*Path("datasets").glob(f"*/**/{name}.parquet"), SPLIT_DIR / f"{name}.parquet"]:
        if path.exists():
            return path
    raise FileNotFoundError(f"no {name}.parquet in datasets/ or {SPLIT_DIR}/: run python prepare.py")


def load(name):
    return pd.read_parquet(find(name))


def sample(name, n):
    """A fixed sample of a split: the same n rows on every run."""
    d = load(name)
    return d.iloc[np.sort(np.random.default_rng(SEED).permutation(len(d))[:n])].reset_index(drop=True)


def chat(row, answer=True):
    """(messages, tools) in the OpenAI form Qwen's chat template reads; the answer is the assistant's tool calls."""
    tools = [{"type": "function", "function": {
        "name": t["name"], "description": t["description"],
        "parameters": {"type": "object", "properties": t["parameters"]}}} for t in json.loads(row.tools)]
    messages = [{"role": "user", "content": row.query}]
    if answer:
        calls = [{"type": "function", "function": c} for c in json.loads(row.answers)]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
    return messages, tools


def main():
    splits = build()
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        tmp = SPLIT_DIR / f"{name}.parquet.part"
        d.to_parquet(tmp, index=False)
        tmp.replace(SPLIT_DIR / f"{name}.parquet")
        calls = d.answers.map(lambda a: len(json.loads(a)))
        print(f"{name}: {len(d):,} examples, {calls.mean():.2f} calls each, up to {calls.max()}")


def demo():
    row = pd.Series({"query": "Weather in Paris?", "answers": '[{"name": "weather", "arguments": {"city": "Paris"}}]',
                     "tools": '[{"name": "weather", "description": "Now", "parameters": {"city": {"type": "str"}}}]'})
    messages, tools = chat(row)
    assert tools[0]["function"]["parameters"]["properties"] == {"city": {"type": "str"}}
    assert messages[1]["tool_calls"][0]["function"] == {"name": "weather", "arguments": {"city": "Paris"}}
    assert len(chat(row, answer=False)[0]) == 1


if __name__ == "__main__":
    demo()
    main()
