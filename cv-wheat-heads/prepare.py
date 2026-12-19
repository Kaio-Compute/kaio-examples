"""Global Wheat Head Dataset 2021: field photos with every wheat head boxed, split into train, val and test.

python prepare.py  writes data/splits/{train,val,test}.parquet from the official GWHD 2021 release

Jobs call coco(), which writes the splits in RF-DETR's COCO layout from a Kaio dataset in datasets/, else data/splits/.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE, REVISION = "GlobalWheat/GWHD_2021", "976d2f12ca59bff731d3e54713d77bf9aa3bca03"  # the authors' own copy, CC BY 4.0
SPLITS = ("train", "val", "test")
VAL_SHARE, SEED = 0.2, 0
DATA = Path("data")
SPLIT_DIR = DATA / "splits"


def build():
    """Test is the official test set, other countries than the rest; official train and val go 80/20 by photo."""
    from huggingface_hub import snapshot_download
    source = Path(snapshot_download(SOURCE, repo_type="dataset", revision=REVISION, local_dir=DATA / "source"))
    read = lambda pattern: pd.concat([pd.read_parquet(p) for p in sorted(source.glob(f"data/{pattern}-*.parquet"))],
                                     ignore_index=True)
    rest = pd.concat([read("train"), read("validation")], ignore_index=True)
    order = np.random.default_rng(SEED).permutation(len(rest))
    n_val = round(VAL_SHARE * len(rest))
    splits = {"train": rest.iloc[np.sort(order[n_val:])], "val": rest.iloc[np.sort(order[:n_val])], "test": read("test")}
    return {name: tidy(d, name) for name, d in splits.items()}


def tidy(d, split):
    """One row per photo: its JPEG bytes, a stable id, where it was taken, and its boxes as [x, y, width, height]."""
    return pd.DataFrame({
        "image_id": [f"{split}_{i:05d}" for i in range(len(d))],
        "image": [x["bytes"] for x in d["image"]],
        "domain": d["domain"].to_numpy(), "country": d["country"].to_numpy(),
        "location": d["location"].to_numpy(), "development_stage": d["development_stage"].to_numpy(),
        "boxes": [np.stack(o["boxes"]).tolist() if len(o["boxes"]) else [] for o in d["objects"]],
    })


def find(name):
    """A split's parquet file: from a Kaio dataset in datasets/, else data/splits/."""
    for path in [*Path("datasets").glob(f"*/**/{name}.parquet"), SPLIT_DIR / f"{name}.parquet"]:
        if path.exists():
            return path
    raise FileNotFoundError(f"no {name}.parquet in datasets/ or {SPLIT_DIR}/: run python prepare.py")


def load(name):
    return pd.read_parquet(find(name))


def coco():
    """The splits as RF-DETR reads them: train/, valid/ and test/, each with its JPEGs and _annotations.coco.json."""
    out = Path(tempfile.gettempdir()) / "wheat-coco"  # a job returns what's in its folder, so not there
    for split, folder in zip(SPLITS, ("train", "valid", "test")):
        target = out / folder
        if (target / "_annotations.coco.json").exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        d = load(split)
        images, annotations = [], []
        for i, row in enumerate(d.itertuples()):
            (target / f"{row.image_id}.jpg").write_bytes(row.image)
            images.append({"id": i, "file_name": f"{row.image_id}.jpg", "width": 1024, "height": 1024})
            for x, y, w, h in (map(int, b) for b in row.boxes):
                annotations.append({"id": len(annotations), "image_id": i, "category_id": 1, "bbox": [x, y, w, h],
                                    "area": w * h, "iscrowd": 0})
        labels = {"images": images, "annotations": annotations,
                  "categories": [{"id": 1, "name": "wheat_head", "supercategory": "none"}]}
        tmp = target / "_annotations.coco.json.part"
        tmp.write_text(json.dumps(labels))
        tmp.replace(target / "_annotations.coco.json")
        print(json.dumps({"coco": folder, "photos": len(images), "heads": len(annotations)}), flush=True)
    return out


def main():
    splits = build()
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        tmp = SPLIT_DIR / f"{name}.parquet.part"
        d.to_parquet(tmp, index=False)
        tmp.replace(SPLIT_DIR / f"{name}.parquet")
        print(f"{name}: {len(d):,} photos, {d.boxes.map(len).sum():,} heads, {d.domain.nunique()} domains, "
              f"countries {sorted(d.country.unique())}")


if __name__ == "__main__":
    main()
