---
license: cc-by-4.0
pretty_name: Wheat heads, GWHD 2021, split for training
task_categories:
- object-detection
tags:
- agriculture
- wheat
- gwhd
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.parquet
  - split: val
    path: val.parquet
  - split: test
    path: test.parquet
---

# Wheat heads: GWHD 2021, split for training

Field photos of wheat, every head boxed, split into train, val and test. It is the data of the computer-vision example in [Kaio Examples](https://github.com/Kaio-Compute/kaio-examples), where RF-DETR learns to find and count wheat heads.

**Source:** the [Global Wheat Head Dataset 2021](https://doi.org/10.5281/zenodo.5092309) (David et al., 2021), from its authors' copy [GlobalWheat/GWHD_2021](https://huggingface.co/datasets/GlobalWheat/GWHD_2021). CC BY 4.0.

**Rows:** one per photo, 1024 × 1024 pixels.

| Column | Type | What |
| --- | --- | --- |
| `image_id` | string | Our id, such as `train_00042` |
| `image` | image | The photo, JPEG |
| `domain` | string | The session it was taken in: one place, one date |
| `country`, `location`, `development_stage` | string | Where, and how ripe the wheat was |
| `boxes` | list of [x, y, width, height] | Each wheat head, in pixels; empty when a photo has none |

**Splits:**

| Split | Photos | Heads | Countries |
| --- | --- | --- | --- |
| train | 4,105 | 166,644 | Australia, Belgium, Canada, China, France, Japan, Norway, Switzerland, UK |
| val | 1,026 | 41,354 | the same |
| test | 1,381 | 67,373 | Australia, China, Japan, Mexico, Sudan, US |

- **Test** is the official GWHD 2021 test set: 18 sessions, none of them in train or val.
- **Train and val** are the official train and validation sets together, split 80/20 at random by photo (seed 0).

**Download** into the example's `data/splits/`, in place of running `prepare.py`:

```bash
hf download kaio-compute/gwhd-2021-splits --repo-type dataset --include "*.parquet" --local-dir data/splits
```

**Built by** [`prepare.py`](https://github.com/Kaio-Compute/kaio-examples/blob/dev/cv-wheat-heads/prepare.py) in the example's folder.

**Cite:** David, E., et al. (2021). Global Wheat Head Dataset 2021: more diversity to improve the benchmarking of wheat head localization methods. arXiv:2105.07660.
