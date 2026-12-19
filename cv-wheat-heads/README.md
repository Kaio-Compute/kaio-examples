# Finding wheat heads: RF-DETR Nano and Medium on Kaio

Computer vision on Kaio's T4 GPUs: every wheat head boxed in field photos from 12 countries, by two sizes of Roboflow's RF-DETR, a real-time object detector, fine-tuned and scored on one T4. [walkthrough.ipynb](walkthrough.ipynb) runs it end to end.

| | |
| --- | --- |
| **Task** | Computer vision, object detection: one class, the wheat head |
| **Input** | An RGB field photo, 1024 × 1024 pixels, resized to 384 × 384 for Nano or 768 × 768 for Medium |
| **Predicts** | A box and a confidence for every wheat head; a photo holds up to 190 |
| **Metric** | ADA, Average Domain Accuracy, the [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021)'s metric. Higher is better: TP / (TP + FP + FN) per photo at IoU 0.5, averaged per session, then over sessions |
| **Data** | [GWHD 2021](https://doi.org/10.5281/zenodo.5092309): 6,512 photos, 275,371 boxed heads, 47 sessions in 12 countries. Test is the official test set: 18 sessions train never saw, in 6 countries, 3 of them new. Our splits: [kaio-compute/gwhd-2021-splits](https://huggingface.co/datasets/kaio-compute/gwhd-2021-splits) |
| **Models** | RF-DETR Nano (30M parameters) and Medium (34M), COCO-pretrained, fine-tuned. Best model: [kaio-compute/rf-detr-medium-wheat-heads](https://huggingface.co/kaio-compute/rf-detr-medium-wheat-heads) |
| **Compute** | One T4 GPU on Kaio: $3.84 for the whole study |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/detections-dark.jpg">
  <img alt="RF-DETR Medium's boxes on test photos from Mexico, Sudan and the US: heads found, false alarms and heads missed" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/detections-light.jpg">
</picture>

RF-DETR Medium on test photos from the three countries train never saw, at its val threshold. Each is the photo nearest its country's median accuracy.

## Findings

**Result:** RF-DETR Medium finds wheat heads with a test ADA of 0.618: 0.106 above Nano, and 0.082 below the [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021)'s winner, randomTeamName, at 0.700 on the [final leaderboard](https://www.aicrowd.com/challenges/global-wheat-challenge-2021/leaderboards). Both models trained in one job on one T4, for $3.64.

| Experiment | Did it work? | Test ADA | Compared with |
| --- | --- | --- | --- |
| Fine-tune RF-DETR Medium, a 2025 detector, toward the challenge winner | Close: 0.082 below the winner | **0.618** | 0.700, the [challenge winner](https://www.aicrowd.com/challenges/global-wheat-challenge-2021/leaderboards) |
| The larger model at twice the resolution (Medium against Nano) | Yes: Medium beats Nano in all 18 test sessions | **0.618** | 0.512 Nano; gap +0.106 [+0.099, +0.112] |
| Hold up on fields train never saw | Partly: 0.21 lower than on the fields it trained on, its biggest weakness | **0.618** | 0.831 on val, whose sessions train shares |
| Hold up in countries train never saw | Partly: a further 0.05 lower than on new fields in countries train saw | **0.594** | 0.647, test's sessions in countries train saw |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/results-dark.png">
  <img alt="Val and test ADA of Nano and Medium against the challenge winner's 0.700" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/results-light.png" width="760">
</picture>

- **Medium undercounts crowded photos:** almost every count error is a missed head, about 6 a photo under 40 heads and 20 over 80.
- **Fast on one T4:** Nano trained in 115 minutes and Medium in 197, both stopped early; Medium boxed all 1,381 test photos in 82 seconds.
- **The whole study cost $3.84 on Kaio.**

## Why it's exciting

- **Close to a challenge winner, simply:** one fine-tune per model on one T4, with no ensemble, gets within 0.082 of the [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021) winner's 0.700.
- **A hard test:** 18 sessions from 6 countries, three of them never in training.
- **Dense, small objects:** a head is about 50 pixels wide, and a photo holds up to 190 of them.
- RF-DETR is a real-time detector from 2025, built on a DINOv2 backbone.

## Setup

Python 3.11 locally; jobs run on Kaio's runtime (PyTorch 2.14, Python 3.12).

```bash
cd cv-wheat-heads
python -m venv .venv && source .venv/Scripts/activate  # .venv/bin/activate on Linux and macOS
python -m pip install "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
pip install -r requirements-local.txt
python score.py           # self-check
hf download kaio-compute/gwhd-2021-splits --repo-type dataset --include "*.parquet" --local-dir data/splits
rm -r data/splits/.cache  # the download's own bookkeeping
```

`python prepare.py` rebuilds the same splits from GWHD 2021 (1.3 GB).

`requirements-local.txt` pins everything the scripts and the notebook import; `requirements.txt` is what a job installs on top of Kaio's runtime.

## Run it on Kaio

Training runs on Kaio; the data and scoring run on your machine. Either run [walkthrough.ipynb](walkthrough.ipynb) top to bottom, or from a terminal:

```bash
export KAIO_API_KEY=<your key>    # from the Projects page at kaion5.com
kaio datasets upload wheat-heads-splits data/splits
kaio run . -e train.py -i ml.g4dn.xlarge -d wheat-heads-splits -n wheat-heads --max-hours 12
kaio logs <job name> -f
kaio download <job name> runs/wheat-heads
mkdir -p results && cp runs/wheat-heads/results/*.json results/ && python score.py test
```

- **One job trains both models** on one T4, Nano then Medium, then boxes the heads in val and test: 5.3 hours, $3.64.
- **The settings at the top of `train.py`** are what the job runs: which models, epochs, batch size, resolution, learning rate, and whether test is scored. `MODELS = ["nano"]` runs Nano alone.
- **The log** has one JSON line per val pass: mAP, recall, train loss, learning rate, the best so far, time and GPU memory. Then each model's result, and a summary at the end.
- **The upload** is `train.py`, `prepare.py`, `score.py` and `requirements.txt`, 16 KB; `.kaioignore` leaves out the rest.

## The question

How close does a COCO-pretrained detector, fine-tuned on one T4, get to the [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021)'s winners on photos from countries it never saw, and what does the larger model add?

## The business problem

Breeders and agronomists count wheat heads to estimate yield and compare varieties. Counting by hand is slow; a detector is fast, but only useful if it holds up on new fields, cameras and growth stages.

## The models

Defined in full in [PIPELINE.md](PIPELINE.md). Both start from COCO-pretrained weights and train every layer.

- **S0, [RF-DETR Nano](PIPELINE.md#s0-rf-detr-nano):** 30M parameters, at its released resolution of 384 pixels.
- **S1, [RF-DETR Medium](PIPELINE.md#s1-rf-detr-medium):** 34M parameters, twice the decoder, at 768 pixels.
- **Bar, the challenge's winner:** randomTeamName, at 0.700 test ADA.

## Use cases

- Counting heads, fruit, flowers or seedlings in plot photos for breeding trials.
- Any dense, small-object detection: cells, insects on traps, cars in aerial photos.
- A template for fine-tuning a detector on your own boxes on Kaio.

## Data

**Source:** the [Global Wheat Head Dataset 2021](https://doi.org/10.5281/zenodo.5092309) (David et al., 2021), from its authors' copy [GlobalWheat/GWHD_2021](https://huggingface.co/datasets/GlobalWheat/GWHD_2021). CC BY 4.0.

- **Photos:** 6,512, each 1024 × 1024, with 275,371 heads boxed.
- **Domains:** 47 sessions, each one place on one date, from wheat just out to ripe.
- **Our copy:** split by `prepare.py` into `data/splits/`, kept as the Kaio dataset `wheat-heads-splits` for the jobs, and on Hugging Face as [kaio-compute/gwhd-2021-splits](https://huggingface.co/datasets/kaio-compute/gwhd-2021-splits).

**Splits,** made first:

| Split | Photos | Heads | Domains | Countries |
| --- | --- | --- | --- | --- |
| train | 4,105 | 166,644 | 29 | Australia, Belgium, Canada, China, France, Japan, Norway, Switzerland, UK |
| val | 1,026 | 41,354 | 28 | The same |
| test | 1,381 | 67,373 | 18 | Australia, China, Japan, Mexico, Sudan, US |

Test is the official GWHD 2021 test set. The official train and validation sets go 80/20 into train and val, at random by photo.

## Datasets

| Where | Name | Holds |
| --- | --- | --- |
| Local | `data/splits/` | The three splits, from `prepare.py` |
| Kaio | `wheat-heads-splits` | The same files, for the jobs |
| Hugging Face | [kaio-compute/gwhd-2021-splits](https://huggingface.co/datasets/kaio-compute/gwhd-2021-splits) | The same files, public, with a [dataset card](DATASET_CARD.md) |

## Metric

**ADA,** the [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021)'s Average Domain Accuracy. Higher is better.

- **Per photo:** TP / (TP + FP + FN). A detection finds a head when they overlap at IoU 0.5 or more; each head is found once, most confident detection first.
- **ADA:** the mean over each domain's photos, then over domains, so every session counts the same.
- **Threshold:** each model's confidence cut-off is the one with the best val ADA.
- 95% CIs resample photos within each domain, 2,000 times; gaps to S0 are paired.
- **Count error** is there to read as heads per photo.

## Published results: the bar

The [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021) scored this test set with ADA.

| | Test ADA |
| --- | --- |
| Winner, randomTeamName, [final leaderboard](https://www.aicrowd.com/challenges/global-wheat-challenge-2021/leaderboards) | 0.700 |

The challenge split test into a public and a private part; we score all of test, so the comparison is close, not exact.

## Results

Val picked each model's epoch and confidence threshold; test is scored once. CIs resample photos within each domain.

| Model | Threshold | Val ADA | Test ADA [95% CI] | Test count error / photo | Test gap to S0 [95% CI] |
| --- | --- | --- | --- | --- | --- |
| S1, RF-DETR Medium, 768 px | 0.45 | 0.831 | **0.618** [0.608, 0.627] | 9.8 | +0.106 [+0.099, +0.112] |
| S0, RF-DETR Nano, 384 px | 0.40 | 0.762 | 0.512 [0.502, 0.521] | 11.5 | |
| [Challenge winner](https://www.aicrowd.com/challenges/global-wheat-challenge-2021/leaderboards), randomTeamName | | | 0.700 | | |

- **Medium is better, more so on test:** it leads Nano by 0.069 on val and 0.106 on test. Test heads are smaller (a median of 50 pixels wide against 75 in train), and Medium reads photos at twice the resolution. It also differs in size, so the two effects aren't separated.
- **New fields are the hard part:** Medium drops from 0.831 on val to 0.618 on test, and its count error grows from 2 heads a photo to 10. Val shares train's sessions; test's 18 are new. Test sessions in countries train saw score 0.647 [0.634, 0.660], those in the three new countries 0.594 [0.581, 0.608].
- **Medium wins every session,** from Terraref's Arizona plots (0.36 and 0.38, the hardest) to the Baima fields in China (0.82 and 0.83).
- **Both plateaued:** Nano was best at epoch 30 and stopped at 32; Medium was flat from epoch 15 and stopped at 24. RF-DETR's early stopping ends a run after 6 epochs without a gain of 0.001 in val mAP.
- **Detection is fast:** Medium found every head in the 1,381 test photos in 82 seconds on the T4.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/per_session-dark.png">
  <img alt="Test ADA of Nano and Medium in each of test's 18 sessions" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/per_session-light.png" width="760">
</picture>

**Counting.** Medium misses more heads the more crowded the photo: under 40 heads it is off by about 6 a photo, over 80 by 20, nearly all of them missed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/counts-dark.png">
  <img alt="Heads Medium boxed against heads in each test photo, for countries in train and new countries" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/counts-light.png" width="440">
</picture>

**Training curves.** Val mAP 50:95 of the weights' moving average, after each epoch. Both rose fast, then flattened until early stopping ended them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/curves-dark.png">
  <img alt="Val mAP 50:95 per epoch for Nano and Medium, with each one's best epoch" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/cv-wheat-heads/figures/curves-light.png" width="760">
</picture>

## Conclusion

- **Use the larger model at the larger resolution** for small objects: Medium at 768 pixels beat Nano at 384 by a tenth on test.
- **Test on places the model hasn't seen:** a random val split scored Medium 0.831, the unseen test sessions 0.618.
- **One fine-tune on one T4 gets within 0.082 ADA of the [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021) winner** (0.700), in 5.3 hours for $3.64.
- **One run per model:** the CIs cover photos, not training seeds.
- **The whole study cost $3.84 on Kaio:** the timing run $0.20, the full run $3.64.

## Experiments

The plan: every run, planned ones first. Machine: `ml.g4dn.xlarge`, one T4.

| Run | What it tests | Machine | Time | Result | Cost |
| --- | --- | --- | --- | --- | --- |
| `wheat-heads-1-epoch` | `train.py` with `EPOCHS = 1`, `SCORE_TEST = False`: time and memory of each model | T4 | 17 min | An epoch with val: Nano 3.8 min, 2.8 GB; Medium 8.3 min, 5.9 GB. Detecting val: 20 s and 59 s. So 40 epochs each take at most about 8 h | $0.20 |
| `wheat-heads` | `train.py` as it then stood: S0 then S1, val picking each one's epoch, then test once | T4 | 5.3 h | Test ADA: S1 0.618, S0 0.512. Nano trained for 115 min (32 epochs), Medium for 197 min (24) | $3.64 |

## Files

| File | What it does |
| --- | --- |
| [prepare.py](prepare.py) | Downloads GWHD 2021, splits it, writes RF-DETR's COCO layout |
| [score.py](score.py) | ADA with bootstrap CIs and paired gaps; `demo()` self-check |
| [train.py](train.py) | The job's one entry point: S0 and S1, fine-tuned in turn, then detections for val and test, with the settings at the top |
| [summary.py](summary.py) | torchinfo printouts into [summaries/](summaries/) |
| [figures.py](figures.py) | The figures, light and dark, into [figures/](figures/); the notebook draws the same ones |

## Third-party code and data

- **GWHD 2021:** David, E., et al. (2021), [arXiv:2105.07660](https://arxiv.org/abs/2105.07660). CC BY 4.0.
- **RF-DETR:** [roboflow/rf-detr](https://github.com/roboflow/rf-detr), Nano and Medium weights included. Apache-2.0.

## Licence

MIT, as the repo: [LICENSE](../LICENSE).

Happy experimenting!
