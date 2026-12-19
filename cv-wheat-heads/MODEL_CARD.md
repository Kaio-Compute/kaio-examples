---
license: apache-2.0
pipeline_tag: object-detection
datasets:
- kaio-compute/gwhd-2021-splits
tags:
- object-detection
- rf-detr
- agriculture
- wheat
---

# RF-DETR Medium, fine-tuned to find wheat heads

Roboflow's [RF-DETR](https://github.com/roboflow/rf-detr) Medium, a real-time object detector, fine-tuned to box every wheat head in field photos. It was trained on one T4 GPU on [Kaio](https://kaion5.com), in 197 minutes, as S1 of the computer-vision example in [Kaio Examples](https://github.com/Kaio-Compute/kaio-examples/tree/dev/cv-wheat-heads).

| | |
| --- | --- |
| **Input** | An RGB field photo, read at 768 × 768 pixels |
| **Predicts** | A box and a confidence for every wheat head; use a threshold of 0.45, picked on val |
| **Data** | [kaio-compute/gwhd-2021-splits](https://huggingface.co/datasets/kaio-compute/gwhd-2021-splits), from the Global Wheat Head Dataset 2021 |
| **Metric** | ADA, Average Domain Accuracy, the [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021)'s metric. Higher is better: TP / (TP + FP + FN) per photo at IoU 0.5, averaged per session |

## Scores

Test is the official GWHD 2021 test set: 18 sessions from 6 countries, none of them in training, 3 of the countries new.

| Model | Val ADA | Test ADA [95% CI] |
| --- | --- | --- |
| **This model** | 0.831 | **0.618** [0.608, 0.627] |
| RF-DETR Nano, 384 pixels | 0.762 | 0.512 [0.502, 0.521] |
| The [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021)'s winner, randomTeamName | | 0.700 |

- **New fields are the hard part:** val shares train's sessions and scores 0.831; test's new sessions score 0.618.
- **Crowded photos:** almost every count error is a missed head, about 6 a photo under 40 heads and 20 over 80.

## Use

```bash
pip install "rfdetr==1.13.2" huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
from PIL import Image
from rfdetr import RFDETRMedium

weights = hf_hub_download("kaio-compute/rf-detr-medium-wheat-heads", "rf-detr-medium-wheat-heads.pth")
model = RFDETRMedium(pretrain_weights=weights, resolution=768, num_classes=1)
heads = model.predict(Image.open("field.jpg").convert("RGB"), threshold=0.45)
print(len(heads), "heads", heads.xyxy[:3])  # boxes as x1, y1, x2, y2 in pixels
```

## Training

- **Data:** 4,105 train photos with 166,644 heads, from 9 countries; 1,026 val photos picked the epoch.
- **Settings:** COCO-pretrained, every weight trained, multi-scale up to 928 pixels (768 to predict), 16 photos a step (4 × 4 accumulated), learning rate 1e-4, `ReduceLROnPlateau` on val mAP, early stopping after 6 epochs without a gain. The best val mAP 50:95 of the weights' moving average (0.563) came at epoch 24.
- **Code:** the example's [`train.py`](https://github.com/Kaio-Compute/kaio-examples/blob/dev/cv-wheat-heads/train.py).
- **Limits:** one training run, so the CIs cover photos, not seeds.

## Licence

Apache-2.0, as RF-DETR's weights. Trained on the Global Wheat Head Dataset 2021 (CC BY 4.0): David, E., et al. (2021). Global Wheat Head Dataset 2021: more diversity to improve the benchmarking of wheat head localization methods. arXiv:2105.07660.
