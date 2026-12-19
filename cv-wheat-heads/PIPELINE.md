# Pipeline

Every model gets the same job: box every wheat head in a 1024 × 1024 field photo.

## The problem

- **Unit:** one photo, from one session: a place and a date.
- **Input:** the photo, RGB, resized square to the model's resolution.
- **Target:** a box around every wheat head, [x, y, width, height] in pixels. Object detection, one class.
- **Output:** up to 300 boxes, each with a confidence. Boxes under 0.05 are dropped; the threshold that counts is picked on val ([`threshold_on_val`](score.py#L74-L78)).
- **Features:** the pixels only. Domain, country and growth stage are never inputs.
- **Metric:** ADA, the [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021)'s Average Domain Accuracy ([`score.py`](score.py#L32-L71)). Per photo, TP / (TP + FP + FN) at IoU 0.5; then the mean per domain, then over domains. Higher is better.
- **Loss:** RF-DETR's own: classification plus L1 and GIoU on the boxes, matched one to one, with auxiliary losses on each decoder layer.

### Splits

Made before anything else ([`build`](prepare.py#L21-L31)).

| Split | Photos | Heads | Domains | Used for |
| --- | --- | --- | --- | --- |
| train | 4,105 | 166,644 | 29 | Fitting |
| val | 1,026 | 41,354 | 28 | Picking each model's epoch and confidence threshold |
| test | 1,381 | 67,373 | 18 | Scored once per model, at the end |

- Test first: the official GWHD 2021 test set. Its 18 sessions are in none of train or val, and three of its countries (Mexico, Sudan, US) are new.
- Then the official train and validation sets together, split 80/20 at random by photo (seed 0).
- Val shares sessions with train, so val scores run higher than test.

### Training data used

- **S0, S1:** all 4,105 train photos each epoch, with RF-DETR's flips and crops. RF-DETR trains at the largest of its multi-scale sizes, 544 pixels for S0 and 928 for S1, as the job log shows; val, test and detection run at 384 and 768.

## Models

| ID | Model | Resolution | Trained | Parameters | Code |
| --- | --- | --- | --- | --- | --- |
| S0 | RF-DETR Nano, COCO-pretrained | 384 | All weights | 30,467,298 | [train.py](train.py#L103-L129) |
| S1 | RF-DETR Medium, COCO-pretrained | 768 | All weights | 33,687,458 | [train.py](train.py#L103-L129) |

Parameters are the COCO-pretrained networks'; fine-tuning swaps the 91-class head for one class.

### S0: RF-DETR Nano

```
photo 384 x 384 ──> DINOv2 ViT-S, windowed, patch 16 ──> 4 feature maps ──> projector (256, 24 x 24)
                                                                                │
                              300 queries ──> deformable decoder, 2 layers <────┘
                                                        │
                                                        ├──> class head ──> confidence per query
                                                        └──> box MLP ─────> [x, y, w, h] per query
```

| Block | Layers | Shape out | Parameters |
| --- | --- | --- | --- |
| Backbone | DINOv2 ViT-S, 2 windows, patch 16 (21,821,184), plus projector (1,444,864) | 1 × 256 × 24 × 24 | 23,266,048 |
| Queries | 300 learned queries and reference points (13 groups while training) | 300 × 256 | 1,014,000 |
| Decoder | 2 deformable layers (3,141,312), plus two-stage proposals (2,889,939) | 2 × 1 × 300 × 256 | 6,031,251 |
| Heads | Class (Linear), box (3-layer MLP) | 300 × classes, 300 × 4 | 155,999 |

- **As released:** RF-DETR Nano's own resolution, 384. A 48-pixel head at 1024 is 18 pixels here.
- **Training:** AdamW at 1e-4 (1.5e-4 for the backbone, decayed by layer), 4 photos a batch, 4 batches an optimiser step, EMA weights. Val mAP is scored every epoch; `ReduceLROnPlateau` cuts the learning rate ×0.3 after two epochs without improvement, and training stops 6 epochs after the best, keeping its weights ([`train`](train.py#L103-L129)).

See [summaries/nano.txt](summaries/nano.txt) for the torchinfo printout.

### S1: RF-DETR Medium

```
photo 768 x 768 ──> DINOv2 ViT-S, windowed, patch 16 ──> 4 feature maps ──> projector (256, 48 x 48)
                                                                                │
                              300 queries ──> deformable decoder, 4 layers <────┘
                                                        │
                                                        ├──> class head ──> confidence per query
                                                        └──> box MLP ─────> [x, y, w, h] per query
```

| Block | Layers | Shape out | Parameters |
| --- | --- | --- | --- |
| Backbone | DINOv2 ViT-S, 2 windows, patch 16 (22,097,664), plus projector (1,444,864) | 1 × 256 × 48 × 48 | 23,542,528 |
| Queries | 300 learned queries and reference points (13 groups while training) | 300 × 256 | 1,014,000 |
| Decoder | 4 deformable layers (6,084,992), plus two-stage proposals (2,889,939) | 4 × 1 × 300 × 256 | 8,974,931 |
| Heads | Class (Linear), box (3-layer MLP) | 300 × classes, 300 × 4 | 155,999 |

- **Twice the decoder** of S0, and twice its resolution: a 48-pixel head is 36 pixels here. Medium's own is 576.
- **Trains at 928 pixels,** RF-DETR's largest multi-scale size for 768, and detects at 768.
- **Training:** as S0.

See [summaries/medium.txt](summaries/medium.txt) for the torchinfo printout.

## Scoring

```
detections ≥ 0.05 ──> threshold picked on val ──> per photo: TP / (TP + FP + FN) at IoU 0.5 ──> mean per domain ──> ADA
```

- **Matching:** most confident detection first; each head is matched once, to the free head it overlaps most ([`match`](score.py#L32-L41)).
- **95% CIs:** photos resampled within each domain, 2,000 times ([`bootstrap`](score.py#L66-L71)).
- **Gaps** to S0 are paired: the same photos, resampled together.
- **Count error:** detections minus heads, per photo, as an absolute mean.
