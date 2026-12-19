"""Fine-tunes COCO-pretrained detectors to find wheat heads, one after another, as the settings below say: S0 RF-DETR
Nano and S1 RF-DETR Medium. Val mAP picks each model's epoch; then it detects every val photo, and test once. Each
model's best checkpoint is saved as training goes, so a job that reaches its time limit still returns it.

python train.py
"""
import io
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from rfdetr import RFDETRMedium, RFDETRNano
from rfdetr.training.callbacks.coco_eval import COCOEvalCallback

import prepare
from score import RESULTS

# Settings: what this run trains, and how
MODELS = ["nano", "medium"]  # trained in this order
EPOCHS = 40  # at most: training stops PATIENCE epochs after the best val mAP
PATIENCE = 6
BATCH = 4
GRAD_ACCUM = 4  # 16 photos an optimiser step
LR = 1e-4
RESOLUTION = {"nano": 384, "medium": 768}  # Nano as released; Medium larger, as heads are about 50 px wide at 1024
WORKERS = 4  # DataLoader processes reading the photos
SCORE_TEST = True  # detect test once per model, after val has chosen its epoch
SEED = 0

SETTINGS = ("MODELS", "EPOCHS", "PATIENCE", "BATCH", "GRAD_ACCUM", "LR", "RESOLUTION", "WORKERS", "SCORE_TEST", "SEED")

DETECTORS = {"nano": RFDETRNano, "medium": RFDETRMedium}
MODELS_DIR = Path("models")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def rounded(fields):
    return {k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in fields.items()}


def log(**fields):
    """One JSON line in the job log, floats to 4 significant figures."""
    print(json.dumps(rounded(fields)), flush=True)


RUN = {}  # the model training now: its best val mAP so far, epochs run, and when its last val pass ended


def log_eval(callback, trainer, split, overall, per_class):
    """Each val or test pass as one JSON line, in place of RF-DETR's console tables. RF-DETR scores the weights'
    moving average (EMA) by default, and names that pass "val (ema)"."""
    if not trainer.is_global_zero:
        return
    metrics = {k: float(v) for k, v in trainer.callback_metrics.items() if v.numel() == 1}
    split, weights = split.split(" ")[0], "ema" if "ema" in split else "raw"
    line = {"model": RUN["name"], "split": split, "weights": weights, "epoch": trainer.current_epoch + 1,
            "train_loss": metrics.get("loss"), "lr": metrics.get("train/lr"),
            **{k.replace(" ", "_").replace(":", "_").replace("@", ""): v for k, v in overall.items()}}
    if split == "val":
        RUN["epochs"] = line["epoch"]
        if line["mAP_50_95"] > RUN["best"][0]:
            RUN["best"] = line["mAP_50_95"], line["epoch"]
        line.update(best_mAP_50_95=RUN["best"][0], best_epoch=RUN["best"][1], seconds=round(time.time() - RUN["since"]))
        RUN["since"] = time.time()
    log(**line, peak_gpu_gb=peak_gpu_gb())


COCOEvalCallback._print_metrics_tables = log_eval  # rfdetr is pinned in requirements.txt: this private method may move


def peak_gpu_gb():
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE == "cuda" else None


def detect(model, split, batch=8):
    """Every detection above 0.05 confidence for each photo of the split; score.py picks the threshold on val."""
    d = prepare.load(split)
    out = {}
    for i in range(0, len(d), batch):
        photos = [Image.open(io.BytesIO(b)).convert("RGB") for b in d.image[i:i + batch]]
        found = model.predict(photos, threshold=0.05)
        for image_id, det in zip(d.image_id[i:i + batch], found if isinstance(found, list) else [found]):
            boxes = np.c_[det.xyxy[:, :2], det.xyxy[:, 2:] - det.xyxy[:, :2]]  # to [x, y, width, height]
            out[image_id] = {"boxes": boxes.astype(float).round(1).tolist(),
                             "scores": det.confidence.astype(float).round(4).tolist()}
        if i % (batch * 50) == 0:
            log(detecting=split, photos=i + len(photos), of=len(d))
    return out


def save_detections(name, split, model):
    start = time.time()
    tmp = RESULTS / f"{name}_{split}.json.part"
    tmp.write_text(json.dumps(detect(model, split)))
    tmp.replace(RESULTS / f"{name}_{split}.json")
    log(model=name, detected=split, seconds=round(time.time() - start))


def train(name, coco):
    out = MODELS_DIR / name
    model = DETECTORS[name]()
    log(model=name, parameters=sum(p.numel() for p in model.model.model.parameters()), resolution=RESOLUTION[name],
        device=DEVICE)
    start = time.time()
    RUN.update(name=name, best=(0.0, 0), epochs=0, since=start)
    model.train(dataset_dir=str(coco), output_dir=str(out), device=DEVICE, epochs=EPOCHS, batch_size=BATCH,
                grad_accum_steps=GRAD_ACCUM, lr=LR, resolution=RESOLUTION[name], early_stopping=True,
                early_stopping_patience=PATIENCE, checkpoint_interval=1000, num_workers=WORKERS, seed=SEED,
                progress_bar="tqdm", tensorboard=False,
                lr_scheduler="torch.optim.lr_scheduler.ReduceLROnPlateau", lr_scheduler_interval="epoch",
                lr_scheduler_kwargs={"mode": "max", "factor": 0.3, "patience": 2},
                lr_scheduler_monitor="val/ema_mAP_50_95")
    stopped = f"no better val mAP for {PATIENCE} epochs" if RUN["epochs"] < EPOCHS else "epoch limit"
    result = {"model": name, "best_epoch": RUN["best"][1], "best_val_mAP_50_95": RUN["best"][0],
              "epochs": RUN["epochs"], "stopped": stopped, "training_minutes": round((time.time() - start) / 60, 1),
              "peak_gpu_gb": peak_gpu_gb()}
    log(**result)
    for f in out.iterdir():  # keep the chosen weights and the metrics, not every checkpoint
        if f.name not in ("checkpoint_best_total.pth", "metrics.csv"):
            shutil.rmtree(f) if f.is_dir() else f.unlink()
    RESULTS.mkdir(exist_ok=True)
    save_detections(name, "val", model)  # the model now holds checkpoint_best_total.pth, val's choice
    if SCORE_TEST:
        save_detections(name, "test", model)
    return result


def main():
    log(settings={k: globals()[k] for k in SETTINGS})
    start = time.time()
    coco = prepare.coco()
    log(photos={split: len(list((coco / split).glob("*.jpg"))) for split in ("train", "valid", "test")},
        prepare_seconds=round(time.time() - start), device=torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE)
    results = []
    for name in MODELS:
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        results.append(train(name, coco))
    log(summary=[rounded(r) for r in results])


if __name__ == "__main__":
    main()
