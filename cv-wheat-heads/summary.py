"""Writes summaries/<model>.txt: each detector's layers, output shapes and parameters at the training resolution."""
from pathlib import Path

import torch
from torchinfo import summary

from train import DETECTORS, RESOLUTION

if __name__ == "__main__":
    Path("summaries").mkdir(exist_ok=True)
    for name, cls in DETECTORS.items():
        res = RESOLUTION[name]
        model = cls().model.model.eval()  # the COCO-pretrained network; fine-tuning swaps its 91 classes for one
        text = str(summary(model, input_data=[torch.zeros(1, 3, res, res)], depth=2, verbose=0,
                           col_names=("output_size", "num_params")))
        Path(f"summaries/{name}.txt").write_text(f"{name} at {res}x{res}\n{text}\n", encoding="utf-8")
        print(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
