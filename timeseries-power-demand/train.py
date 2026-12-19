"""Trains the forecasters on the train split, one after another, as the settings below say: S1 LSTM, S2 BiLSTM,
S5 a small LSTM, S6 the small LSTM with attention, S7 a transformer over all areas at once and S8 S6 and S7
combined, all from scratch; S3
Chronos-2 as released and S4 Chronos-2 fine-tuned. Val picks each model's
epoch or checkpoint, and test is forecast once. Each model's best weights and forecasts are saved as soon as it has
them, so a job that reaches its time limit still returns them.

python train.py
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import prepare
from score import RESULTS, per_day, targets

# Settings: what this run trains, and how
MODELS = ["chronos2_zeroshot", "lstm", "chronos2_finetune", "bilstm", "lstm_small", "lstm_attention",
          "group_transformer", "lstm_attention_group"]  # trained in this order
EPOCHS = 20  # S1, S2, S5, S6, S7 and S8, at most: training stops PATIENCE epochs after the best val MASE
PATIENCE = 5
BATCH = 512
LR = 1e-3
# hidden units, layers, head width, and whether the 14 days are also read backwards
SIZES = {"lstm": (128, 2, 256, False), "bilstm": (128, 2, 256, True), "lstm_small": (64, 1, 128, False),
         "lstm_attention": (64, 1, 128, False)}
WIDTH, HEADS = 64, 4  # S6 and S8's attention, S7's transformer
BLOCKS = 2  # S7's pairs of blocks across each area's days, then across the areas; S8's blocks across the areas
GROUP_BATCH = 10  # S7 and S8's forecast starts a step, all 49 areas each: about BATCH windows
DROPOUT = 0.1
MISSING = -10.0  # a missing reading, in standard deviations from its area's train mean: below any real hour
FILLED = ("lstm", "bilstm")  # S1 and S2 carry the last reading forward over a gap instead, as they first ran
WORKERS = 4  # DataLoader processes cutting the windows
CHRONOS_STEPS = 2000  # S4's fine-tuning steps
CHRONOS_LR = 1e-5
CHRONOS_BATCH = 256
SCORE_TEST = True  # forecast test once per model, after val has chosen its weights
SEED = 0

SETTINGS = ("MODELS", "EPOCHS", "PATIENCE", "BATCH", "LR", "SIZES", "WIDTH", "HEADS", "BLOCKS", "GROUP_BATCH",
            "DROPOUT", "MISSING", "FILLED", "WORKERS", "CHRONOS_STEPS", "CHRONOS_LR", "CHRONOS_BATCH", "SCORE_TEST",
            "SEED")  # logged at the start

CHRONOS = "amazon/chronos-2"
COVARIATES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "holiday"]
PAST_FEATURES, FUTURE_FEATURES = 8, 7  # demand and the calendar inputs; only the calendar for the hours ahead
MODELS_DIR = Path("models")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BAR = {"mininterval": 0.5 if sys.stderr.isatty() else 30}


class Forecaster(nn.Module):
    """An LSTM reads the last 14 days; its last state and the next day's calendar give 24 hourly demands at once."""

    def __init__(self, hidden, layers, head, bidirectional, dropout):
        super().__init__()
        self.bidirectional = bidirectional
        self.encoder = nn.LSTM(PAST_FEATURES, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0,
                               bidirectional=bidirectional)
        state = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Linear(state + FUTURE_FEATURES * prepare.HORIZON, head), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(head, prepare.HORIZON))

    def forward(self, past, future):
        _, (h, _) = self.encoder(past)
        last = torch.cat([h[-2], h[-1]], 1) if self.bidirectional else h[-1]  # the top layer's final state(s)
        return self.head(torch.cat([last, future.flatten(1)], 1))


def scale_windows(past):
    """S7 and S8 scale each window's demand by its own mean and spread; a missing reading stays MISSING."""
    demand = past[..., 0]
    seen = demand != MISSING
    n = seen.sum(-1, keepdim=True).clamp(min=1)
    mean = (demand * seen).sum(-1, keepdim=True) / n
    std = (((demand - mean) * seen) ** 2).sum(-1, keepdim=True).div(n).sqrt().clamp(min=1e-2)
    return torch.cat([torch.where(seen, (demand - mean) / std, MISSING)[..., None], past[..., 1:]], -1), mean, std


def block(dropout):
    return nn.TransformerEncoderLayer(WIDTH, HEADS, 4 * WIDTH, dropout, batch_first=True, norm_first=True)


class AttentionForecaster(Forecaster):
    """S5's LSTM, then each hour ahead looks back over the 14 days: its calendar and the LSTM's last state ask, and
    each past hour's LSTM output and inputs answer."""

    def __init__(self, hidden, layers, head, bidirectional, dropout):
        super().__init__(hidden, layers, head, bidirectional, dropout)
        self.query = nn.Linear(hidden + FUTURE_FEATURES, WIDTH)
        self.memory = nn.Linear(hidden + PAST_FEATURES, WIDTH)
        self.attend = nn.MultiheadAttention(WIDTH, HEADS, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * WIDTH, head), nn.GELU(), nn.Dropout(dropout), nn.Linear(head, 1))

    def forward(self, past, future):
        out, (h, _) = self.encoder(past)
        return self.ask(h[-1], out, past, future)

    def ask(self, state, out, past, future):
        """Each hour ahead's query, from the state and its calendar, attends over the past hours."""
        query = self.query(torch.cat([state[:, None].expand(-1, future.shape[1], -1), future], -1))
        memory = self.memory(torch.cat([out, past], -1))
        context, _ = self.attend(query, memory, memory, need_weights=False)
        return self.head(torch.cat([query, context], -1)).squeeze(-1)


class GroupForecaster(nn.Module):
    """All areas at once. Each area's 14 days, scaled on their own, become one token a day, plus a token for the day
    ahead's calendar; blocks alternate attention across an area's days and across the areas on the same day."""

    def __init__(self, areas, blocks, dropout):
        super().__init__()
        self.days = prepare.CONTEXT // 24
        self.day = nn.Linear(24 * PAST_FEATURES, WIDTH)
        self.ahead = nn.Linear(prepare.HORIZON * FUTURE_FEATURES, WIDTH)
        self.position = nn.Parameter(torch.randn(self.days + 1, WIDTH) * 0.02)
        self.area = nn.Parameter(torch.randn(areas, 1, WIDTH) * 0.02)
        self.over_days = nn.ModuleList(block(dropout) for _ in range(blocks))
        self.over_areas = nn.ModuleList(block(dropout) for _ in range(blocks))
        self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, prepare.HORIZON))

    def forward(self, past, future):
        b, areas, tokens = past.shape[0], past.shape[1], self.days + 1
        x, mean, std = scale_windows(past)
        x = torch.cat([self.day(x.reshape(b, areas, self.days, -1)), self.ahead(future.reshape(b, areas, 1, -1))], 2)
        x = x + self.position + self.area
        for over_days, over_areas in zip(self.over_days, self.over_areas):
            x = over_days(x.reshape(b * areas, tokens, -1)).reshape(b, areas, tokens, -1)
            x = over_areas(x.transpose(1, 2).reshape(b * tokens, areas, -1)).reshape(b, tokens, areas, -1)
            x = x.transpose(1, 2)
        return self.out(x[:, :, -1]) * std + mean


class GroupAttentionForecaster(AttentionForecaster):
    """S6 and S7 together: each window scaled on its own, S6's LSTM over every area's 14 days, the areas' last states
    shared across the areas, then each hour ahead attends over its own area's past hours as in S6."""

    def __init__(self, areas, blocks, hidden, layers, head, bidirectional, dropout):
        super().__init__(hidden, layers, head, bidirectional, dropout)
        self.area = nn.Parameter(torch.randn(areas, WIDTH) * 0.02)
        self.over_areas = nn.ModuleList(block(dropout) for _ in range(blocks))

    def forward(self, past, future):
        b, areas = past.shape[:2]
        x, mean, std = scale_windows(past)
        x, future = x.flatten(0, 1), future.flatten(0, 1)
        out, (h, _) = self.encoder(x)
        state = h[-1].view(b, areas, -1) + self.area
        for over_areas in self.over_areas:
            state = over_areas(state)
        return self.ask(state.flatten(0, 1), out, x, future).view(b, areas, -1) * std + mean


TOGETHER = ("group_transformer", "lstm_attention_group")  # the models that see every area at once


def build(name, areas):
    if name == "group_transformer":
        return GroupForecaster(areas, BLOCKS, DROPOUT)
    if name == "lstm_attention_group":
        return GroupAttentionForecaster(areas, BLOCKS, *SIZES["lstm_attention"], DROPOUT)
    return (AttentionForecaster if name == "lstm_attention" else Forecaster)(*SIZES[name], DROPOUT)


class Windows(Dataset):
    """One item per (area, origin): the 14 days of inputs before the origin, the next 24 hours' calendar inputs, and
    their true z-scored demand. A missing reading is MISSING as an input, so the model sees the gap, or with
    `filled` the last reading before it; as a target it is NaN, which the loss skips."""

    def __init__(self, a, pairs, filled=False):
        z = ((a["demand"] - a["mean"][:, None]) / a["std"][:, None]).astype("float32")
        demand = np.nan_to_num(prepare.ffill(z)) if filled else np.where(np.isnan(z), MISSING, z)
        self.past = np.concatenate([demand[..., None], a["calendar"]], -1).astype("float32")
        self.future, self.target, self.pairs = a["calendar"].astype("float32"), z, pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        c, t = self.pairs[i]
        ahead = slice(t, t + prepare.HORIZON)
        return self.past[c, t - prepare.CONTEXT:t], self.future[c, ahead], self.target[c, ahead]


class Days(Windows):
    """S7's items: one per forecast start, every area's window at once."""

    def __getitem__(self, i):
        t = self.pairs[i]
        ahead = slice(t, t + prepare.HORIZON)
        return self.past[:, t - prepare.CONTEXT:t], self.future[:, ahead], self.target[:, ahead]


def train_pairs(a):
    """Every hour of train with 14 days of readings before it and its next 24 hours inside train."""
    end = int((a["times"] < prepare.VAL_FROM).sum())
    first_reading = np.argmax(~np.isnan(a["demand"]), 1)
    return np.array([(c, t) for c in range(len(a["areas"]))
                     for t in range(max(prepare.CONTEXT, first_reading[c] + prepare.CONTEXT),
                                    end - prepare.HORIZON + 1)])


def forecast_pairs(a, split):
    """Each of the split's forecast days, every area in turn."""
    return np.array([(c, t) for t in a["origins"][split] for c in range(len(a["areas"]))])


def loader(a, split, together, filled):
    """(area, start) windows of the split, or with `together` its starts with every area at once."""
    shuffle = split == "train"
    pairs = train_pairs(a) if shuffle else forecast_pairs(a, split)
    data = Days(a, np.unique(pairs[:, 1])) if together else Windows(a, pairs, filled)
    return DataLoader(data, batch_size=GROUP_BATCH if together else BATCH, shuffle=shuffle, drop_last=shuffle,
                      num_workers=WORKERS, persistent_workers=WORKERS > 0, pin_memory=DEVICE == "cuda",
                      generator=torch.Generator().manual_seed(SEED))


def masked_l1(pred, y):
    seen = ~torch.isnan(y)
    return (pred - torch.nan_to_num(y)).abs()[seen].mean()


@torch.no_grad()
def forecast(model, a, split, batches):
    """Forecasts in MW for each (origin day, area) of the split: shape (days, areas, 24)."""
    model.eval()
    z = torch.cat([model(past.to(DEVICE), future.to(DEVICE)).cpu() for past, future, _ in batches])
    z = z.view(len(a["origins"][split]), len(a["areas"]), prepare.HORIZON).numpy()
    return z * a["std"][:, None] + a["mean"][:, None]


def val_mase(pred, a):
    return float(np.nanmean(per_day(pred, targets(a, "val"), a["mase_scale"])[0]))


def save(path, write):
    """Writes through a temporary file, then renames it, so a stopped job never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        write(f)
    tmp.replace(path)


def save_forecast(name, split, pred):
    save(RESULTS / f"{name}_{split}.npy", lambda f: np.save(f, pred.astype("float32")))


def peak_gpu_gb():
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE == "cuda" else None


def rounded(fields):
    return {k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in fields.items()}


def log(**fields):
    """One JSON line in the job log, floats to 4 significant figures."""
    print(json.dumps(rounded(fields)), flush=True)


def train_net(name, a):
    """S1, S2, S5, S6, S7 or S8: val MASE after every epoch, ReduceLROnPlateau on it, early stopping; the best epoch is
    kept."""
    torch.manual_seed(SEED)
    together, filled = name in TOGETHER, name in FILLED
    model = build(name, len(a["areas"])).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.3, patience=1)
    train, val = loader(a, "train", together, filled), loader(a, "val", together, filled)
    log(model=name, parameters=sum(p.numel() for p in model.parameters()),
        **{"training_starts_all_areas" if together else "training_windows": len(train.dataset)},
        val_days=len(a["origins"]["val"]), device=DEVICE)
    best, best_epoch, history = float("inf"), 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, total = time.time(), 0.0
        bar = tqdm(train, desc=f"{name} epoch {epoch}", **BAR)
        for i, (past, future, y) in enumerate(bar, 1):
            past, future, y = (x.to(DEVICE, non_blocking=True) for x in (past, future, y))
            loss = masked_l1(model(past, future), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            bar.set_postfix(loss=f"{total / i:.4f}", lr=f"{opt.param_groups[0]['lr']:.1e}", refresh=False)
        pred = forecast(model, a, "val", val)
        mase = val_mase(pred, a)
        sched.step(mase)
        history.append({"epoch": epoch, "train_l1": total / len(train), "val_mase": mase,
                        "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - start)})
        if mase < best:
            best, best_epoch = mase, epoch
            save(MODELS_DIR / f"{name}.pt", lambda f: torch.save(model.state_dict(), f))
            save_forecast(name, "val", pred)
        save(RESULTS / f"{name}_history.json", lambda f: f.write(json.dumps(history, indent=1).encode()))
        log(model=name, **history[-1], best_val_mase=best, best_epoch=best_epoch, peak_gpu_gb=peak_gpu_gb())
        if epoch - best_epoch >= PATIENCE:
            break
    if SCORE_TEST:
        model.load_state_dict(torch.load(MODELS_DIR / f"{name}.pt", map_location=DEVICE, weights_only=True))
        save_forecast(name, "test", forecast(model, a, "test", loader(a, "test", together, filled)))
    stopped = f"no better val MASE for {PATIENCE} epochs" if epoch - best_epoch >= PATIENCE else "epoch limit"
    return {"best_epoch": best_epoch, "best_val_mase": best, "epochs": epoch, "stopped": stopped}


def covariates(a):
    """(area, hour) arrays of the calendar inputs, named; Chronos-2 scales everything itself."""
    return {name: a["calendar"][..., i] for i, name in enumerate(COVARIATES)}


def window(a, cov, c, lo, hi, future=0):
    """Area c's demand from hour lo to hi, with its known inputs; `future` hours of them past hi when forecasting."""
    item = {"target": a["demand"][c, lo:hi], "past_covariates": {k: v[c, lo:hi] for k, v in cov.items()}}
    if future:
        item["future_covariates"] = {k: v[c, hi:hi + future] for k, v in cov.items()}
    return item


def chronos_forecast(pipe, a, split):
    """Median forecasts in MW, shape (days, areas, 24), from the 14 days before each origin."""
    cov, origins = covariates(a), a["origins"][split]
    items = [window(a, cov, c, t - prepare.CONTEXT, t, prepare.HORIZON) for c, t in forecast_pairs(a, split)]
    out = pipe.predict(items, prediction_length=prepare.HORIZON, batch_size=CHRONOS_BATCH)
    median = pipe.quantiles.index(0.5)
    return torch.stack([q[0, median] for q in out]).view(len(origins), len(a["areas"]), -1).cpu().numpy()


def finetune(pipe, a):
    """All weights, on random 14-day windows of train; val loss, one window per val day and area, picks the
    checkpoint."""
    from chronos.chronos2.preprocess import from_list_of_dicts
    cov = covariates(a)
    end = int((a["times"] < prepare.VAL_FROM).sum())
    train = [window(a, cov, c, 0, end) for c in range(len(a["areas"]))]
    val = [window(a, cov, c, t - prepare.CONTEXT, t + prepare.HORIZON) for c, t in forecast_pairs(a, "val")]
    prep = lambda items: from_list_of_dicts(items, prepare.HORIZON, known_covariates_names=COVARIATES)
    out = MODELS_DIR / "chronos2-finetuned"
    pipe = pipe.fit(prep(train), prediction_length=prepare.HORIZON, validation_inputs=prep(val),
                    context_length=prepare.CONTEXT, learning_rate=CHRONOS_LR, num_steps=CHRONOS_STEPS,
                    batch_size=CHRONOS_BATCH, output_dir=str(out), seed=SEED, logging_steps=50, disable_tqdm=True)
    for d in out.glob("checkpoint-*"):  # finetuned-ckpt, the best one, stays
        shutil.rmtree(d)
    return pipe


def train_chronos(name, a):
    """S3 as released, or S4 fine-tuned first; then val, and test once."""
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained(CHRONOS, device_map=DEVICE)
    log(model=name, parameters=sum(p.numel() for p in pipe.model.parameters()), device=DEVICE)
    if name == "chronos2_finetune":
        start = time.time()
        pipe = finetune(pipe, a)
        log(model=name, fine_tuning_steps=CHRONOS_STEPS, minutes=(time.time() - start) / 60)
    start = time.time()
    pred = chronos_forecast(pipe, a, "val")
    save_forecast(name, "val", pred)
    mase = val_mase(pred, a)
    log(model=name, val_mase=mase, val_forecast_seconds=round(time.time() - start), peak_gpu_gb=peak_gpu_gb())
    if SCORE_TEST:
        save_forecast(name, "test", chronos_forecast(pipe, a, "test"))
    return {"best_val_mase": mase}


def main():
    log(settings={k: globals()[k] for k in SETTINGS})
    start = time.time()
    a = prepare.arrays(prepare.load())
    log(areas=len(a["areas"]), hours=len(a["times"]), forecast_days={s: len(o) for s, o in a["origins"].items()},
        load_seconds=round(time.time() - start), device=torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE)
    results = []
    for name in MODELS:
        start = time.time()
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result = (train_chronos if name.startswith("chronos2") else train_net)(name, a)
        results.append({"model": name, **result, "minutes": round((time.time() - start) / 60, 1),
                        "peak_gpu_gb": peak_gpu_gb(), "test_forecast": SCORE_TEST})
        log(**results[-1])
    log(summary=[rounded(r) for r in results])


if __name__ == "__main__":
    main()
