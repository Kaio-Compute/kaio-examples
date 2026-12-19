"""torchinfo printouts of S1 LSTM, S2 BiLSTM, S5 small LSTM, S6 LSTM with attention and Chronos-2 on a real batch of 4
val windows, and of S7 and S8 on 2 val days of every area, into summaries/."""
from pathlib import Path

import numpy as np
import torch
from chronos import Chronos2Pipeline
from torch.utils.data import DataLoader
from torchinfo import summary

import prepare
import train

COLUMNS = ("input_size", "output_size", "num_params", "trainable")


def main():
    a = prepare.arrays(prepare.load())
    out = Path("summaries")
    out.mkdir(exist_ok=True)
    past, future, _ = next(iter(DataLoader(train.Windows(a, train.forecast_pairs(a, "val")[:4]), batch_size=4)))
    days = next(iter(DataLoader(train.Days(a, a["origins"]["val"][:2]), batch_size=2)))
    for name, (x, y) in {"lstm": (past, future), "bilstm": (past, future), "lstm_small": (past, future),
                         "lstm_attention": (past, future), "group_transformer": days[:2],
                         "lstm_attention_group": days[:2]}.items():
        model = train.build(name, len(a["areas"]))
        s = summary(model, input_data=[x, y], col_names=COLUMNS, row_settings=("var_names",), depth=3, verbose=0)
        (out / f"{name}.txt").write_text(str(s), encoding="utf-8")

    # Chronos-2 reads each window as a group of rows: the demand, then each calendar input; only the calendar has
    # future values, and the demand's future is what it forecasts
    model = Chronos2Pipeline.from_pretrained(train.CHRONOS, device_map="cpu").model
    cov = train.covariates(a)
    rows, future_rows, groups = [], [], []
    for g, t in enumerate(a["origins"]["val"][:4]):
        lo, hi = t - prepare.CONTEXT, t + prepare.HORIZON
        rows += [a["demand"][0, lo:t], *(v[0, lo:t] for v in cov.values())]
        future_rows += [np.full(prepare.HORIZON, np.nan), *(v[0, t:hi] for v in cov.values())]
        groups += [g] * (1 + len(cov))
    as_t = lambda x: torch.tensor(np.stack(x), dtype=torch.float32)
    s = summary(model, input_data={"context": as_t(rows), "group_ids": torch.tensor(groups),
                                   "future_covariates": as_t(future_rows), "num_output_patches": 2},
                col_names=COLUMNS, row_settings=("var_names",), depth=3, verbose=0)
    (out / "chronos2.txt").write_text(str(s), encoding="utf-8")
    print("wrote", sorted(p.name for p in out.glob("*.txt")))


if __name__ == "__main__":
    main()
