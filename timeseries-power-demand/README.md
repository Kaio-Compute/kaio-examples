# Forecasting US grid demand on Kaio: LSTMs, a group transformer and Chronos-2

Time-series forecasting on Kaio's T4 GPUs: tomorrow's hourly electricity demand for 49 US grid areas, from models trained from scratch (LSTMs and a small transformer) and from Amazon's pretrained Chronos-2. [walkthrough.ipynb](walkthrough.ipynb) runs it end to end.

| | |
| --- | --- |
| **Task** | Multivariate time-series forecasting, 24 hours ahead: 49 hourly series, one per US grid area |
| **Input** | Per area, the last 336 hours (14 days) of demand with 7 calendar features (336 × 8), and the calendar for the 24 hours ahead (24 × 7) |
| **Predicts** | Demand in MW for each of the next 24 hours, per area: a 49 × 24 forecast, made each day at 00:00 UTC |
| **Metric** | MASE, lower is better: mean absolute error over a weekly-naive forecast's error on train, so 1.0 is weekly-naive level. MAPE alongside |
| **Data** | [EIA-930](https://www.eia.gov/electricity/gridmonitor/), hourly, January 2022 to November 2026: 2.1M readings, split by time; test is 2026. Our splits: [kaio-compute/us-grid-demand-hourly](https://huggingface.co/datasets/kaio-compute/us-grid-demand-hourly) |
| **Models** | LSTMs, an LSTM with attention and a group transformer, from scratch; Chronos-2 (120M parameters), zero-shot and fine-tuned. Best model: [kaio-compute/group-transformer-us-grid-demand](https://huggingface.co/kaio-compute/group-transformer-us-grid-demand) |
| **Compute** | One T4 GPU on Kaio: $5.03 for the whole study |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/task-dark.png">
  <img alt="One ERCOT forecast: 14 days of input, then the next 24 hours, actual against S7, S4 and S1" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/task-light.png">
</picture>

One test forecast for ERCOT (Texas): what every model reads, then what three of them predicted. The day shown is the one where S7's error is its median for ERCOT.

## Findings

**Result:** a 229k-parameter transformer trained from scratch, forecasting all 49 areas together, beats fine-tuned Chronos-2 on test (MASE 0.416 against 0.435) and every LSTM. It trained in 16 minutes on one T4, for $0.21.

| Experiment | Did it work? | Test MASE | Compared with |
| --- | --- | --- | --- |
| A small transformer over all 49 areas at once (S7) | Yes: the best model, and better than S4 in 44 of 49 areas | **0.416** | 0.435, fine-tuned Chronos-2 (S4) |
| Fine-tune Chronos-2 (S4) | Yes: worse than the LSTM as released, better than it once fine-tuned | **0.435** | 0.499 zero-shot (S3); 0.471 LSTM (S1) |
| Attention on a small LSTM (S6) | Yes: 0.018 better than the same LSTM without attention | **0.454** | 0.472 without attention (S5) |
| A smaller LSTM, a fifth of the parameters (S5) | Yes: it scores the same as the larger LSTM | **0.472** | 0.471, the larger LSTM (S1) |
| Read the days both ways (BiLSTM, S2) | No: worse than reading them one way | **0.481** | 0.471 one way (S1) |
| Combine S6 and S7 (S8) | No: worse than S7 alone, though better than S6 | **0.435** | 0.416 (S7) and 0.454 (S6) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/results-dark.png">
  <img alt="Test MASE of every model, best first, with 95% CIs" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/results-light.png" width="760">
</picture>

- **Every trained model beats repeating yesterday** (0.671) by about a third. The operators' own forecasts average 0.785, but in a typical area they're level with S7: see [what the scores mean](#what-the-scores-mean).
- **The whole study cost $5.03 on Kaio,** every job on one T4. [Why the models rank as they do](#why-the-models-rank-as-they-do) explains the order.

### What the scores mean

**S7's forecasts are off by 4.5% of demand on average** (its MAPE), hour by hour, a day ahead: about 450 MW an hour for an area using 10,000 MW. MASE divides that error by what repeating last week got wrong on train: at 0.416, S7's errors are 42% of it.

| Forecast for the next 24 hours | Off by (MAPE) | Test MASE |
| --- | --- | --- |
| Repeat last week | 11.4% | 1.132 |
| The operators' own forecasts | 7.8% | 0.785 |
| Repeat yesterday | 6.7% | 0.671 |
| Chronos-2, fine-tuned (S4) | 4.4% | 0.435 |
| Group transformer (S7) | **4.5%** | **0.416** |

- **Good for a model with no weather:** about a third less error than repeating yesterday and 60% less than repeating last week, from 14 days of demand and the calendar alone.
- **The win over Chronos-2 is narrow:** 0.019 on MASE [0.014, 0.025], in 44 of 49 areas; on MAPE the two are level. What stands out is the size: S7 is 500 times smaller and trained in 16 minutes.
- **The operators' average hides a split:** in a typical area they're level with S7 (median area MASE 0.383 against 0.378, MAPE 3.7% against 3.6%). They're better than S7 in 22 of 49 areas, among them 6 of the 10 largest: ERCOT, Southern Company, TVA, NYISO, FPL and ISO-NE. Their 0.785 comes from 8 areas whose reported forecasts are 15% to 49% off, such as PSEI and FPC.
- **A benchmark, not an operator's forecast:** no model here sees weather, and the operators' forecasts do.

## Why it's exciting

- **A small model beat a foundation model:** S7 is 500 times smaller than Chronos-2 and trained from scratch in 16 minutes.
- **The test is clean:** it is 2026, after Chronos-2's release, so its pretraining can't have seen it.
- **There's a real bar:** the data carries each operator's own forecast, made with weather, and S7 is level with it in a typical area without any.
- Chronos-2 forecasts series it has never seen, and fine-tunes like a language model.

## Setup

Python 3.11 locally; jobs run on Kaio's runtime (PyTorch 2.14, Python 3.12).

```bash
cd timeseries-power-demand
python -m venv .venv && source .venv/Scripts/activate  # .venv/bin/activate on Linux and macOS
python -m pip install "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
pip install -r requirements-local.txt
python score.py           # self-check
hf download kaio-compute/us-grid-demand-hourly --repo-type dataset --include "*.parquet" --local-dir data/splits
rm -r data/splits/.cache  # the download's own bookkeeping
python baselines.py && python score.py val
```

`python prepare.py` rebuilds the same splits from EIA's files (430 MB).

`requirements-local.txt` pins everything the scripts and the notebook import; `requirements.txt` is what a job installs on top of Kaio's runtime.

## Run it on Kaio

Training runs on Kaio; the data, baselines and scoring run on your machine. Either run [walkthrough.ipynb](walkthrough.ipynb) top to bottom, or from a terminal:

```bash
export KAIO_API_KEY=<your key>    # from the Projects page at kaion5.com
kaio datasets upload power-demand-splits data/splits
kaio run . -e train.py -i ml.g4dn.xlarge -d power-demand-splits -n power-demand --max-hours 12
kaio logs <job name> -f
kaio download <job name> runs/power-demand
cp runs/power-demand/results/*.npy results/ && python score.py test
```

- **From a terminal, one job trains all eight models,** one after another on one T4; the notebook runs them as the study did, in five jobs. Our runs of them took 6.9 hours and $4.66 in all. Running the notebook again from the top took 6.9 hours and $4.64, and gave the same test MASE for every model but S8 (0.435 against 0.434).
- **The settings at the top of `train.py`** are what the job runs: which models, epochs, batch size, learning rates, and whether test is scored. `MODELS = ["group_transformer"]` runs S7 alone.
- **The log** has one JSON line per epoch: train loss, val MASE, the best so far, learning rate and GPU memory. Then each model's result, and a summary at the end.
- **The upload** is `train.py`, `prepare.py`, `score.py` and `requirements.txt`, 30 KB; `.kaioignore` leaves out the rest.

## The question

How far does a pretrained time-series model like Chronos-2 get against models trained from scratch on the same data and inputs, and what does fine-tuning add?

## The business problem

Grid operators, utilities and energy traders forecast tomorrow's demand every day to plan generation and buy power. A few percent of error is real money: generation committed that isn't needed, or bought late at peak prices.

## The models

Defined in full in [PIPELINE.md](PIPELINE.md). Every model sees the same 14 days of demand and the same calendar.

- **S0, [baselines](PIPELINE.md#s0-naive-baselines):** tomorrow repeats today (daily naive), or the same day last week (weekly naive).
- **Bar, the operators' forecasts:** each area's own day-ahead forecast, as reported to EIA. Made with weather forecasts, which no model here has.
- **S1, [LSTM](PIPELINE.md#s1-lstm):** 2 layers, 285k parameters, from scratch.
- **S2, [BiLSTM](PIPELINE.md#s2-bilstm):** the same read both ways, 652k parameters, from scratch.
- **S3, [Chronos-2 zero-shot](PIPELINE.md#s3-chronos-2-zero-shot):** 120M parameters, as released.
- **S4, [Chronos-2 fine-tuned](PIPELINE.md#s4-chronos-2-fine-tuned):** S3 trained further on train.
- **S5, [small LSTM](PIPELINE.md#s5-small-lstm):** S1 at 1 layer, 52k parameters, from scratch; added after the first run.
- **S6, [small LSTM with attention](PIPELINE.md#s6-small-lstm-with-attention):** S5, then each hour ahead attends over the 14 days; 62k parameters, from scratch.
- **S7, [group transformer](PIPELINE.md#s7-group-transformer):** all 49 areas at once, a token a day, each window scaled on its own; 229k parameters, from scratch.
- **S8, [S6 and S7 combined](PIPELINE.md#s8-s6-and-s7-combined):** S6's LSTM and attention with S7's scaling and areas together; 165k parameters, from scratch.

## Use cases

- Day-ahead demand forecasts for a utility, a retailer or a trading desk.
- Any hourly series with calendar effects: call volumes, web traffic, store footfall.
- A template for comparing a foundation model with a custom one on your own data.

## Data

**Source:** [EIA-930 Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/), the U.S. Energy Information Administration's six-month files. Public domain.

- **Kept:** demand (`Demand (MW) (Adjusted)`) and the operator's forecast (`Demand Forecast (MW)`), hourly, January 2022 to November 2026.
- **Areas:** the 49 balancing authorities with demand in at least 99% of hours, averaging at least 100 MW. They range from PJM (94 GW on average) to small Florida utilities.
- **Missing hours:** 0.07%. S1 and S2 carry the last reading forward over them, the later models trained from scratch see them as −10 after scaling, and Chronos-2 as gaps; target hours with no reading are left out of the score.
- **Our copy:** split by `prepare.py` into `data/splits/`, kept as the Kaio dataset `power-demand-splits` for the jobs, and on Hugging Face as [kaio-compute/us-grid-demand-hourly](https://huggingface.co/datasets/kaio-compute/us-grid-demand-hourly).

**Splits,** by time, made first:

| Split | Hours | Rows | Forecast days |
| --- | --- | --- | --- |
| train | 2022-01-01 to 2025-03-14 | 1,374,744 | 1,155 |
| val | 2025-03-15 to 2025-12-31 | 343,392 | 292 |
| test | 2026-01-01 to 2026-11-30 | 392,784 | 334 |

Test is 2026. The days before it go 80/20 into train and val.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/splits-dark.png">
  <img alt="Total demand of the 49 areas, daily, from 2022 to November 2026, with the train, val and test periods" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/splits-light.png">
</picture>

## Datasets

| Where | Name | Holds |
| --- | --- | --- |
| Local | `data/splits/` | The three splits, from `prepare.py` |
| Kaio | `power-demand-splits` | The same files, for the jobs |
| Hugging Face | [kaio-compute/us-grid-demand-hourly](https://huggingface.co/datasets/kaio-compute/us-grid-demand-hourly) | The same files, public, with a [dataset card](DATASET_CARD.md) |

## Metric

**MASE:** an area's mean absolute error over the 24 hours, divided by its weekly-naive error on train, then averaged over areas and days. Lower is better.

- 95% CIs resample whole days, 2,000 times, so a day's areas move together.
- Gaps between models are paired: the same days, resampled together.
- **MAPE** is there to read as a percentage.

## Published results: the bar

The operators publish their own day-ahead forecasts, and our scorer scores them like any model. They are no better than daily naive on val and worse on test, as 8 areas' reported forecasts are far off; in a typical area they're level with S7 ([what the scores mean](#what-the-scores-mean)).

| | Val MASE | Test MASE | Test MAPE |
| --- | --- | --- | --- |
| Daily naive (S0) | 0.601 [0.582, 0.619] | 0.671 [0.652, 0.691] | 6.7% |
| Operators' forecasts | 0.603 [0.594, 0.612] | 0.785 [0.772, 0.800] | 7.8% |
| Weekly naive (S0) | 0.979 [0.945, 1.014] | 1.132 [1.101, 1.164] | 11.4% |

## Results

Test is 2026, scored once per model; val picked each model's epoch or checkpoint. CIs resample whole days.

| Model | Val MASE | Test MASE [95% CI] | Test MAPE | Test gap to S1 [95% CI] |
| --- | --- | --- | --- | --- |
| S7, group transformer | 0.357 | **0.416** [0.409, 0.424] | 4.5% | −0.055 [−0.061, −0.049] |
| S8, S6 and S7 combined | 0.376 | 0.435 [0.427, 0.445] | 4.6% | −0.035 [−0.041, −0.029] |
| S4, Chronos-2 fine-tuned | 0.380 | 0.435 [0.427, 0.445] | 4.4% | −0.035 [−0.040, −0.030] |
| S6, small LSTM with attention | 0.392 | 0.454 [0.445, 0.464] | 4.7% | −0.016 [−0.020, −0.013] |
| S1, LSTM | 0.408 | 0.471 [0.462, 0.481] | 4.8% | |
| S5, small LSTM | 0.414 | 0.472 [0.463, 0.482] | 5.1% | +0.002 [−0.002, +0.005] |
| S2, BiLSTM | 0.413 | 0.481 [0.472, 0.491] | 4.9% | +0.010 [+0.006, +0.014] |
| S3, Chronos-2 zero-shot | 0.442 | 0.499 [0.489, 0.511] | 5.1% | +0.029 [+0.022, +0.036] |
| S0, daily naive | 0.601 | 0.671 [0.652, 0.691] | 6.7% | |
| Operators' forecasts | 0.603 | 0.785 [0.772, 0.800] | 7.8% | |

- **S7 is best:** ahead of fine-tuned Chronos-2 by 0.019 [0.014, 0.025] on test, in 44 of 49 areas, and of S1 in all 49. On MAPE the two are level.
- **Fine-tuning pays:** as released (S3), Chronos-2 is worse than the LSTM; fine-tuned (S4), it beats every LSTM and scores the same as S8.
- **Attention helps an LSTM, size doesn't:** S6 gains 0.018 [0.015, 0.021] on S5 with attention alone. S5, a fifth of S1's parameters, scores the same as S1; reading the days both ways (S2) is worse.
- **Combining S6 and S7 didn't help:** S8 is worse than S7 alone, by 0.019 [0.015, 0.024], though better than S6.
- **Every model beats the operators' average** on MASE, but not area by area: the operators are better than S7 in 22 of 49 ([what the scores mean](#what-the-scores-mean)). Every trained model beats daily naive by about a third.
- S1 and S2 ran with gaps filled by the last reading; the rest from scratch with gaps marked. Gaps are 0.05% of train hours.

**Training curves.** Val MASE after each epoch; dots mark the epochs S1 and S7 kept. S7 was still improving at the 20-epoch cap; S1 peaked at epoch 7.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/curves-dark.png">
  <img alt="Val MASE per epoch for S1, S2, S5, S6, S7 and S8, with fine-tuned Chronos-2's best as a line" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/curves-light.png" width="760">
</picture>

## Why the models rank as they do

In the first run fine-tuned Chronos-2 beat the LSTMs. Amazon's [Chronos-2 paper](https://arxiv.org/abs/2510.15821) never ran that matchup: "We compare Chronos-2 only with the aforementioned models and exclude task-specific deep learning models from our evaluation". We put forward hypotheses for why it won, then built S6 and S7 to test them; S7 went on to beat it. [walkthrough.ipynb](walkthrough.ipynb) section 9 has the checks.

**1. Chronos-2 starts from far more data. True, but not needed here.**
- The LSTMs learn from 49 areas over 3.2 years: about three of each summer and each holiday. S1's train loss kept falling (L1 0.224 to 0.158) while its val MASE was best at epoch 7. S5, a fifth its size, scores the same.
- Chronos-2 comes pretrained. The paper's "Real univariate datasets used for pretraining Chronos-2" include hourly energy series (Electricity, London Smart Meters, Buildings 900K), none of them EIA's. Its skills beyond single series "rely entirely on synthetic data".
- S7 learns from the same 49 areas as the LSTMs and beats Chronos-2, so the data was enough for a model shaped to it.

**2. Chronos-2 rescales every window; the LSTMs don't. Supported.**
- From the paper: "Input time series (targets and covariates) are first normalized using a robust scaling scheme". The LSTMs scale each area by its fixed 2022–25 mean and spread.
- Demand has moved since train: in 2026 the median area runs 5% above its train mean, the furthest 25% above.
- S4's lead over S1 is 0.055 on the 16 areas that moved most and 0.030 on the 16 steadiest. S7 also scales each window, and its lead grows the same way, from 0.047 to 0.068.

**3. Attention reads the whole 14 days at once. Supported by S6.**
- Chronos-2 attends across 16-hour patches of the 14 days; an LSTM passes the 336 hours through its state one at a time.
- S6 is S5 with attention over the past hours and nothing else changed: 0.018 better on test.

**4. Areas together, which Chronos-2 offered and the run didn't use. Likely the biggest part.**
- Chronos-2's group attention shares information "across multiple time series within a group", but here each area was forecast alone. S7 shares across all 49.
- S7's lead is biggest on the hardest quarter of days, when demand moved most from the day before: 0.658, against 0.725 for Chronos-2 and 0.772 for S1. Our reading: on those days other areas' last days carry what an area's own history doesn't, such as weather moving across neighbouring grids. On the calmest quarter Chronos-2 is still best (0.228, S7 0.245).
- Not isolated: S7 also differs in its day tokens, its scaling and a learned embedding per area. The LSTMs never know which area they forecast, though the same 49 areas are in train, val and test, so they could have had one too.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/hard_days-dark.png">
  <img alt="Test MASE of S1, S4 and S7 on the calmest quarter of days, the middle half and the hardest quarter" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/hard_days-light.png" width="680">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/per_area-dark.png">
  <img alt="Each area's test MASE, S4 against S7: 44 of 49 areas sit below the diagonal" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/timeseries-power-demand/figures/per_area-light.png" width="420">
</picture>

**Why S8 falls short of S7.** S8 fits train more closely than S7 (L1 0.141 against 0.149, at the epochs each kept) and scores worse on val, so its hour-by-hour LSTM path likely overfits. Its areas also meet only once, on each area's summary of the 14 days; S7's meet on every day of the window.

**Still unused by every model: weather.** "The largest gains with ICL are observed on tasks with covariates", and Amazon's [blog](https://www.amazon.science/blog/introducing-chronos-2-from-univariate-to-universal-forecasting) names "weather forecasts" as a known future covariate. The only covariates here are the calendar; the operators' forecasts use weather.

## Conclusion

- **Shape the model to the data.** Seeing all 49 areas at once, a token a day, each window scaled on its own, a 229k-parameter transformer beat 120M-parameter Chronos-2 fine-tuned (test MASE 0.416 against 0.435), after 16 minutes on one T4.
- **Fine-tuning a pretrained forecaster is the strong default:** with no architecture work it beat every LSTM. Zero-shot is a quick baseline, a quarter better than daily naive.
- **Give an LSTM attention, not size:** attention gained 0.018; five times the parameters gained nothing.
- **More parts isn't better:** S8, S6 and S7 combined, scored worse than S7 alone.
- **One run per model:** the CIs cover days, not training seeds. S7 was still improving at the 20-epoch cap.
- **The whole study cost $5.03 on Kaio:** the timing run $0.37, the full run $3.48, then S5 $0.18, S6 $0.45, S7 $0.21 and S8 $0.34.
- **Chronos-3** came out on 6 Dec 2026, too late for this study. Amazon says "even the smallest Chronos-3 model is more accurate than Chronos-2" ([chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)).

## Experiments

The plan: every run, planned ones first. Machine: `ml.g4dn.xlarge`, one T4.

| Run | What it tests | Machine | Time | Result | Cost |
| --- | --- | --- | --- | --- | --- |
| `walkthrough.ipynb` | The notebook top to bottom: its five jobs again, as a reader would run them | T4 | 6.9 h | Same test MASE for every model but S8, 0.435 against 0.434. Six of the eight models' forecasts match the first runs bit for bit; S6 and S8, the LSTMs with attention, differ slightly, as GPU arithmetic isn't fully repeatable. S8's best val came at epoch 12, stopped at 17; the README's S8 numbers are from this run | $4.64 |
| `power-demand-1-epoch` | `train.py` with `EPOCHS = 1`, `CHRONOS_STEPS = 100`, `SCORE_TEST = False`: time and memory of each part | T4 | 32 min | An epoch: LSTM 4.8 min, 3.2 GB; BiLSTM 12.2 min, 5.2 GB. Chronos-2: 1.35 s a step, 3.3 min a val pass (every 100 steps), 8.7 GB. So the full run takes at most about 8 h | $0.37 |
| `power-demand-lstm-attention-group` | `train.py` with `MODELS = ["lstm_attention_group"]`: S8, S6 and S7 combined, run because both beat S1 and S5 on val | T4 | 30 min | Test MASE 0.434, level with S4 and behind S7; best val at epoch 8, stopped at 13, 123 s an epoch | $0.34 |
| `power-demand-lstm-attention` | `train.py` with `MODELS = ["lstm_attention"]`: S6, whether reading the 14 days directly helps | T4 | 40 min | Test MASE 0.454, 0.018 better than S5; best val at epoch 13, stopped at 18, 122 s an epoch | $0.45 |
| `power-demand-group-transformer` | `train.py` with `MODELS = ["group_transformer"]`: S7, all areas at once with each window scaled on its own | T4 | 19 min | Test MASE 0.416, the best; best val at epoch 19 of the 20 allowed, 47 s an epoch | $0.21 |
| `power-demand-lstm-small` | `train.py` with `MODELS = ["lstm_small"]`: S5, with missing readings marked as −10 | T4 | 16 min | Test MASE 0.472, the same as S1; best val at epoch 17 of the 20 allowed, 39 s an epoch | $0.18 |
| `power-demand` | `train.py` with `MODELS = ["chronos2_zeroshot", "lstm", "chronos2_finetune", "bilstm"]`: S3, S1, S4, S2 in turn, S1 and S2 with gaps filled by the last reading, val picking each one's weights, then test once | T4 | 5.1 h | Test MASE: S4 0.435, S1 0.471, S2 0.481, S3 0.499 | $3.48 |
| Baselines (local) | S0 and the operators' forecasts | Laptop CPU | seconds | Above | $0 |

## Files

| File | What it does |
| --- | --- |
| [prepare.py](prepare.py) | Downloads EIA-930, keeps the 49 areas, splits by time |
| [score.py](score.py) | MASE and MAPE with bootstrap CIs and paired gaps; `demo()` self-check |
| [baselines.py](baselines.py) | S0 and the operators' forecasts |
| [train.py](train.py) | The job's one entry point: S1–S8, trained in turn, with the settings at the top |
| [summary.py](summary.py) | torchinfo printouts into [summaries/](summaries/) |
| [figures.py](figures.py) | The figures, light and dark, into [figures/](figures/); the notebook draws the same ones |

## Third-party code and data

- **EIA-930:** U.S. Energy Information Administration, public domain.
- **Chronos-2:** [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) and [chronos-forecasting](https://github.com/amazon-science/chronos-forecasting), Apache-2.0.
- **holidays:** [python-holidays](https://github.com/vacanza/holidays), MIT.

## Licence

MIT, as the repo: [LICENSE](../LICENSE).

Happy experimenting!
