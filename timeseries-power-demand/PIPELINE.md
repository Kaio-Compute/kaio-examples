# Pipeline

Every model gets the same job: from an area's last 14 days of demand and the calendar, forecast its next 24 hours.

## The problem

- **Unit:** one forecast, for one grid area, made at 00:00 UTC for the 24 hours that follow.
- **Input:** the area's demand for the last 336 hours, and 7 calendar inputs for those hours and the 24 ahead.
- **Target:** demand in MW for each of the next 24 hours. Float, so regression.
- **Output:** 24 numbers in MW. Chronos-2 forecasts quantiles; its median is the forecast.
- **Features:**
  - demand, past hours only, standardised with train's mean and std. A missing reading is −10, below any real hour (the lowest is −6.9), so the models trained from scratch see the gap rather than a guess ([`Windows`](train.py#L173-L190)); S1 and S2 get the last reading instead, as in their first run (`FILLED`). Chronos-2 gets gaps as missing values, which it handles itself;
  - hour of day, day of week and day of year as sine and cosine pairs, in the area's local time;
  - a US federal holiday flag, on the local date ([`calendar`](prepare.py#L89-L96)).
- **Never a feature:** demand at or after the forecast hour; the operator's forecast; any statistic of val or test. Scaling uses train only ([`arrays`](prepare.py#L99-L116)).
- **Metric:** MASE, each area's mean absolute error over its weekly-naive error on train, averaged over areas and days ([`score.py`](score.py#L23-L28)). Lower is better; 1.0 is weekly-naive level. MAPE is shown too.
- **Loss:** S1, S2, S5–S8 minimise L1 on each area's z-scored demand, skipping hours with no reading ([`masked_l1`](train.py#L226-L228)). Chronos-2 minimises its quantile loss.

### Splits

Made by time before anything else, never shuffled ([`split`](prepare.py#L70-L73)).

| Split | Hours | Forecast days | Used for |
| --- | --- | --- | --- |
| train | 2022-01-01 to 2025-03-14 | 1,155 | Fitting |
| val | 2025-03-15 to 2025-12-31 | 292 | Picking each model's epoch or checkpoint |
| test | 2026-01-01 to 2026-11-30 | 334 | Scored once per model, at the end |

- Test first: all of 2026 to the end of November, after Chronos-2's release in October 2025.
- Then the days before it: the first 80% are train, the last 20% val.
- A forecast's 14 days of input may reach back into the split before; its 24 target hours never leave its split.

### Training data used

- **S1, S2, S5:** every hour of train as a forecast start, with 14 days before it and 24 hours after it inside train: 1,356,834 windows, all of them each epoch, cut by a PyTorch `DataLoader` with 4 workers ([`Windows`](train.py#L173-L190), [`train_pairs`](train.py#L202-L208)).
- **S6:** the same windows as S1.
- **S7, S8:** the same forecast starts, 27,692 of them, each with all 49 areas at once: 10 starts (490 windows) a step ([`Days`](train.py#L193-L199)).
- **S4:** random 14-day windows of train, 256 a step, for 2,000 steps ([`finetune`](train.py#L338-L353)).
- **S0, S3:** nothing; they're not trained.

## Models

| ID | Model | Trained | Parameters | Code |
| --- | --- | --- | --- | --- |
| S0 | Daily naive, weekly naive | No | 0 | [baselines.py](baselines.py) |
| Bar | Each operator's own day-ahead forecast, from EIA | Not by us | – | [baselines.py](baselines.py#L24-L25) |
| S1 | LSTM | From scratch | 284,952 | [train.py](train.py#L60-L75) |
| S2 | BiLSTM | From scratch | 651,544 | [train.py](train.py#L60-L75) |
| S3 | Chronos-2, zero-shot | No | 119,477,664 | [train.py](train.py#L329-L335) |
| S4 | Chronos-2, fine-tuned | All weights | 119,477,664 | [train.py](train.py#L338-L353) |
| S5 | Small LSTM | From scratch | 51,864 | [train.py](train.py#L60-L75) |
| S6 | Small LSTM with attention | From scratch | 61,505 | [train.py](train.py#L92-L112) |
| S7 | Group transformer: all areas at once | From scratch | 228,888 | [train.py](train.py#L115-L139) |
| S8 | S6 and S7 combined | From scratch | 164,609 | [train.py](train.py#L142-L159) |

### S0: naive baselines

- **Daily naive:** each hour repeats the same hour the day before.
- **Weekly naive:** each hour repeats the same hour a week before.

### S1: LSTM

```
14 days x 8 inputs ──> LSTM, 2 layers ──> last state (128)
                                              │
next 24 h x 7 calendar inputs ──flatten──> concat (296) ──> Linear 256, GELU ──> Linear 24 ──> 24 hourly demands
```

| Block | Layers | Shape in → out | Parameters |
| --- | --- | --- | --- |
| Encoder | LSTM, 2 layers, hidden 128, dropout 0.1 | 4 × 336 × 8 → 4 × 336 × 128 | 202,752 |
| Head | Linear 296 → 256, GELU, dropout 0.1, Linear 256 → 24 | 4 × 296 → 4 × 24 | 82,200 |

- **Inputs per hour:** z-scored demand and the 7 calendar inputs ([`Windows`](train.py#L173-L190)).
- **Head input:** the top layer's final state and the next 24 hours' calendar inputs, flattened (24 × 7 = 168).
- **Training:** AdamW at 1e-3, batches of 512, gradients clipped at 1. Val MASE is scored every epoch; `ReduceLROnPlateau` cuts the learning rate ×0.3 after one epoch without improvement, and training stops 5 epochs after the best or at 20 epochs, keeping the best epoch's weights ([`train_net`](train.py#L270-L313)).

```
============================================================================================================================================
Layer (type (var_name))                  Input Shape               Output Shape              Param #                   Trainable
============================================================================================================================================
Forecaster (Forecaster)                  [4, 336, 8]               [4, 24]                   --                        True
├─LSTM (encoder)                         [4, 336, 8]               [4, 336, 128]             202,752                   True
├─Sequential (head)                      [4, 296]                  [4, 24]                   --                        True
│    └─Linear (0)                        [4, 296]                  [4, 256]                  76,032                    True
│    └─GELU (1)                          [4, 256]                  [4, 256]                  --                        --
│    └─Dropout (2)                       [4, 256]                  [4, 256]                  --                        --
│    └─Linear (3)                        [4, 256]                  [4, 24]                   6,168                     True
============================================================================================================================================
Total params: 284,952
Trainable params: 284,952
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 272.83
============================================================================================================================================
Input size (MB): 0.05
Forward/backward pass size (MB): 1.39
Params size (MB): 1.14
Estimated Total Size (MB): 2.57
============================================================================================================================================
```

### S2: BiLSTM

The same, with a bidirectional encoder. The 14 days are read forwards and backwards; the head gets both directions' final states (2 × 128). All 14 days are past, so reading them backwards can't see the future.

| Block | Layers | Shape in → out | Parameters |
| --- | --- | --- | --- |
| Encoder | Bidirectional LSTM, 2 layers, hidden 128 each way, dropout 0.1 | 4 × 336 × 8 → 4 × 336 × 256 | 536,576 |
| Head | Linear 424 → 256, GELU, dropout 0.1, Linear 256 → 24 | 4 × 424 → 4 × 24 | 114,968 |

```
============================================================================================================================================
Layer (type (var_name))                  Input Shape               Output Shape              Param #                   Trainable
============================================================================================================================================
Forecaster (Forecaster)                  [4, 336, 8]               [4, 24]                   --                        True
├─LSTM (encoder)                         [4, 336, 8]               [4, 336, 256]             536,576                   True
├─Sequential (head)                      [4, 424]                  [4, 24]                   --                        True
│    └─Linear (0)                        [4, 424]                  [4, 256]                  108,800                   True
│    └─GELU (1)                          [4, 256]                  [4, 256]                  --                        --
│    └─Dropout (2)                       [4, 256]                  [4, 256]                  --                        --
│    └─Linear (3)                        [4, 256]                  [4, 24]                   6,168                     True
============================================================================================================================================
Total params: 651,544
Trainable params: 651,544
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 721.62
============================================================================================================================================
Input size (MB): 0.05
Forward/backward pass size (MB): 2.76
Params size (MB): 2.61
Estimated Total Size (MB): 5.41
============================================================================================================================================
```

### S3: Chronos-2, zero-shot

[Chronos-2](https://huggingface.co/amazon/chronos-2) is Amazon's pretrained forecaster. It reads a group of rows per forecast: the demand, then each calendar input. Only the calendar rows have values for the 24 hours ahead.

```
demand (336 h) ───────────────┐
7 calendar rows (336 h + 24 h) ┴─> patches of 16 h ──> 12 transformer blocks ──> 21 quantiles x 24 h ──> median
```

| Block | Layers | Shape in → out | Parameters |
| --- | --- | --- | --- |
| Patch embedding | Residual MLP, 48 → 3,072 → 768 | 32 rows × 21 patches × 48 → × 768 | 2,548,224 |
| Encoder | 12 blocks: time attention, group attention across the rows, MLP | 32 × 24 × 768 → same | 113,273,856 |
| Output | Residual MLP, 768 → 3,072 → 336 (21 quantiles × 16 hours) | 32 × 2 × 768 → 32 × 2 × 336 | 3,653,280 |
| Other | Row-type embedding, final layer norm | | 2,304 |

- **Used as released**, on the same 336 hours of input ([`chronos_forecast`](train.py#L329-L335)).
- **Group attention** is how the calendar rows inform the demand row.
- **Each area alone:** `cross_learning` stays off, so the 49 areas don't share information.

```
===============================================================================================================================================================================
Layer (type (var_name))                                                     Input Shape               Output Shape              Param #                   Trainable
===============================================================================================================================================================================
Chronos2Model (Chronos2Model)                                               --                        --                        --                        True
├─InstanceNorm (instance_norm)                                              [32, 336]                 [32, 336]                 --                        --
├─Patch (patch)                                                             [32, 336]                 [32, 21, 16]              --                        --
├─Patch (patch)                                                             [32, 336]                 [32, 21, 16]              --                        --
├─ResidualBlock (input_patch_embedding)                                     [32, 21, 48]              [32, 21, 768]             --                        True
│    └─Linear (hidden_layer)                                                [32, 21, 48]              [32, 21, 3072]            150,528                   True
│    └─ReLU (act)                                                           [32, 21, 3072]            [32, 21, 3072]            --                        --
│    └─Linear (output_layer)                                                [32, 21, 3072]            [32, 21, 768]             2,360,064                 True
│    └─Dropout (dropout)                                                    [32, 21, 768]             [32, 21, 768]             --                        --
│    └─Linear (residual_layer)                                              [32, 21, 48]              [32, 21, 768]             37,632                    True
├─Embedding (shared)                                                        [32, 1]                   [32, 1, 768]              1,536                     True
├─InstanceNorm (instance_norm)                                              [32, 24]                  [32, 24]                  --                        --
├─ResidualBlock (input_patch_embedding)                                     [32, 2, 48]               [32, 2, 768]              (recursive)               True
│    └─Linear (hidden_layer)                                                [32, 2, 48]               [32, 2, 3072]             (recursive)               True
│    └─ReLU (act)                                                           [32, 2, 3072]             [32, 2, 3072]             --                        --
│    └─Linear (output_layer)                                                [32, 2, 3072]             [32, 2, 768]              (recursive)               True
│    └─Dropout (dropout)                                                    [32, 2, 768]              [32, 2, 768]              --                        --
│    └─Linear (residual_layer)                                              [32, 2, 48]               [32, 2, 768]              (recursive)               True
├─Chronos2Encoder (encoder)                                                 --                        --                        --                        True
│    └─Dropout (dropout)                                                    [32, 24, 768]             [32, 24, 768]             --                        --
│    └─ModuleList (block)                                                   --                        --                        --                        True
│    │    └─Chronos2EncoderBlock (0)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (1)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (2)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (3)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (4)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (5)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (6)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (7)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (8)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (9)                                        [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (10)                                       [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    │    └─Chronos2EncoderBlock (11)                                       [32, 24, 768]             [32, 24, 768]             9,439,488                 True
│    └─Chronos2LayerNorm (final_layer_norm)                                 [32, 24, 768]             [32, 24, 768]             768                       True
│    └─Dropout (dropout)                                                    [32, 24, 768]             [32, 24, 768]             --                        --
├─ResidualBlock (output_patch_embedding)                                    [32, 2, 768]              [32, 2, 336]              --                        True
│    └─Linear (hidden_layer)                                                [32, 2, 768]              [32, 2, 3072]             2,362,368                 True
│    └─ReLU (act)                                                           [32, 2, 3072]             [32, 2, 3072]             --                        --
│    └─Linear (output_layer)                                                [32, 2, 3072]             [32, 2, 336]              1,032,528                 True
│    └─Dropout (dropout)                                                    [32, 2, 336]              [32, 2, 336]              --                        --
│    └─Linear (residual_layer)                                              [32, 2, 768]              [32, 2, 336]              258,384                   True
===============================================================================================================================================================================
Total params: 119,477,664
Trainable params: 119,477,664
Non-trainable params: 0
Total mult-adds (Units.GIGABYTES): 3.68
===============================================================================================================================================================================
Input size (MB): 0.05
Forward/backward pass size (MB): 939.93
Params size (MB): 477.91
Estimated Total Size (MB): 1417.89
===============================================================================================================================================================================
```

### S4: Chronos-2, fine-tuned

S3's model with every weight trained further on train ([`finetune`](train.py#L338-L353)).

- **Windows:** random 14-day windows of train with their next 24 hours, 256 a step.
- **Optimiser:** AdamW at 1e-5, decaying linearly.
- **Picking the checkpoint:** val loss every 100 steps; the best is kept.

### S5: small LSTM

Added after the first run: S1 made smaller, one layer of 64 and a head 128 wide, 5.5 times fewer parameters. S1's val MASE levelled off by epoch 4 to 7 while its train loss kept falling, so this tests whether S1's size helps.

| Block | Layers | Shape in → out | Parameters |
| --- | --- | --- | --- |
| Encoder | LSTM, 1 layer, hidden 64 | 4 × 336 × 8 → 4 × 336 × 64 | 18,944 |
| Head | Linear 232 → 128, GELU, dropout 0.1, Linear 128 → 24 | 4 × 232 → 4 × 24 | 32,920 |

```
============================================================================================================================================
Layer (type (var_name))                  Input Shape               Output Shape              Param #                   Trainable
============================================================================================================================================
Forecaster (Forecaster)                  [4, 336, 8]               [4, 24]                   --                        True
├─LSTM (encoder)                         [4, 336, 8]               [4, 336, 64]              18,944                    True
├─Sequential (head)                      [4, 232]                  [4, 24]                   --                        True
│    └─Linear (0)                        [4, 232]                  [4, 128]                  29,824                    True
│    └─GELU (1)                          [4, 128]                  [4, 128]                  --                        --
│    └─Dropout (2)                       [4, 128]                  [4, 128]                  --                        --
│    └─Linear (3)                        [4, 128]                  [4, 24]                   3,096                     True
============================================================================================================================================
Total params: 51,864
Trainable params: 51,864
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 25.59
============================================================================================================================================
Input size (MB): 0.05
Forward/backward pass size (MB): 0.69
Params size (MB): 0.21
Estimated Total Size (MB): 0.95
============================================================================================================================================
```

### S6: small LSTM with attention

Added after the first run, to test whether reading the 14 days directly helps: S5's LSTM, then each of the 24 hours ahead attends over all 336 past hours ([`AttentionForecaster`](train.py#L92-L112)).

```
14 days x 8 inputs ──> LSTM 64 ──> an output per past hour, with that hour's inputs ──> keys and values
                           └──> last state ─┐
next 24 h of calendar, hour by hour ────────┴──> a query per hour ──> attention, 4 heads ──> MLP ──> its demand
```

| Block | Layers | Shape in → out | Parameters |
| --- | --- | --- | --- |
| Encoder | LSTM, 1 layer, hidden 64 | 4 × 336 × 8 → 4 × 336 × 64 | 18,944 |
| Query | Linear 71 → 64: the last state and the hour's calendar | 4 × 24 × 71 → 4 × 24 × 64 | 4,608 |
| Memory | Linear 72 → 64: each past hour's output and inputs | 4 × 336 × 72 → 4 × 336 × 64 | 4,672 |
| Attention | 4 heads, width 64 | 4 × 24 × 64 → same | 16,640 |
| Head | Linear 128 → 128, GELU, dropout 0.1, Linear 128 → 1, shared by the 24 hours | 4 × 24 × 128 → 4 × 24 | 16,641 |

- **Why the inputs too:** a past hour's own demand sits beside the LSTM's output, so an hour ahead can copy the same hour yesterday or last week.
- **Training:** as S1.

```
=================================================================================================================================================
Layer (type (var_name))                       Input Shape               Output Shape              Param #                   Trainable
=================================================================================================================================================
AttentionForecaster (AttentionForecaster)     [4, 336, 8]               [4, 24]                   --                        True
├─LSTM (encoder)                              [4, 336, 8]               [4, 336, 64]              18,944                    True
├─Linear (query)                              [4, 24, 71]               [4, 24, 64]               4,608                     True
├─Linear (memory)                             [4, 336, 72]              [4, 336, 64]              4,672                     True
├─MultiheadAttention (attend)                 [4, 24, 64]               [4, 24, 64]               16,640                    True
├─Sequential (head)                           [4, 24, 128]              [4, 24, 1]                --                        True
│    └─Linear (0)                             [4, 24, 128]              [4, 24, 128]              16,512                    True
│    └─GELU (1)                               [4, 24, 128]              [4, 24, 128]              --                        --
│    └─Dropout (2)                            [4, 24, 128]              [4, 24, 128]              --                        --
│    └─Linear (3)                             [4, 24, 128]              [4, 24, 1]                129                       True
=================================================================================================================================================
Total params: 61,505
Trainable params: 61,505
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 25.56
=================================================================================================================================================
Input size (MB): 0.05
Forward/backward pass size (MB): 1.52
Params size (MB): 0.18
Estimated Total Size (MB): 1.75
=================================================================================================================================================
```

### S7: group transformer

Added after the first run: a model shaped to this data, from scratch. It forecasts all 49 areas at once, which Chronos-2 could have done here but didn't ([`GroupForecaster`](train.py#L115-L139)).

```
49 areas x 14 days ──> each window scaled on its own ──> a token a day, + 1 for tomorrow's calendar
  ──> 2 x [attention across an area's 15 tokens, then across the 49 areas at each token]
  ──> tomorrow's token ──> Linear ──> 24 hours, scaled back
```

| Block | Layers | Shape in → out | Parameters |
| --- | --- | --- | --- |
| Tokens | Linear 192 → 64 a day (24 h × 8 inputs), Linear 168 → 64 for tomorrow's calendar, day and area embeddings | 2 × 49 × 336 × 8 → 2 × 49 × 15 × 64 | 27,264 |
| Across days | 2 transformer layers, 4 heads, width 64, MLP 256, dropout 0.1 | 98 × 15 × 64 → same | 99,968 |
| Across areas | 2 transformer layers, the same | 30 × 49 × 64 → same | 99,968 |
| Output | LayerNorm, Linear 64 → 24 | 2 × 49 × 64 → 2 × 49 × 24 | 1,688 |

- **Areas together:** attention across the areas on each day lets one grid's last days inform another's, as Chronos-2's group attention does.
- **A token a day:** 24 hours of demand and calendar per token, so the daily rhythm lines up; day −7 is one step of attention away.
- **Each window scaled on its own:** by the window's own mean and spread, as Chronos-2 does; a missing reading is −10 after that. The forecast is scaled back, and the loss is S1's.
- **Training:** as S1, with 10 forecast starts a step.

```
======================================================================================================================================================
Layer (type (var_name))                            Input Shape               Output Shape              Param #                   Trainable
======================================================================================================================================================
GroupForecaster (GroupForecaster)                  [2, 49, 336, 8]           [2, 49, 24]               4,096                     True
├─Linear (day)                                     [2, 49, 14, 192]          [2, 49, 14, 64]           12,352                    True
├─Linear (ahead)                                   [2, 49, 1, 168]           [2, 49, 1, 64]            10,816                    True
├─ModuleList (over_days)                           --                        --                        (recursive)               True
│    └─TransformerEncoderLayer (0)                 [98, 15, 64]              [98, 15, 64]              --                        True
│    │    └─LayerNorm (norm1)                      [98, 15, 64]              [98, 15, 64]              128                       True
│    │    └─MultiheadAttention (self_attn)         [98, 15, 64]              [98, 15, 64]              16,640                    True
│    │    └─Dropout (dropout1)                     [98, 15, 64]              [98, 15, 64]              --                        --
│    │    └─LayerNorm (norm2)                      [98, 15, 64]              [98, 15, 64]              128                       True
│    │    └─Linear (linear1)                       [98, 15, 64]              [98, 15, 256]             16,640                    True
│    │    └─Dropout (dropout)                      [98, 15, 256]             [98, 15, 256]             --                        --
│    │    └─Linear (linear2)                       [98, 15, 256]             [98, 15, 64]              16,448                    True
│    │    └─Dropout (dropout2)                     [98, 15, 64]              [98, 15, 64]              --                        --
├─ModuleList (over_areas)                          --                        --                        (recursive)               True
│    └─TransformerEncoderLayer (0)                 [30, 49, 64]              [30, 49, 64]              --                        True
│    │    └─LayerNorm (norm1)                      [30, 49, 64]              [30, 49, 64]              128                       True
│    │    └─MultiheadAttention (self_attn)         [30, 49, 64]              [30, 49, 64]              16,640                    True
│    │    └─Dropout (dropout1)                     [30, 49, 64]              [30, 49, 64]              --                        --
│    │    └─LayerNorm (norm2)                      [30, 49, 64]              [30, 49, 64]              128                       True
│    │    └─Linear (linear1)                       [30, 49, 64]              [30, 49, 256]             16,640                    True
│    │    └─Dropout (dropout)                      [30, 49, 256]             [30, 49, 256]             --                        --
│    │    └─Linear (linear2)                       [30, 49, 256]             [30, 49, 64]              16,448                    True
│    │    └─Dropout (dropout2)                     [30, 49, 64]              [30, 49, 64]              --                        --
├─ModuleList (over_days)                           --                        --                        (recursive)               True
│    └─TransformerEncoderLayer (1)                 [98, 15, 64]              [98, 15, 64]              --                        True
│    │    └─LayerNorm (norm1)                      [98, 15, 64]              [98, 15, 64]              128                       True
│    │    └─MultiheadAttention (self_attn)         [98, 15, 64]              [98, 15, 64]              16,640                    True
│    │    └─Dropout (dropout1)                     [98, 15, 64]              [98, 15, 64]              --                        --
│    │    └─LayerNorm (norm2)                      [98, 15, 64]              [98, 15, 64]              128                       True
│    │    └─Linear (linear1)                       [98, 15, 64]              [98, 15, 256]             16,640                    True
│    │    └─Dropout (dropout)                      [98, 15, 256]             [98, 15, 256]             --                        --
│    │    └─Linear (linear2)                       [98, 15, 256]             [98, 15, 64]              16,448                    True
│    │    └─Dropout (dropout2)                     [98, 15, 64]              [98, 15, 64]              --                        --
├─ModuleList (over_areas)                          --                        --                        (recursive)               True
│    └─TransformerEncoderLayer (1)                 [30, 49, 64]              [30, 49, 64]              --                        True
│    │    └─LayerNorm (norm1)                      [30, 49, 64]              [30, 49, 64]              128                       True
│    │    └─MultiheadAttention (self_attn)         [30, 49, 64]              [30, 49, 64]              16,640                    True
│    │    └─Dropout (dropout1)                     [30, 49, 64]              [30, 49, 64]              --                        --
│    │    └─LayerNorm (norm2)                      [30, 49, 64]              [30, 49, 64]              128                       True
│    │    └─Linear (linear1)                       [30, 49, 64]              [30, 49, 256]             16,640                    True
│    │    └─Dropout (dropout)                      [30, 49, 256]             [30, 49, 256]             --                        --
│    │    └─Linear (linear2)                       [30, 49, 256]             [30, 49, 64]              16,448                    True
│    │    └─Dropout (dropout2)                     [30, 49, 64]              [30, 49, 64]              --                        --
├─Sequential (out)                                 [2, 49, 64]               [2, 49, 24]               --                        True
│    └─LayerNorm (0)                               [2, 49, 64]               [2, 49, 64]               128                       True
│    └─Linear (1)                                  [2, 49, 64]               [2, 49, 24]               1,560                     True
======================================================================================================================================================
Total params: 228,888
Trainable params: 228,888
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 8.59
======================================================================================================================================================
Input size (MB): 1.12
Forward/backward pass size (MB): 21.90
Params size (MB): 0.63
Estimated Total Size (MB): 23.65
======================================================================================================================================================
```

### S8: S6 and S7 combined

Run because S6 and S7 both beat S1 and S5 on val: S6's LSTM and attention for each area, with S7's per-window scaling and attention across the areas ([`GroupAttentionForecaster`](train.py#L142-L159)).

```
49 areas x 14 days ──> each window scaled on its own ──> LSTM 64 per area
  ──> last states ──> 2 transformer layers across the 49 areas ──> a query per hour ahead, with its calendar
  ──> attention over the area's own past hours, as S6 ──> MLP ──> 24 hours, scaled back
```

| Block | Layers | Shape in → out | Parameters |
| --- | --- | --- | --- |
| Area embedding | One per area, added to its last state | 49 × 64 | 3,136 |
| Encoder | LSTM, 1 layer, hidden 64, every area's window | 98 × 336 × 8 → 98 × 336 × 64 | 18,944 |
| Across areas | 2 transformer layers, 4 heads, width 64, MLP 256, dropout 0.1 | 2 × 49 × 64 → same | 99,968 |
| Query, memory, attention, head | As S6 | 98 × 24 × 71 → 98 × 24 | 42,561 |

- **Where the areas meet:** once, on each area's summary of its 14 days. S7's areas meet on every day of the window.
- **Training:** as S1, with 10 forecast starts a step.

```
===========================================================================================================================================================
Layer (type (var_name))                                 Input Shape               Output Shape              Param #                   Trainable
===========================================================================================================================================================
GroupAttentionForecaster (GroupAttentionForecaster)     [2, 49, 336, 8]           [2, 49, 24]               3,136                     True
├─LSTM (encoder)                                        [98, 336, 8]              [98, 336, 64]             18,944                    True
├─ModuleList (over_areas)                               --                        --                        --                        True
│    └─TransformerEncoderLayer (0)                      [2, 49, 64]               [2, 49, 64]               --                        True
│    │    └─LayerNorm (norm1)                           [2, 49, 64]               [2, 49, 64]               128                       True
│    │    └─MultiheadAttention (self_attn)              [2, 49, 64]               [2, 49, 64]               16,640                    True
│    │    └─Dropout (dropout1)                          [2, 49, 64]               [2, 49, 64]               --                        --
│    │    └─LayerNorm (norm2)                           [2, 49, 64]               [2, 49, 64]               128                       True
│    │    └─Linear (linear1)                            [2, 49, 64]               [2, 49, 256]              16,640                    True
│    │    └─Dropout (dropout)                           [2, 49, 256]              [2, 49, 256]              --                        --
│    │    └─Linear (linear2)                            [2, 49, 256]              [2, 49, 64]               16,448                    True
│    │    └─Dropout (dropout2)                          [2, 49, 64]               [2, 49, 64]               --                        --
│    └─TransformerEncoderLayer (1)                      [2, 49, 64]               [2, 49, 64]               --                        True
│    │    └─LayerNorm (norm1)                           [2, 49, 64]               [2, 49, 64]               128                       True
│    │    └─MultiheadAttention (self_attn)              [2, 49, 64]               [2, 49, 64]               16,640                    True
│    │    └─Dropout (dropout1)                          [2, 49, 64]               [2, 49, 64]               --                        --
│    │    └─LayerNorm (norm2)                           [2, 49, 64]               [2, 49, 64]               128                       True
│    │    └─Linear (linear1)                            [2, 49, 64]               [2, 49, 256]              16,640                    True
│    │    └─Dropout (dropout)                           [2, 49, 256]              [2, 49, 256]              --                        --
│    │    └─Linear (linear2)                            [2, 49, 256]              [2, 49, 64]               16,448                    True
│    │    └─Dropout (dropout2)                          [2, 49, 64]               [2, 49, 64]               --                        --
├─Linear (query)                                        [98, 24, 71]              [98, 24, 64]              4,608                     True
├─Linear (memory)                                       [98, 336, 72]             [98, 336, 64]             4,672                     True
├─MultiheadAttention (attend)                           [98, 24, 64]              [98, 24, 64]              16,640                    True
├─Sequential (head)                                     [98, 24, 128]             [98, 24, 1]               --                        True
│    └─Linear (0)                                       [98, 24, 128]             [98, 24, 128]             16,512                    True
│    └─GELU (1)                                         [98, 24, 128]             [98, 24, 128]             --                        --
│    └─Dropout (2)                                      [98, 24, 128]             [98, 24, 128]             --                        --
│    └─Linear (3)                                       [98, 24, 128]             [98, 24, 1]               129                       True
===========================================================================================================================================================
Total params: 164,609
Trainable params: 164,609
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 626.46
===========================================================================================================================================================
Input size (MB): 1.12
Forward/backward pass size (MB): 38.05
Params size (MB): 0.45
Estimated Total Size (MB): 39.62
===========================================================================================================================================================
```
