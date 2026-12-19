# Kaio Examples

Recent models trained on open datasets with [Kaio](https://kaion5.com), each a notebook you can run end to end: the data, the Kaio jobs, their logs, results and costs.

| Example | Task | Models | Data | Result | Machine | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| [timeseries-power-demand](timeseries-power-demand/) | Next-day hourly electricity demand, 49 US grid areas | LSTMs, an LSTM with attention and a group transformer, from scratch; Chronos-2, zero-shot and fine-tuned | EIA-930 | A 229k-parameter transformer over all areas beats fine-tuned Chronos-2: test MASE 0.416 against 0.435 | T4 | $5.03 |
| [cv-wheat-heads](cv-wheat-heads/) | Find every wheat head in field photos | RF-DETR Nano and Medium, fine-tuned | GWHD 2021 | Medium: test ADA 0.618; the [Global Wheat Challenge 2021](https://www.aicrowd.com/challenges/global-wheat-challenge-2021) winner scored 0.700 | T4 | $3.84 |
| [llm-tool-calling](llm-tool-calling/) | Answer a request with exactly the right tool calls | Qwen4-35B-A3B from Unsloth's 4-bit GGUF, as released and with LoRA | xLAM function calling 60k | With LoRA: test exact match 0.824, against 0.652 as released | L40S | $14.66 |

Each folder is self-contained:

- **README.md:** the findings, then setup and how to run it on Kaio, the question, the data and its splits, the published bar, results and every run with its cost.
- **PIPELINE.md:** inputs, target, metric, splits and each model's layers.
- **walkthrough.ipynb:** runs it all.
- **prepare.py**, **score.py** and the model scripts; the folder is the job folder that Kaio runs.

Splits are made first, and test is scored once per model. Jobs read the splits from a Kaio dataset; each example links its splits and its best model on Hugging Face.

## Run one

1. Sign in at [kaion5.com](https://kaion5.com) and create a project and a key on the **Projects** page; the LLM example needs an EU project for its L40S.
2. Put the key in `KAIO_API_KEY`.
3. Follow the example's Setup, then open its `walkthrough.ipynb`.

The [Kaio docs](https://kaion5.com/docs/) cover jobs, datasets and keys.

## Licence

MIT: [LICENSE](LICENSE). The datasets and models keep their own licences, listed in each example.

Happy experimenting!
