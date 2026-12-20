# Teaching a 35B model to call tools: Qwen4-35B-A3B with Unsloth on Kaio

Language-model fine-tuning on Kaio: Qwen4-35B-A3B, a mixture-of-experts model, taught with LoRA to answer requests with exactly the right tool calls. Unsloth trains it straight from its 4-bit GGUF on one Kaio L40S. [walkthrough.ipynb](walkthrough.ipynb) runs it end to end.

| | |
| --- | --- |
| **Task** | Language-model fine-tuning for tool calling: structured text generation |
| **Input** | A request and the JSON schemas of the tools on offer, in Qwen4's chat template with thinking off: 525 tokens at the median, up to 2,048 |
| **Predicts** | The calls that answer it, each a function name and its arguments, in Qwen4's own call format |
| **Metric** | Exact match, higher is better: the same functions and arguments as the true calls, in any order |
| **Data** | [xLAM function calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k): 60,000 requests across 3,673 APIs, split at random; each model answers a fixed 1,000 of test's 3,000 |
| **Models** | Qwen4-35B-A3B, 35B parameters with 3B active per token, from Unsloth's 4-bit GGUF: as released, and with LoRA adapters (14M parameters). Adapters: [kaio-compute/qwen4-35b-a3b-tool-calling-lora](https://huggingface.co/kaio-compute/qwen4-35b-a3b-tool-calling-lora) |
| **Compute** | One L40S GPU on Kaio, picked by a speed test against a T4: $14.66 for the whole study |

## Findings

**Result:** a LoRA fine-tune lifts Qwen4-35B-A3B's exact match on 1,000 test requests from 0.652 to 0.824, a gain of 0.172 [0.146, 0.200]. Both models ran in one job on one L40S: 5 hours, $11.88.

| Experiment | Did it work? | Test score | Compared with |
| --- | --- | --- | --- |
| Fine-tune with LoRA on 8,000 train requests (S1 against S0) | Yes: 172 more of the 1,000 test requests exactly right | **0.824** exact match | 0.652, S0 as released; gap +0.172 [+0.146, +0.200] |
| Answer in Qwen4's call format | Yes: every S1 reply holds a readable call | **1.000** well-formed | 0.969, S0 |
| Call the right functions | Yes: 9 test requests wrong, against S0's 100 | **0.991** right functions | 0.900, S0 |
| Get every argument right | Partly: arguments are 167 of S1's 176 misses, often values the request doesn't state | **0.824** exact match | 0.991, the share with the right functions |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/llm-tool-calling/figures/results-dark.png">
  <img alt="Val and test exact match of S0 and S1, with test's 95% CIs" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/llm-tool-calling/figures/results-light.png" width="760">
</picture>

- **What's left is arguments:** an ID for "a popular laptop", a default the true call fills in, "pt" for "Portuguese". Exact match counts each as wrong.
- **Fast to train:** val loss was best after 200 steps, about 2,900 requests, and training stopped at 350, after 31 minutes.
- **It fits a T4, but the L40S is the better buy:** with 64 GB of RAM a T4 holds the model, but streams 25 of its 40 layers in from RAM on every pass. The L40S holds it all, trains 5 times faster and answers 6 times faster. [The speed test](#t4-or-l40s-the-speed-test) has the numbers.
- **The whole study cost $14.66 on Kaio:** three short timing runs $2.78, the full run $11.88.

## Why it's exciting

- **A 35B model on one GPU:** Unsloth fine-tunes it straight from its 4-bit GGUF; it even fits a 16 GB T4 with 64 GB of RAM.
- **Fast for its size:** only 3B of its 35B parameters work on each token.
- **A strict test:** exact match needs every function name and argument right.

## Setup

Python 3.11 locally for the data, the scorer and the notebook; training needs a GPU, so it runs on Kaio (PyTorch 2.14, Python 3.12).

```bash
cd llm-tool-calling
python -m venv .venv && source .venv/Scripts/activate  # .venv/bin/activate on Linux and macOS
python -m pip install "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
pip install -r requirements-local.txt
python score.py           # self-check
hf auth login             # with an account that accepted xLAM's terms
python prepare.py         # writes data/splits/
```

`requirements-local.txt` pins everything the scripts and the notebook import locally. A job installs `requirements.txt` on top of Kaio's runtime: Unsloth's own pins for training Qwen4 from a GGUF.

## Run it on Kaio

Training and answering run on Kaio; the data and scoring run on your machine. Either run [walkthrough.ipynb](walkthrough.ipynb) top to bottom, or from a terminal:

```bash
export KAIO_API_KEY=<your key>    # from the Projects page at kaion5.com, for an EU project
kaio datasets upload tool-calling-splits data/splits
kaio run . -e train.py -i ml.g6e.xlarge -d tool-calling-splits -n tool-calling --max-hours 11
kaio logs <job name> -f
kaio download <job name> runs/tool-calling
mkdir -p results && cp runs/tool-calling/results/*.jsonl results/ && python score.py test
```

- **One job runs both models** on one L40S: S0 answers, then S1 trains and answers.
- **The L40S is in EU projects,** so the key is an EU project's.
- **The settings at the top of `train.py`** are what the job runs: which models, the training sample, batch size, learning rate, LoRA rank, how many requests are answered, and whether test is scored. `MODELS = ["zeroshot"]` runs S0 alone.
- **The log** has one JSON line per val-loss check: train and val loss, the best so far, learning rate, time and GPU memory. Then each model's scores, and a summary at the end.
- **The upload** is `train.py`, `prepare.py`, `score.py` and `requirements.txt`, 20 KB; `.kaioignore` leaves out the rest.

## The question

How often does Qwen4-35B-A3B make exactly the right calls out of the box, and how much does a LoRA fine-tune on one GPU add?

## The business problem

Assistants and agents act through tools: search, a booking system, a database. A call with the wrong function or a wrong argument fails, or does the wrong thing. Each team has its own tools, so a model tuned to them gets more calls right.

## The models

Defined in full in [PIPELINE.md](PIPELINE.md). Both see the same prompt: the tools, then the request, in Qwen4's own format.

- **S0, [Qwen4-35B-A3B as released](PIPELINE.md#s0-qwen4-35b-a3b-as-released):** Unsloth's 4-bit GGUF, UD-Q4_K_XL, no training.
- **S1, [with LoRA](PIPELINE.md#s1-qwen4-35b-a3b-with-lora):** rank-16 adapters on attention and the Gated DeltaNet layers, about 14M parameters trained, on 8,000 train requests.

## Use cases

- Fine-tuning an assistant on your own tools and their calls.
- Any task where a model's reply must be exactly right structured output: forms, queries, API requests.
- A template for LoRA fine-tuning a large model with Unsloth on Kaio.

## Data

**Source:** [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k): 60,000 requests across 3,673 APIs, generated with APIGen and checked by running the calls. CC BY 4.0, gated: accept its terms on Hugging Face once.

- **Each request** comes with the tools on offer and the calls that answer it, one or several.
- **Our copy:** split by `prepare.py` into `data/splits/`, and kept as the Kaio dataset `tool-calling-splits` for the jobs.

**Splits,** at random, made first:

| Split | Requests |
| --- | --- |
| train | 45,600 |
| val | 11,400 |
| test | 3,000 |

Test is 3,000 requests drawn first. The rest go 80/20 into train and val. Each model answers a fixed 1,000 of test and 200 of val: answers are the slow part.

## Datasets

| Where | Name | Holds |
| --- | --- | --- |
| Local | `data/splits/` | The three splits, from `prepare.py` |
| Kaio | `tool-calling-splits` | The same files, for the jobs |
| Kaio | `tool-calling-lora` | S1's adapters, from its job |

## Metric

**Exact match:** a reply is right when its calls are exactly the true ones: the same functions, the same arguments, in any order. Higher is better.

- Values compare as Qwen's format carries them, so `"5"` and `5` match.
- **Well-formed** is the share of replies with at least one readable call; **right functions** the share that name exactly the right functions.
- 95% CIs resample requests, 2,000 times; the gap to S0 is paired.

## Published results: the bar

No published score exists for a held-out part of this dataset: its authors measure the models they train on it on other benchmarks. S0, the model as released, is the bar.

## Results

Val loss picked S1's step; test is answered once per model. CIs resample requests, 2,000 times; the gap to S0 is paired.

| Model | Val exact match, 200 | Test exact match [95% CI] | Well-formed | Right functions | Test gap to S0 [95% CI] |
| --- | --- | --- | --- | --- | --- |
| S1, with LoRA | 0.860 | **0.824** [0.800, 0.848] | 1.000 | 0.991 | +0.172 [+0.146, +0.200] |
| S0, as released | 0.685 | 0.652 [0.623, 0.681] | 0.969 | 0.900 | |

- **LoRA fixes the form:** on test, S0 wrote no readable call for 31 requests and named the wrong functions for 69; S1 for 0 and 9.
- **Arguments are what's left:** of S1's 176 test misses, 100 have the right argument names with a value that differs, 58 leave out or add an argument, and 9 differ only in letter case. Many are values the request doesn't state, which no model can know.
- **Answering takes the time:** 4.3 of the run's 5 hours, 1,200 requests per model, 32 at a time. Training took 31 minutes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/llm-tool-calling/figures/misses-dark.png">
  <img alt="Test requests S0 and S1 got wrong: no readable call, wrong functions, or an argument that differs" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/llm-tool-calling/figures/misses-light.png" width="760">
</picture>

**Training curve.** S1's train and val loss at each val-loss check, every 50 steps. Val loss was best at step 200; the learning rate dropped after step 300, and early stopping ended training at 350 of 559, after three checks without a better val loss.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kaio-Compute/kaio-examples/raw/dev/llm-tool-calling/figures/curves-dark.png">
  <img alt="S1's train and val loss every 50 steps, with the best step and the learning-rate drop" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/llm-tool-calling/figures/curves-light.png" width="760">
</picture>

## T4 or L40S: the speed test

The model fits a 16 GB T4 with 64 GB of RAM, as [Unsloth's guide](https://unsloth.ai/docs/models/qwen4/train) says: 15 of its 40 layers go on the GPU and the rest stay in RAM. Short runs of the same `train.py` measured both machines:

| | T4 and 64 GB RAM, `ml.g4dn.4xlarge` | L40S, `ml.g6e.xlarge` |
| --- | --- | --- |
| Layers on the GPU | 15 of 40, 11.2 GB | All 40, 24.8 GB |
| Load | 4.2 min | 7.9 min |
| A training step, about 14 requests | 36 s | 7 s |
| An answer from S0 | 48 s, 8 at a time | 7.4 s, 32 at a time |
| Price | about $1.60 an hour | about $2.50 an hour |
| This run, projected: 8,000 requests trained, 1,200 answered per model | about 32 h, $51 | about 6 h, $15 |

- **The T4 machine:** each of Kaio's T4 machines has one T4; they differ in CPU and RAM. The 64 GB is the machine's own RAM, where Unsloth keeps the 25 layers and the embedding, about 14.5 GB, that don't fit the GPU; its guide asks for at least 32 GB. The time-series and CV examples use the smallest.

  | Machine | GPU | vCPUs | RAM |
  | --- | --- | --- | --- |
  | `ml.g4dn.xlarge` | 1 × T4, 16 GB | 4 | 16 GB |
  | `ml.g4dn.2xlarge` | 1 × T4, 16 GB | 8 | 32 GB |
  | `ml.g4dn.4xlarge` | 1 × T4, 16 GB | 16 | 64 GB |
  | `ml.g4dn.8xlarge` | 1 × T4, 16 GB | 32 | 128 GB |

- **Why the T4 is slow:** the 25 layers in RAM, 13.6 GB, cross to the GPU on every pass: once a training step, but once for every token of every answer.
- **So the L40S:** it holds the whole model, trains 5 times faster and answers 6 times faster, so the run costs less than a third as much.
- **The T4 still works:** its 10-step run trained and answered correctly, just slowly. It suits training alone, or a few answers.
- **The full run on the L40S** took 5.0 hours and $11.88, under the projection: training stopped early, at step 350 of 559.

**On Kaio's dashboard:** the full run and the two speed-test runs, each with its machine, time, cost and GPU charts.

<img alt="Kaio's Jobs Dashboard for the tool-calling project: the full run on the L40S, 4 h 59 min and $11.88, then the L40S and T4 speed-test runs" src="https://github.com/Kaio-Compute/kaio-examples/raw/dev/llm-tool-calling/figures/dashboard-jobs.png" width="640">

## Conclusion

- **Fine-tune on your own tools' calls:** 31 minutes of LoRA on one L40S lifted exact match from 0.652 to 0.824, and fixed nearly every format and function error.
- **Read the misses before training more:** most of S1's are argument values the request doesn't state, which more training can't supply.
- **A 35B model fits one 48 GB GPU** from Unsloth's 4-bit GGUF: 24.8 GB loaded, 38 GB at most while training.
- **Measure the machines first:** the model fits a T4 with 64 GB of RAM, but the run on the L40S cost $11.88, against $51 projected on the T4.
- **One run per model:** the CIs cover requests, not training seeds.
- **The whole study cost $14.66 on Kaio.**

## Experiments

Every run, newest last. Machine: `ml.g6e.xlarge`, one L40S (48 GB), in an EU project, after the speed test.

| Run | What it tests | Machine | Time | Result | Cost |
| --- | --- | --- | --- | --- | --- |
| `tool-calling-20-steps` | `train.py` with `TRAIN_EXAMPLES = 320`, `EVAL_EVERY = 10`, `VAL_LOSS_EXAMPLES = 64`, `VAL_ANSWERS = 64`, `SCORE_TEST = False`, 32 answers a batch: load time, memory, time per step and per answer | T4, 64 GB RAM | 11 min | Out of GPU memory on S0's first 32 answers: the T4 keeps 3.9 GB beside its share of the weights | $0.26 |
| `tool-calling-10-steps` | The same with `ANSWER_BATCH = 8`, `TRAIN_EXAMPLES = 160`, `EVAL_EVERY = 5`, `VAL_LOSS_EXAMPLES = 32`, `VAL_ANSWERS = 16` | T4, 64 GB RAM | 40 min | 48 s an answer, 36 s a step; val exact match S0 0.69, S1 0.75 on 16 | $1.09 |
| `tool-calling-l40s-20-steps` | The first run's settings | L40S | 34 min | 7.4 s an answer, 7 s a step; val exact match S0 0.69, S1 0.81 on 64 | $1.43 |
| `tool-calling` | `train.py` as it stands: S0's answers, then S1 trained with val loss picking its step, then its answers; test once each | L40S | 5.0 h | Test exact match: S1 0.824, S0 0.652. S1 trained for 31 min, best at step 200, stopped at 350 of 559 | $11.88 |

## Files

| File | What it does |
| --- | --- |
| [prepare.py](prepare.py) | Downloads xLAM, splits it; `chat()` writes a request in Qwen's tool format |
| [score.py](score.py) | Reads Qwen's tool calls; exact match with bootstrap CIs and paired gaps; `demo()` self-check |
| [figures.py](figures.py) | Draws the README's and the notebook's figures from `results/` and the job's log |
| [train.py](train.py) | The job's one entry point: S0 and S1 in turn (LoRA training, answers for val and test), with the settings at the top |

## Third-party code and data

- **xLAM function calling 60k:** Salesforce, Liu et al. (2024), [arXiv:2406.18518](https://arxiv.org/abs/2406.18518). CC BY 4.0.
- **Qwen4-35B-A3B:** the Qwen team's weights ([unsloth/Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B)), Apache-2.0, loaded from Unsloth's GGUF [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), UD-Q4_K_XL.
- **Unsloth:** [unslothai/unsloth](https://github.com/unslothai/unsloth), Apache-2.0; its [Qwen4 training guide](https://unsloth.ai/docs/models/qwen4/train) and GGUF notebook are the recipe here.

## Licence

MIT, as the repo: [LICENSE](../LICENSE).

Happy experimenting!
