# Pipeline

Every model gets the same job: given a request and the tools on offer, reply with exactly the calls that answer it.

## The problem

- **Unit:** one request, with its tools.
- **Input:** the request and the tools' JSON schemas, written by Qwen4's chat template with thinking off ([`render`](train.py#L70-L74)).
- **Target:** the calls that answer it: each a function name and its arguments. Structured text generation.
- **Output:** Qwen4's own tool-call blocks, `<tool_call><function=name><parameter=key>value</parameter>...`, read back into calls ([`parse`](score.py#L33-L37)).
- **Never an input:** the answer, or anything from val or test while training.
- **Metric:** exact match: the same calls, names and arguments, in any order ([`per_example`](score.py#L45-L52)). Higher is better. Well-formed replies and right function names are shown too.
- **Loss:** S1 minimises next-token cross-entropy on the reply only; the prompt carries no loss ([`finetune`](train.py#L77-L133)).

### Splits

Made before anything else, at random with seed 0 ([`build`](prepare.py#L21-L30)).

| Split | Requests | Used for |
| --- | --- | --- |
| train | 45,600 | Fitting |
| val | 11,400 | Picking S1's step by val loss; comparing models on a fixed 200 |
| test | 3,000 | A fixed 1,000 of them, scored once per model, at the end |

- Test first: 3,000 requests drawn at random.
- Then the rest: 80% train, 20% val.

### Training data used

- **S1:** a fixed sample of 8,000 train requests, the same on every run, for one epoch ([`sample`](prepare.py#L45-L48)). The short run's time per step sets the size.
- **Val loss:** a fixed 500 val requests, every 50 steps.
- **Val answers:** a fixed 200 val requests, for both models.
- **Test answers:** a fixed 1,000 of test's 3,000, for both models: answering is the slow part, about 7 s a request on an L40S.
- **S0:** nothing; it's not trained.

## Models

| ID | Model | Trained | Parameters | Code |
| --- | --- | --- | --- | --- |
| S0 | Qwen4-35B-A3B as released, Unsloth's 4-bit GGUF | No | 35B, 3B active per token | [train.py](train.py#L188-L214) |
| S1 | S0 plus LoRA adapters | The adapters only | About 14M trained | [train.py](train.py#L77-L133) |

### S0: Qwen4-35B-A3B, as released

```
tools + request ──> Qwen4 chat template, thinking off ──> Qwen4-35B-A3B, GGUF UD-Q4_K_XL ──> greedy reply ──> parsed calls
```

- **Qwen4-35B-A3B:** a mixture-of-experts model from Alibaba's Qwen team; 35B parameters, of which about 3B work on each token.
- **4-bit GGUF:** Unsloth's dynamic quant UD-Q4_K_XL, 36 GB against 114 GB in 16-bit: most weights at 4 bits, the most sensitive ones higher.
- **Packed:** Unsloth trains and answers on the GGUF blocks as they are, and puts on the GPU what fits: all 40 layers on an L40S (24.8 GB), 15 of them on a T4, with the rest in RAM, streamed in for every pass.
- **Native tool calling:** the tools go in the system turn and the model replies in its own call format, as it was trained to.
- **Answers:** greedy, up to 512 new tokens, 32 requests a batch, shortest prompts first ([`answer`](train.py#L136-L159)).

### S1: Qwen4-35B-A3B with LoRA

```
                                  ┌── LoRA, rank 16 ──┐
tools + request ──> template ──>  │  frozen 4-bit GGUF│ ──> reply ──> loss on the reply only
                                  │  Qwen4-35B-A3B    │
                                  └───────────────────┘
```

| Block | Layers | Trained |
| --- | --- | --- |
| Base | Qwen4-35B-A3B, GGUF UD-Q4_K_XL, packed | No |
| Adapters | LoRA rank 16, alpha 16, on attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and the gated delta net (`in_proj_qkv`, `in_proj_z`, `out_proj`) | Yes |

- **Recipe:** Unsloth's own for training Qwen4-35B-A3B from its GGUF: these targets, 8-bit AdamW at 2e-4, gradient checkpointing.
- **Experts left out:** Unsloth keeps the routed experts frozen by default; adapters on them would need 9.4 GB more on a T4, by Unsloth's own estimate.
- **Training:** Unsloth packs requests into rows of up to 2,048 tokens: 4 rows a step, about 14 requests. Val loss every 50 steps; `ReduceLROnPlateau` cuts the learning rate ×0.3 after one check without improvement, training stops 3 checks after the best, and the best step's adapters are kept ([`finetune`](train.py#L77-L133)).
- **Saved:** the adapters alone, in `models/lora/best/`, kept as a Kaio dataset.

## Scoring

```
reply ──> <tool_call> blocks ──> [{name, arguments}] ──> same multiset as the true calls? ──> exact match
```

- **Values** compare as the format carries them: text, read back as JSON where it parses, so `"5"` and `5` match.
- **No well-formed call** counts as wrong.
- **95% CIs** resample requests, 2,000 times; the gap to S0 is paired, on the same requests ([`bootstrap`](score.py#L55-L58)).
