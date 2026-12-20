---
license: apache-2.0
base_model: unsloth/Qwen4-35B-A3B-GGUF
library_name: peft
pipeline_tag: text-generation
datasets:
- Salesforce/xlam-function-calling-60k
tags:
- lora
- unsloth
- tool-calling
- function-calling
---

# Qwen4-35B-A3B with LoRA for tool calling

LoRA adapters (14M parameters) that teach Qwen4-35B-A3B to answer a request with exactly the right tool calls. Unsloth trained them straight from its 4-bit GGUF on one L40S GPU on [Kaio](https://kaion5.com), in 31 minutes, as S1 of the LLM example in [Kaio Examples](https://github.com/Kaio-Compute/kaio-examples/tree/dev/llm-tool-calling).

| | |
| --- | --- |
| **Base** | Qwen4-35B-A3B, 35B parameters with 3B active per token: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-Q4_K_XL`, revision `3260a77` |
| **Input** | A request and the JSON schemas of the tools on offer, in Qwen4's chat template with thinking off |
| **Predicts** | The calls that answer it, each a function name and its arguments, in Qwen4's own call format |
| **Data** | [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k): 60,000 requests across 3,673 APIs, split at random; trained on a fixed 8,000 train requests |
| **Metric** | Exact match, higher is better: the same functions and arguments as the true calls, in any order |

## Scores

A fixed 1,000 of test's 3,000 requests, answered once per model, greedy.

| Model | Exact match [95% CI] | Well-formed | Right functions |
| --- | --- | --- | --- |
| **With these adapters** | **0.824** [0.800, 0.848] | 1.000 | 0.991 |
| As released | 0.652 [0.623, 0.681] | 0.969 | 0.900 |

The gain is 0.172 [0.146, 0.200]. Arguments are 167 of the 176 misses left, often values the request doesn't state.

## Use

On a GPU with 48 GB, or less with enough RAM: what doesn't fit stays in RAM. Unsloth reads the base GGUF from `unsloth_gguf.json` and checks it against `frozen_tables.json`.

```bash
pip install unsloth==2026.12.11 unsloth_zoo==2026.12.9 transformers==5.18.0 gguf==0.19.0
```

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained("kaio-compute/qwen4-35b-a3b-tool-calling-lora",
                                                     offload_layers="auto", max_seq_length=2048)
FastLanguageModel.for_inference(model)
tok = getattr(tokenizer, "tokenizer", tokenizer)

tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "The current weather in a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}},
                   "required": ["city"]}}}]
messages = [{"role": "user", "content": "What's the weather like in Cape Town right now?"}]
prompt = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:]).split("<|im_end|>")[0])
```

It prints:

```text
<tool_call>
<function=get_weather>
<parameter=city>
Cape Town
</parameter>
</function>
</tool_call>
```

Loaded this way on an L40S, the adapters gave the full run's answers word for word on 63 of 64 test requests, with the same exact match.

## Training

- **Adapters:** rank 16, alpha 16, on attention and the Gated DeltaNet layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`); loss on the reply only.
- **Settings:** AdamW 8-bit at 2e-4, about 16 requests a step, `ReduceLROnPlateau` and early stopping on val loss over 500 val requests. Val loss was best at step 200, about 2,900 requests; training stopped at 350.
- **Machine:** one L40S, 38 GB at most while training. The whole study, both models answering and the timing runs included, cost $14.66 on Kaio.
- **Limits:** one training run, so the CIs cover requests, not seeds. Exact match counts a call with an equivalent but differently written argument as wrong.

## Licence

Apache-2.0, as the base model. Trained on xLAM function calling 60k, CC BY 4.0: Liu, Z., et al. (2024). APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets. arXiv:2406.18518.
