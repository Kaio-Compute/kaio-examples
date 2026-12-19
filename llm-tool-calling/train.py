"""S0 Qwen4-35B-A3B as released, and S1 the same with LoRA adapters fine-tuned on tool calls, as the settings below say.
The model loads once, from Unsloth's 4-bit GGUF, with the layers that don't fit the GPU kept in RAM: S0 answers, then S1
trains, keeping the step with the best val loss, and answers. Answers are written as they come and checkpoints at every
val-loss check, so a job that reaches its time limit still returns them.

python train.py
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

import prepare
import score

# Settings: what this run trains, and how
MODELS = ["zeroshot", "lora"]  # S0 answers as released; S1 trains the adapters, then answers
TRAIN_EXAMPLES = 8000  # a fixed sample of train
EPOCHS = 1
BATCH = 4
GRAD_ACCUM = 4  # about 16 examples a step: Unsloth packs short examples into rows and lowers this to match
LR = 2e-4
OPTIMISER = "adamw_8bit"
WEIGHT_DECAY = 0.001
LR_DROP, LR_PATIENCE = 0.3, 1  # ReduceLROnPlateau on val loss: the LR x0.3 after a check without improvement
RANK = 16  # LoRA rank, and its alpha
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]  # attention + delta net
EVAL_EVERY = 50  # steps between val-loss checks
PATIENCE = 3  # val-loss checks without improvement before training stops
VAL_LOSS_EXAMPLES = 500  # a fixed sample of val, for the loss
MAX_LENGTH = 2048
VAL_ANSWERS = 200  # a fixed sample of val, answered and scored
TEST_ANSWERS = 1000  # a fixed sample of test, answered once per model
ANSWER_BATCH = 32  # on an L40S: 38 GB at the longest prompts
MAX_NEW_TOKENS = 512
SCORE_TEST = True  # answer the test sample once per model
SEED = 0
# Unsloth's dynamic 4-bit GGUF, 36 GB: what fits goes on the GPU, the rest stays in RAM and streams in
MODEL, REVISION = "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
QUANT = "UD-Q4_K_XL"
SETTINGS = ("MODELS", "TRAIN_EXAMPLES", "EPOCHS", "BATCH", "GRAD_ACCUM", "LR", "OPTIMISER", "WEIGHT_DECAY", "LR_DROP",
            "LR_PATIENCE", "RANK", "TARGETS", "EVAL_EVERY", "PATIENCE", "VAL_LOSS_EXAMPLES", "MAX_LENGTH",
            "VAL_ANSWERS", "TEST_ANSWERS", "ANSWER_BATCH", "MAX_NEW_TOKENS", "SCORE_TEST", "SEED", "MODEL",
            "REVISION", "QUANT")

os.environ.setdefault("TQDM_MININTERVAL", "30")  # a progress line every 30 s in job logs
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("UNSLOTH_FP16_INIT_SCALE", "8192")  # fp16 GPUs (T4): a lower first loss scale skips fewer steps
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # the offloaded layers stream to one GPU
OUT = Path("models/lora")


def rounded(fields):
    return {k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in fields.items()}


def log(**fields):
    """One JSON line in the job log, floats to 4 significant figures."""
    print(json.dumps(rounded(fields)), flush=True)


def peak_gpu_gb():
    import torch
    return round(torch.cuda.max_memory_allocated() / 1e9, 2)


def render(tokenizer, row, answer=True):
    """One example as Qwen's chat template writes it, thinking off: the prompt, plus the calls when answer is set."""
    messages, tools = prepare.chat(row, answer)
    return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=not answer,
                                         enable_thinking=False)


def finetune(model, tokenizer):
    """LoRA on attention and the delta net; val loss every EVAL_EVERY steps, ReduceLROnPlateau on it, early stopping;
    the adapters from the best step are saved in models/lora/best/. Returns the model and a result for the summary."""
    from datasets import Dataset
    from transformers import EarlyStoppingCallback, TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    class Report(TrainerCallback):
        """A line per val-loss check: train and val loss, the best so far, the learning rate, time and memory."""
        def on_train_begin(self, args, state, control, **kwargs):
            self.losses, self.best, self.best_step, self.last = [], float("inf"), 0, time.time()
            log(model="lora", optimiser_steps=state.max_steps, val_loss_requests=VAL_LOSS_EXAMPLES,
                val_loss_every=EVAL_EVERY)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if "loss" in logs:
                self.losses.append(logs["loss"])

        def on_evaluate(self, args, state, control, metrics=None, optimizer=None, **kwargs):
            val = metrics["eval_loss"]
            if val < self.best:
                self.best, self.best_step = val, state.global_step
            took = time.time() - self.last
            train = float(np.mean(self.losses)) if self.losses else None
            log(model="lora", step=state.global_step, of=state.max_steps, train_loss=train, val_loss=val,
                best_val_loss=self.best, best_step=self.best_step, lr=optimizer.param_groups[0]["lr"],
                minutes=round(took / 60, 1), seconds_a_step=round(took / EVAL_EVERY, 1), peak_gpu_gb=peak_gpu_gb())
            self.losses, self.last = [], time.time()

    FastLanguageModel.for_training(model)
    model = FastLanguageModel.get_peft_model(model, r=RANK, target_modules=TARGETS, lora_alpha=RANK, lora_dropout=0,
                                             bias="none", use_gradient_checkpointing="unsloth", random_state=SEED)
    log(model="lora", trained_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    texts = lambda d: Dataset.from_dict({"text": [render(tokenizer, r) for r in d.itertuples()]})
    args = SFTConfig(
        dataset_text_field="text", max_length=MAX_LENGTH, per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACCUM, num_train_epochs=EPOCHS,
        learning_rate=LR, optim=OPTIMISER, weight_decay=WEIGHT_DECAY, lr_scheduler_type="reduce_lr_on_plateau",
        lr_scheduler_kwargs={"factor": LR_DROP, "patience": LR_PATIENCE}, eval_strategy="steps", eval_steps=EVAL_EVERY,
        save_strategy="steps", save_steps=EVAL_EVERY, save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", logging_steps=10, seed=SEED, output_dir=str(OUT), report_to="none")
    report = Report()
    trainer = SFTTrainer(model=model, tokenizer=tokenizer, args=args,
                         train_dataset=texts(prepare.sample("train", TRAIN_EXAMPLES)),
                         eval_dataset=texts(prepare.sample("val", VAL_LOSS_EXAMPLES)),
                         callbacks=[EarlyStoppingCallback(PATIENCE), report])
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    trainer.train()
    model.save_pretrained(OUT / "best")  # the adapters only, from the step with the best val loss
    for d in OUT.glob("checkpoint-*"):
        shutil.rmtree(d)
    steps = trainer.state.global_step
    return model, {"best_val_loss": report.best, "best_step": report.best_step, "steps": steps,
                   "stopped_early": steps < trainer.state.max_steps}


def answer(model, tokenizer, rows, path):
    """Greedy replies for each row, shortest prompts first, appended to path as each batch finishes."""
    import torch
    from tqdm import tqdm
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    ids = [tok(render(tokenizer, r, answer=False), add_special_tokens=False)["input_ids"] for r in rows.itertuples()]
    order = np.argsort([len(i) for i in ids], kind="stable")
    model.config.get_text_config().output_router_logits = False
    path.unlink(missing_ok=True)
    bar = tqdm(total=len(rows), desc=f"answering {path.stem}")
    for start in range(0, len(order), ANSWER_BATCH):
        chunk = order[start:start + ANSWER_BATCH]
        width = max(len(ids[i]) for i in chunk)
        pad = lambda i, fill: [fill] * (width - len(ids[i]))
        inputs = torch.tensor([pad(i, tok.pad_token_id) + ids[i] for i in chunk], device="cuda")
        mask = torch.tensor([pad(i, 0) + [1] * len(ids[i]) for i in chunk], device="cuda")
        with torch.no_grad():
            gen = model.generate(input_ids=inputs, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        with path.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps({"id": int(rows.id.iloc[i]),
                                     "output": tok.decode(g, skip_special_tokens=False).split("<|im_end|>")[0]}) + "\n"
                         for i, g in zip(chunk, gen[:, width:]))
        bar.update(len(chunk))


def answer_splits(name, model, tokenizer):
    """The fixed val sample, then the test sample once; each file is renamed from .part when complete, then scored.
    Returns a result per split for the summary."""
    import torch
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model)
    score.RESULTS.mkdir(exist_ok=True)
    splits = [("val", prepare.sample("val", VAL_ANSWERS))]
    if SCORE_TEST:
        splits.append(("test", prepare.sample("test", TEST_ANSWERS)))
    lines = []
    for split, rows in splits:
        torch.cuda.reset_peak_memory_stats()
        start, path = time.time(), score.RESULTS / f"{name}_{split}.jsonl"
        part = path.with_name(path.name + ".part")
        answer(model, tokenizer, rows, part)
        part.replace(path)
        took = time.time() - start
        exact, formed, functions = score.per_example(score.read(path), rows).mean(axis=0)
        lines.append({"model": name, "split": split, "exact_match": float(exact), "well_formed": float(formed),
                      "right_functions": float(functions), "requests": len(rows), "minutes": round(took / 60, 1),
                      "seconds_each": round(took / len(rows), 2), "peak_gpu_gb": peak_gpu_gb()})
        log(**lines[-1])
    return lines


def main():
    begin = time.time()
    log(settings={k: globals()[k] for k in SETTINGS})
    import torch
    from unsloth import FastLanguageModel

    log(gpu=torch.cuda.get_device_name(), gpu_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9),
        bf16=torch.cuda.is_bf16_supported(), train_requests=len(prepare.load("train")),
        val_requests=len(prepare.load("val")), test_requests=len(prepare.load("test")))
    start = time.time()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL, revision=REVISION, gguf_file=f"{QUANT}/Qwen4-35B-A3B-{QUANT}-00001-of-00002.gguf",
        gguf_packed=True, offload_layers="auto", max_seq_length=MAX_LENGTH)
    summary = [{"loaded": f"{MODEL} {QUANT}", "minutes": round((time.time() - start) / 60, 1),
                "gpu_gb": round(torch.cuda.memory_allocated() / 1e9, 1)}]
    log(**summary[-1])
    for name in MODELS:
        if name == "lora":
            start = time.time()
            torch.cuda.reset_peak_memory_stats()
            model, trained = finetune(model, tokenizer)
            summary.append({"model": "lora", **trained, "minutes": round((time.time() - start) / 60, 1),
                            "peak_gpu_gb": peak_gpu_gb()})
            log(**summary[-1])
        summary += answer_splits(name, model, tokenizer)
    log(summary=[rounded(s) for s in summary], minutes=round((time.time() - begin) / 60, 1),
        saved="results/" + (", models/lora/best/" if "lora" in MODELS else ""))


if __name__ == "__main__":
    main()
