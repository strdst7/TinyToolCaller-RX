"""SFTTrainer wrapper: dataset → tokenized ChatML → training → adapter save.

Completion-only loss: prompt tokens are masked (-100) so the model learns to
produce the JSON call, not to parrot the prompt.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from datasets import Dataset
from transformers import (AutoModelForCausalLM, TrainerCallback,
                          TrainingArguments)

from . import config, data, model as model_mod

PROMPT_END = "<|im_start|>assistant\n"


class WandbOrOffline:
    """Enable W&B when WANDB_API_KEY exists; otherwise log to disk (offline)."""
    @staticmethod
    def setup():
        if os.environ.get("WANDB_API_KEY"):
            import wandb
            wandb.init(project=config.WANDB_PROJECT,
                       name=os.environ.get("WANDB_RUN_NAME"),
                       config={**config.QLORA, "base_model": config.BASE_MODEL,
                               "seed": config.SEED})
            return "wandb"
        return "offline"


def tokenize_example(tok, ex: dict, seq_len: int = 1024) -> dict:
    """Tokenize full ChatML text; mask prompt tokens with -100 (loss on JSON only)."""
    full = data.to_training_text(ex)
    enc_full = tok(full, truncation=True, max_length=seq_len,
                   add_special_tokens=False)
    prompt = data.to_prompt_text(ex)
    enc_prompt = tok(prompt, truncation=True, max_length=seq_len,
                     add_special_tokens=False)
    labels = list(enc_full["input_ids"])
    n_prompt = len(enc_prompt["input_ids"])
    for i in range(min(n_prompt, len(labels))):
        labels[i] = -100
    return {"input_ids": enc_full["input_ids"],
            "attention_mask": enc_full["attention_mask"],
            "labels": labels}


def collate(tok, batch: list[dict]) -> dict:
    import torch
    maxlen = max(len(b["input_ids"]) for b in batch)
    pad_id = tok.pad_token_id
    input_ids, attn, labels = [], [], []
    for b in batch:
        pad = maxlen - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        attn.append(b["attention_mask"] + [0] * pad)
        labels.append(b["labels"] + [-100] * pad)
    return {"input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attn),
            "labels": torch.tensor(labels)}


class LossLogger(TrainerCallback):
    """Capture per-step loss for figures without depending on W&B being live.

    Writes the history to disk after every log step so an OOM or runtime
    disconnect never loses the loss curve.
    """
    def __init__(self, out_path: str):
        self.history: list[dict[str, Any]] = []
        self.out_path = out_path

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            self.history.append({"step": state.global_step, "loss": logs["loss"]})
            Path(self.out_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.out_path, "w") as f:
                json.dump(self.history, f)


def train(train_ds: Dataset, cfg_overrides: dict | None = None,
          output_dir: str | None = None) -> str:
    """Run SFT; returns adapter output dir."""
    cfg = config.effective_config(cfg_overrides)
    out_dir = output_dir or str(config.ARTIFACT_DIR / "adapter_main")

    mode = WandbOrOffline.setup()
    report_to = "wandb" if mode == "wandb" else "none"

    tok = model_mod.load_tokenizer()
    m = model_mod.load_base("nf4" if cfg.get("load_in_4bit") else "full")
    m = model_mod.attach_lora(m, r=cfg["lora_r"], alpha=cfg["lora_alpha"])

    tokenized = train_ds.map(
        lambda ex: tokenize_example(tok, ex, cfg["seq_len"]),
        remove_columns=train_ds.column_names, desc="tokenize")

    args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["per_device_batch"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr"],
        lr_scheduler_type=cfg["lr_scheduler"],
        warmup_ratio=cfg["warmup_ratio"],
        fp16=True,                      # T4: fp16, never bf16
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=cfg["optim"],
        logging_steps=10,
        save_strategy="no",             # checkpoints managed by eval loop
        report_to=report_to,
        seed=config.SEED,
        max_grad_norm=0.3,
        weight_decay=0.01,
    )

    from transformers import Trainer, DataCollatorForSeq2Seq
    loss_cb = LossLogger(f"{out_dir}/loss_history.json")
    trainer = Trainer(
        model=m, args=args, train_dataset=tokenized,
        data_collator=lambda b: collate(tok, b),
        callbacks=[loss_cb],
    )
    trainer.train()

    adapter_dir = f"{out_dir}/adapter"
    m.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)

    # final write: guarantees the file exists (possibly empty) even if the
    # trainer never emitted a log step
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{out_dir}/loss_history.json", "w") as f:
        json.dump(loss_cb.history, f)
    if mode == "wandb":
        import wandb
        wandb.finish()
    return adapter_dir


# --------------------------------------------------------------- merge + save
def merge_and_save(adapter_dir: str, out_dir: str | None = None) -> str:
    """Merge LoRA into the base (bf16 on GPU with ≥24GB; else load full-precision
    base on CPU for the merge). Result: a standalone HF model dir."""
    import torch
    from peft import PeftModel
    out = out_dir or str(config.ARTIFACT_DIR / "merged")
    base = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL, torch_dtype=torch.bfloat16,
        device_map="cpu", trust_remote_code=True)
    merged = PeftModel.from_pretrained(base, adapter_dir)
    merged = merged.merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    tok = model_mod.load_tokenizer()
    tok.save_pretrained(out)
    return out
