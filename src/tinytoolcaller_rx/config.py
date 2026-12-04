"""Central configuration. Single source of truth for prompts, paths and hyperparameters.

Everything the EVAL_PROTOCOL.md fixes lives here as constants so that
training, evaluation and the publication quote the same strings.
"""
from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------------------- ids
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SOURCE_DATASET = "Salesforce/xlam-function-calling-60k"          # canonical (gated)
SOURCE_BUCKET_URL = ("https://huggingface.co/buckets/strdst77/"
                     "xlam-function-calling-60k-bucket/resolve/"
                     "xlam_function_calling_60k.json")            # CC-BY-4.0 mirror
SPLITS_REPO = "tinytoolcaller-rx-splits"  # pushed under $HF_USERNAME by notebook 01
MERGED_MODEL = "tinytoolcaller-rx-qwen25-1.5b"
WANDB_PROJECT = "tinytoolcaller-rx"
SEED = 42

# ------------------------------------------------------------------- split sizes
TEST_SIZE = 1_000
VAL_SIZE = 500
TRAIN_SIZE = 5_000  # comparable with the original TinyToolCaller run
TRAIN_FULL_SIZE = 55_500  # optional paid-compute experiment

# ---------------------------------------------------------------------- prompts
# ChatML system prompt. Fixed before training (EVAL_PROTOCOL.md §2).
SYSTEM_PROMPT = (
    "You are a tool-calling engine. Given a user request and a JSON list of "
    "available tools, respond with EXACTLY ONE JSON object selecting the best "
    "tool and its arguments, e.g. "
    '{"name": "tool_name", "arguments": {"arg": "value"}}. '
    'If no available tool can satisfy the request, respond with '
    '{"name": "none", "arguments": {}}. '
    "Output ONLY the JSON object — no markdown, no explanations, no code fences."
)

# Sentinel call expected on no-valid-tool robustness items.
NO_TOOL_NAME = "none"
NO_TOOL_CALL = {"name": NO_TOOL_NAME, "arguments": {}}

# Repair prompt (one-shot retry when level-1 parsing fails).
REPAIR_INSTRUCTION = (
    "Your previous answer was not a single valid JSON tool call. Reply again "
    "with EXACTLY ONE JSON object: {\"name\": ..., \"arguments\": {...}}. "
    "If no tool fits, use {\"name\": \"none\", \"arguments\": {}}."
)

# ------------------------------------------------------------------------- dirs
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ARTIFACT_DIR = ROOT / "artifacts"  # checkpoints, merged model, gguf

# ------------------------------------------------------------------ QLoRA (T4)
# Google Colab T4 = Turing SM75: no bf16 → fp16 compute. EVAL_PROTOCOL §"Method".
QLORA = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": "float16",  # NOT bfloat16 on T4
    "bnb_4bit_use_double_quant": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
    "seq_len": 1024,
    "per_device_batch": 2,    # T4: 4 OOMs at the fp16→fp32 logits upcast
    "grad_accum": 8,          # (2 × 8 = 16) — effective batch unchanged
    "epochs": 2,
    "lr": 2e-4,
    "warmup_ratio": 0.03,
    "lr_scheduler": "cosine",
    "packing": False,
    "gradient_checkpointing": True,
    "optim": "paged_adamw_8bit",
}

# Ablation grid (EVAL_PROTOCOL §5). Cells marked paid=True need A100-class GPUs.
ABLATION_GRID = {
    "lora_r": [8, 16, 32],
    "train_size": [1_000, 2_500, 5_000],
    "epochs": [1, 2],
    "quant": [("nf4", False), ("bf16_full", True)],  # second entry: paid compute
}


def effective_config(overrides: dict | None = None) -> dict:
    """CONFIG with ablation overrides applied (used by run_ablations.py)."""
    cfg = dict(QLORA)
    if overrides:
        cfg.update(overrides)
    return cfg
