"""4-bit NF4 model loading + LoRA attachment, T4-safe.

Turing (T4) has no bf16 units: compute dtype is float16 (EVAL_PROTOCOL §Method).
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from . import config


def quantization_config(quant: str = "nf4") -> BitsAndBytesConfig | None:
    if quant == "nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,  # T4-safe
            bnb_4bit_use_double_quant=True,
        )
    return None  # full-precision (paid-compute ablation only)


def load_tokenizer() -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(config.BASE_MODEL, trust_remote_code=True)
    tok.pad_token = tok.eos_token if tok.pad_token is None else tok.pad_token
    tok.padding_side = "right"
    return tok


def load_base(quant: str = "nf4") -> AutoModelForCausalLM:
    kwargs = dict(trust_remote_code=True, attn_implementation="sdpa")
    if quant == "nf4":
        kwargs.update(device_map="auto",
                      quantization_config=quantization_config(quant))
    else:
        kwargs.update(torch_dtype=torch.bfloat16, device_map="auto")
    model = AutoModelForCausalLM.from_pretrained(config.BASE_MODEL, **kwargs)
    model.config.use_cache = False
    return model


def attach_lora(model, r: int | None = None, alpha: int | None = None) -> object:
    r = r or config.QLORA["lora_r"]
    alpha = alpha or config.QLORA["lora_alpha"]
    # non-reentrant checkpointing + input grads: with a frozen quantized base
    # and no trainable embedding, the default (reentrant) checkpointing fails
    # backward with "element 0 of tensors does not require grad"
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    lcfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=config.QLORA["lora_dropout"],
        target_modules=config.QLORA["target_modules"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    return model


def load_for_inference(adapter_path: str, base: str = config.BASE_MODEL):
    """Load quantized base + adapter for eval without re-training."""
    from peft import PeftModel
    model = load_base("nf4")
    return PeftModel.from_pretrained(model, adapter_path)
