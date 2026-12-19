"""Decoder LLM + classification head, adapted with LoRA (PEFT)."""
from __future__ import annotations

import os

# Hub kernels (Liger) need Triton, which has no Windows build; plain PyTorch kernels are fine.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_tokenizer(name: str = BASE_MODEL):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def attach_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    """LoRA on every attention and MLP projection. The new classification head ('score') is
    trained fully via modules_to_save, because it starts from random weights."""
    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=r, lora_alpha=alpha, lora_dropout=dropout,
                     target_modules=LORA_TARGETS, modules_to_save=["score"])
    return get_peft_model(model, cfg)


def build_model(num_labels: int, pad_token_id: int, name: str = BASE_MODEL, r: int = 16,
                alpha: int = 32, dtype=torch.bfloat16, gradient_checkpointing: bool = True):
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=num_labels, torch_dtype=dtype)
    model.config.pad_token_id = pad_token_id  # Qwen has no pad token; head pools the last real token
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return attach_lora(model, r=r, alpha=alpha)


def trainable_summary(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": trainable, "total_params": total,
            "trainable_pct": round(100 * trainable / total, 3)}


def load_for_inference(adapter_dir: str, num_labels: int, name: str = BASE_MODEL,
                       dtype=torch.bfloat16):
    base = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=num_labels, torch_dtype=dtype)
    tok = load_tokenizer(name)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    return model.eval(), tok
