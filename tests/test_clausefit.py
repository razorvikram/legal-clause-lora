"""Offline tests: a tiny randomly initialised Qwen2 config stands in for the real model, so CI
needs no GPU and no model download."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoModelForSequenceClassification, Qwen2Config  # noqa: E402

from clausefit.data import class_weights, make_collate  # noqa: E402
from clausefit.metrics import classification_metrics, worst_classes  # noqa: E402
from clausefit.model import attach_lora, trainable_summary  # noqa: E402


def tiny_model(num_labels=5):
    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, num_labels=num_labels,
                      pad_token_id=0)
    return AutoModelForSequenceClassification.from_config(cfg)


def test_collate_pads_dynamically():
    batch = make_collate(pad_id=0)([([5, 6, 7], 1), ([9], 3)])
    assert batch["input_ids"].tolist() == [[5, 6, 7], [9, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [1, 3]


def test_class_weights_upweight_rare_classes():
    w = class_weights([0] * 90 + [1] * 10, num_classes=3, power=0.5)
    assert w[1] > w[0] and abs(w.mean().item() - 1) < 1e-5
    assert torch.allclose(class_weights([0, 1], 2, power=0.0), torch.ones(2))


def test_lora_trains_only_adapters_and_head():
    model = attach_lora(tiny_model(), r=4, alpha=8)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n or "score" in n for n in names)
    s = trainable_summary(model)
    assert 0 < s["trainable_pct"] < 100


def test_one_training_step_reduces_loss():
    torch.manual_seed(0)
    model = attach_lora(tiny_model(), r=4, alpha=8)
    batch = make_collate(0)([([3, 4, 5, 6], 2), ([7, 8, 9], 4)] * 4)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-2)
    losses = []
    for _ in range(15):
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    labels=batch["labels"])
        out.loss.backward(); opt.step(); opt.zero_grad()
        losses.append(out.loss.item())
    assert losses[-1] < losses[0]


def test_metrics():
    m = classification_metrics([0, 1, 2, 2], [0, 1, 2, 1])
    assert m["accuracy"] == 0.75 and m["micro_f1"] == 0.75 and 0 < m["macro_f1"] < 1
    worst = worst_classes([0, 1, 2, 2], [0, 1, 2, 1], ["a", "b", "c"], k=1)
    assert worst[0][0] in {"b", "c"}
