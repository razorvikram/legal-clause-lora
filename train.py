"""LoRA fine-tune of Qwen2.5-0.5B for 100-way contract clause classification (LEDGAR).

Plain PyTorch training loop (no HF Trainer): bf16 autocast, fp32 LoRA weights, gradient
accumulation, warmup + cosine LR, gradient clipping, class-weighted loss, periodic validation
with best-checkpoint selection on macro-F1, and MLflow tracking. Fits a 4 GB laptop GPU.

    python train.py --train-size 20000 --epochs 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

from clausefit.data import EncodedClauses, class_weights, load_ledgar, loader
from clausefit.metrics import classification_metrics, worst_classes
from clausefit.model import BASE_MODEL, build_model, load_tokenizer, trainable_summary


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, data_loader, device) -> tuple[list[int], list[int]]:
    model.eval()
    preds, gold = [], []
    for batch in data_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        preds += logits.argmax(-1).tolist()
        gold += batch["labels"].tolist()
    model.train()
    return gold, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--train-size", type=int, default=20000)
    ap.add_argument("--eval-size", type=int, default=2000, help="validation subset used during training")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--class-weight-power", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=250, help="optimizer steps")
    ap.add_argument("--out", default="artifacts/lora-qwen2.5-0.5b-ledgar")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, val, test, names = load_ledgar(args.train_size, args.eval_size, args.seed)
    tok = load_tokenizer(args.model)
    ds_train = EncodedClauses(train["text"], train["label"], tok, args.max_len)
    ds_val = EncodedClauses(val["text"], val["label"], tok, args.max_len)
    ds_test = EncodedClauses(test["text"], test["label"], tok, args.max_len)
    dl_train = loader(ds_train, tok.pad_token_id, args.batch_size, shuffle=True, seed=args.seed)
    dl_val = loader(ds_val, tok.pad_token_id, args.batch_size * 4, shuffle=False)
    dl_test = loader(ds_test, tok.pad_token_id, args.batch_size * 4, shuffle=False)

    model = build_model(len(names), tok.pad_token_id, args.model, r=args.lora_r,
                        alpha=2 * args.lora_r)
    for p in model.parameters():  # keep trainable weights in fp32 for stable AdamW updates
        if p.requires_grad:
            p.data = p.data.float()
    model.to(device).train()
    summary = trainable_summary(model)
    print(summary)

    weights = class_weights(train["label"], len(names), args.class_weight_power).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    total_steps = max(1, int(len(dl_train) * args.epochs) // args.grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

    run = None
    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment("ledgar-lora")
        run = mlflow.start_run(run_name=f"qwen0.5b-r{args.lora_r}-n{args.train_size}")
        mlflow.log_params({**vars(args), **summary})

    best, step, micro, t0 = -1.0, 0, 0, time.time()
    history = []
    max_micro = total_steps * args.grad_accum  # ends exactly on an optimizer step, so the final eval runs
    while micro < max_micro:
        for batch in dl_train:
            if micro >= max_micro:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = F.cross_entropy(logits.float(), batch["labels"], weight=weights)
            (loss / args.grad_accum).backward()
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                rate = micro * args.batch_size / (time.time() - t0)
                print(f"step {step}/{total_steps} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{rate:.1f} ex/s", flush=True)
                if run:
                    mlflow.log_metric("train_loss", loss.item(), step=step)
            if step % args.eval_every == 0 or step == total_steps:
                m = classification_metrics(*predict(model, dl_val, device))
                history.append({"step": step, **m})
                print(f"  val @ {step}: {m}", flush=True)
                if run:
                    mlflow.log_metrics({f"val_{k}": v for k, v in m.items()}, step=step)
                if m["macro_f1"] > best:
                    best = m["macro_f1"]
                    model.save_pretrained(out)
                    tok.save_pretrained(out)

    # Final test evaluation with the best checkpoint's weights.
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(str(out / "adapter_model.safetensors")))
    gold, preds = predict(model, dl_test, device)
    test_m = classification_metrics(gold, preds)
    result = {
        "model": f"{args.model} + LoRA r={args.lora_r}", "train_examples": len(ds_train),
        "test_examples": len(ds_test), "train_minutes": round((time.time() - t0) / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        **summary, "test": test_m, "best_val_macro_f1": best,
        "worst_classes": worst_classes(gold, preds, names), "history": history,
        "label_names": names,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print("TEST:", test_m)
    if run:
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
        mlflow.log_artifact(str(out / "results.json"))
        mlflow.end_run()


if __name__ == "__main__":
    main()
