"""LEDGAR (LexGLUE) loading, subsampling and tokenisation.

LEDGAR: ~80k contract provisions from SEC filings, each labelled with one of 100 clause
types (Governing Laws, Indemnifications, Terminations, ...). Splits: 60k / 10k / 10k.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

DATASET = ("coastalcph/lex_glue", "ledgar")


def load_ledgar(train_size: int | None = None, eval_size: int | None = None, seed: int = 42):
    """Return (train, validation, test, label_names). Sizes subsample with a fixed seed."""
    from datasets import load_dataset

    ds = load_dataset(*DATASET)
    names = ds["train"].features["label"].names

    def take(split, n):
        d = ds[split]
        return d if n is None or n >= len(d) else d.shuffle(seed=seed).select(range(n))

    return take("train", train_size), take("validation", eval_size), take("test", None), names


def class_weights(labels, num_classes: int, power: float = 0.5) -> torch.Tensor:
    """Inverse-frequency weights softened by `power` (0 = none, 1 = full inverse).
    LEDGAR is long-tailed (largest class ~7%, smallest <0.1%), so plain CE ignores rare clauses."""
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(float)
    w = (counts.max() / np.maximum(counts, 1.0)) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class EncodedClauses(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int = 256):
        enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.ids = enc["input_ids"]
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def make_collate(pad_id: int):
    """Dynamic padding: pad each batch only to its longest item (median clause ~90 words)."""

    def collate(batch):
        longest = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), longest), dtype=torch.long)
        for row, (ids, _) in enumerate(batch):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            mask[row, : len(ids)] = 1
        labels = torch.tensor([y for _, y in batch], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}

    return collate


def loader(dataset: EncodedClauses, pad_id: int, batch_size: int, shuffle: bool, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=g,
                      collate_fn=make_collate(pad_id))
