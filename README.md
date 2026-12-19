# Legal Clause Classifier: LoRA Fine-tuning of Qwen2.5-0.5B

![CI](../../actions/workflows/ci.yml/badge.svg)

Fine-tunes a small decoder LLM with **LoRA (PEFT)** to classify contract provisions into **100
clause types** (Governing Laws, Indemnifications, Terminations, ...) on the **LEDGAR** benchmark
from LexGLUE, on a **4 GB laptop GPU**, and compares it honestly with a classical baseline.

**Stack:** PyTorch · Hugging Face Transformers · PEFT (LoRA) · Datasets · scikit-learn · MLflow ·
pytest · GitHub Actions

Companion to [contract-intelligence-rag](https://github.com/razorvikram/contract-intelligence-rag):
a clause-type classifier like this can tag retrieved chunks before risk analysis.

## Results (10,000 held-out test clauses)

| Model | Train clauses | Accuracy (= micro-F1) | Macro-F1 | Train time |
|---|---|---|---|---|
| TF-IDF (1–2 grams) + LinearSVC | 20K | 84.4% | 0.774 | 20 s (CPU) |
| **Qwen2.5-0.5B + LoRA r=16**, 1 epoch | 20K | 82.2% | 0.726 | 45 min (RTX 3050 4 GB) |
| TF-IDF + LinearSVC | 40K | **86.5%** | **0.808** | 39 s (CPU) |
| **Qwen2.5-0.5B + LoRA r=16**, 1 epoch | 40K | 84.6% | 0.768 | 80 min (RTX 3050 4 GB) |
| TF-IDF + LinearSVC | 60K (full) | 87.5% | 0.824 | 56 s (CPU) |

LoRA trains **8.9M of 503M parameters (1.8%)**; the adapter is 35 MB.

**Honest reading of the results**
- At these data and compute budgets the **classical baseline wins** (by 1.9–2.2 accuracy points
  and ~0.04 macro-F1). This matches the LexGLUE paper, where TF-IDF + SVM is within about a point
  of fine-tuned BERT-family models on LEDGAR: clause types are signalled by distinctive vocabulary
  ("governed by the laws of", "indemnify and hold harmless"), which n-grams capture very well.
- The LoRA model is **still improving**: validation accuracy rose 73% → 80% → 83% → 84% within the
  40K epoch, and doubling the data narrowed the gap. More epochs, the full 60K set or a larger
  base model are the next levers; on a 4 GB GPU each extra 20K clauses costs ~40 minutes.
- **Where it fails** (lowest per-class F1, 40K model): *Assigns*, *Applicable Laws*, *Venues*,
  *Indemnity*, *Powers*. Each has a near-synonym label in LEDGAR (*Assignments*, *Governing Laws*,
  *Submission To Jurisdiction*, *Indemnifications*) and few examples, so the likely cause is label
  overlap plus sparsity; a confusion-matrix check is the next step to confirm it.
- When to choose which: TF-IDF + SVM for a fast, cheap, strong classifier; the LoRA model when you
  need one backbone that also generates text, or once data/compute grow beyond this budget.

Validation curve (2,000 held-out clauses, macro-F1): 20K run 0.61 → 0.70 → 0.72;
40K run 0.60 → 0.69 → 0.74 → 0.76 → 0.76. Full numbers and per-class errors in `artifacts/*/results.json`.

## What the training code does (`train.py`)
A plain PyTorch loop, not the HF Trainer, so every step is visible:
- `AutoModelForSequenceClassification` on Qwen2.5-0.5B; LoRA (r=16, α=32) on all attention and MLP
  projections; the new classification head is trained fully (`modules_to_save`).
- bf16 autocast with **fp32 LoRA weights** for stable AdamW updates.
- Gradient checkpointing + dynamic padding to fit 4 GB of VRAM.
- Gradient accumulation (effective batch 32), 6% warmup + cosine decay, gradient clipping.
- **Class-weighted cross-entropy** (inverse frequency, power 0.5): LEDGAR is long-tailed.
- Validation every 200 steps; the best checkpoint by **macro-F1** is kept and used for the test set.
- Params, curves and test metrics logged to **MLflow**; `results.json` holds the error analysis.

## Run it
```bash
pip install -r requirements.txt
python baseline.py --train-size 20000
python train.py --train-size 40000 --epochs 1      # ~80 min on an RTX 3050 4 GB
pytest -q                                          # tiny random Qwen2, no GPU or download
```

## Files
| File | Purpose |
|---|---|
| `clausefit/data.py` | LEDGAR loading, seeded subsampling, class weights, dynamic-padding collate |
| `clausefit/model.py` | Base model + LoRA config, trainable-parameter summary, merged inference loader |
| `clausefit/metrics.py` | Accuracy, micro/macro-F1, worst-class analysis |
| `train.py` | Training loop with evaluation, checkpointing and MLflow |
| `baseline.py` | TF-IDF + LinearSVC on the same data |
| `artifacts/lora-qwen2.5-0.5b-ledgar-40k/` | LoRA adapter (35 MB) + `results.json` for the 40K run |
| `artifacts/lora-qwen2.5-0.5b-ledgar/results.json` | 20K run results |
| `artifacts/baseline_n*.json` | Baseline results at 20K / 40K / 60K |
