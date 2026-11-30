# 🇸🇪 Swedish Grammaticality Scorer

**Give it Swedish text, get back a score from 0 (broken) to 1 (grammatically correct).**

[![tests](https://github.com/Abubakar17/swedish-grammar-scorer/actions/workflows/tests.yml/badge.svg)](https://github.com/Abubakar17/swedish-grammar-scorer/actions/workflows/tests.yml)
[![Model on Hugging Face](https://img.shields.io/badge/🤗%20Model-swedish--grammar--scorer-yellow)](https://huggingface.co/Abubakar17/swedish-grammar-scorer)
[![Dataset on Hugging Face](https://img.shields.io/badge/🤗%20Dataset-swedish--grammar--scorer--data-orange)](https://huggingface.co/datasets/Abubakar17/swedish-grammar-scorer-data)
[![Paper](https://img.shields.io/badge/📄%20Paper-PDF-blue)](paper/paper.pdf)

```
Den gamla bron över älven renoverades förra sommaren.   →  high score  ✅
Den gamla bro över älven renoverades förra sommaren.    →  low score   ❌  (missing -n)
```

A Swedish [ModernBERT](https://huggingface.co/AI-Sweden-Models/ModernBERT-base) fine-tuned on
**~27k rule-generated learner errors** in real Swedish web text (plus their ~30k correct
originals) and **~30k real learner sentences**. Built for a master's thesis assignment; see the [paper](paper/paper.pdf) for the full story.

## Results

| | Spearman | ROC-AUC | Texts/min (T4) |
|---|---|---|---|
| Baseline (frozen ModernBERT-large + SVR) | 0.529 | 0.784 | 570 |
| **This model** | **0.807** (+0.28) | **0.967** (+0.18) | **~740** |

Measured with the assignment's own `evaluate.py` on its 120-text test set, loading the model
from the Hugging Face Hub, on a Tesla T4 (Google Colab).

**On real learner Swedish it never saw during development**
([DaLAJ-GED](https://spraakbanken.gu.se/resurser/superlim) test, 4,371 sentences, evaluated once):
**ROC-AUC 0.898**. By error type: word forms 0.94 · word order 0.91 · word choice 0.88.

> **What ROC-AUC 0.967 means:** pick any correct text and any incorrect one, and the model
> scores the correct one higher 96.7% of the time.

## Try it

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "Abubakar17/swedish-grammar-scorer"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

texts = ["Igår åkte jag till Stockholm.", "Igår jag åkte till Stockholm."]
with torch.inference_mode():
    scores = torch.sigmoid(model(**tok(texts, padding=True, return_tensors="pt")).logits.squeeze(-1))
print(scores.tolist())   # higher = better Swedish
```

Or score a whole file, in the assignment's required format:

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
# test.jsonl:   {"id": 1, "text": "..."}   per line
# scores.jsonl: {"id": 1, "score": 0.93}   per line
```

## How it works

```mermaid
flowchart LR
    A["FineWeb-2<br/>Swedish web text"] --> B["11 error generators<br/>(V2 order, en/ett, agreement,<br/>verb forms, ...)"]
    B --> D["Training pairs<br/>correct 0.95 / 1 error 0.40 /<br/>2 errors 0.22 / ..."]
    C["DaLAJ-GED<br/>real learner sentences"] --> D
    D --> E["Fine-tune ModernBERT-base<br/>MSE + ranking loss"]
    E --> F["Score 0-1<br/>predict.py"]
```

1. **Make errors instead of finding them.** Starting from correct Swedish, breaking it is easy
   and the label is free: swapping *ett hus* → *en hus* is guaranteed wrong, no dictionary needed.
   Eleven generators produce the error types learners actually make.
2. **Add real learner errors.** Rules can't produce idioms or natural word-choice mistakes, so
   real learner sentences from DaLAJ-GED are mixed in. This lifted real-learner ROC-AUC from 0.65 to 0.90.
3. **Fine-tune the whole encoder.** The baseline averaged frozen embeddings, which washes out a
   one-letter error. Fine-tuning teaches the model to make errors stand out.

## What I learned along the way

- 🔍 **Error analysis drove every improvement.** After each run I read the model's worst mistakes,
  and each round revealed a missing error type.
- ⚠️ **Synthetic errors can backfire.** Generating *i hus* errors taught the model to distrust the
  perfectly correct *svara i telefon*.
- 🧪 **Tested my own idea and it didn't help.** The ranking loss made no measurable difference
  (MSE-only ablation: identical on DaLAJ dev), because the labels already separate the classes.
- 🧹 **Kept the test set honest.** Generators were frozen once dev decisions began, and the final
  test was run exactly once. Train/test overlap checked: 0.5%.

All experiments, in order: [`results.csv`](results.csv) · decisions and reasoning: [`NOTES.md`](NOTES.md)

## Reproduce from scratch

Everything is seeded (`--seed 42`) and every library version is pinned.

```bash
pip install -r requirements.txt
git clone https://github.com/nicher92/swedish_correctness_classifier.git starter
export HF_TOKEN=...   # unauthenticated Hugging Face downloads are heavily throttled

# 1. build the data (~2 min)
python build_data.py --n_texts 30000 --toy starter/data/train.jsonl --dalaj MSL --out data/built_v5
# 2. train (~23 min on a T4)
python train.py --model AI-Sweden-Models/ModernBERT-base \
    --train data/built_v5/train.jsonl --dev data/built_v5/dev.jsonl \
    --toy_test starter/data/test.jsonl --toy_labels starter/data/test_labels.jsonl --out outputs/base_v5
# 3. evaluate
cp -r outputs/base_v5/best model
python starter/evaluate.py --repo . --input starter/data/test.jsonl --labels starter/data/test_labels.jsonl
python eval_dalaj.py --model model --split dev
```

Prefer a notebook? [`notebooks/colab.ipynb`](notebooks/colab.ipynb) runs the same steps on a free Colab T4.

## Repository

| File | What it does |
|---|---|
| [`corrupt.py`](corrupt.py) | The 11 Swedish error generators and the score scale |
| [`build_data.py`](build_data.py) | Web text → correct/broken pairs, error-type balancing, DaLAJ rows, leak-free splits |
| [`train.py`](train.py) | Fine-tuning: encoder + 1-number head, MSE + ranking loss, fp16 |
| [`predict.py`](predict.py) | The submission entry point |
| [`eval_dalaj.py`](eval_dalaj.py) | Independent test on real learner Swedish, per error type |
| [`error_analysis.py`](error_analysis.py) | Shows the model's worst false alarms and missed errors |
| [`publish.py`](publish.py) | Uploads model + data to Hugging Face with their [cards](cards/) |
| [`tests/`](tests/) | 22 unit tests, run on every push |

## Limitations

Weaker on idioms (*lösa sig själv*), plural agreement after *var/är* (*Barnen var trött*),
spelling and punctuation, and occasionally flags correct passives. Details and examples in the
[paper](paper/paper.pdf).

## Credits

[AI Sweden](https://huggingface.co/AI-Sweden-Models) (ModernBERT-base, Apache 2.0) ·
[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (ODC-By 1.0) ·
[DaLAJ-GED](https://aclanthology.org/2023.nlp4call-1.11/) by Språkbanken Text, University of Gothenburg (CC BY 4.0)
