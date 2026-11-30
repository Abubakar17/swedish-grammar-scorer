---
language: sv
license: apache-2.0
base_model: AI-Sweden-Models/ModernBERT-base
library_name: transformers
pipeline_tag: text-classification
datasets:
  - Abubakar17/swedish-grammar-scorer-data
tags:
  - grammatical-error-detection
  - swedish
---

# Swedish grammaticality scorer

Reads Swedish text and returns a score from 0 (poorly written) to 1 (grammatically correct).

**Model:** [AI-Sweden-Models/ModernBERT-base](https://huggingface.co/AI-Sweden-Models/ModernBERT-base)
fine-tuned with a one-unit head; score = sigmoid(logit). Trained with mean-squared error plus
a pairwise margin ranking loss (a correct text must outscore its corrupted copy).

## Usage

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "Abubakar17/swedish-grammar-scorer"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()
texts = ["Den gamla bron över älven renoverades förra sommaren.",
         "Den gamla bro över älven renoverades förra sommaren."]
with torch.inference_mode():
    scores = torch.sigmoid(model(**tok(texts, padding=True, return_tensors="pt")).logits.squeeze(-1))
print(scores.tolist())   # higher = better
```

Or with the repository's script: `python predict.py --input test.jsonl --output scores.jsonl`
(code: https://github.com/Abubakar17/swedish-grammar-scorer).

## Training data

About 57k synthetic examples (correct Swedish web text from FineWeb-2 + copies with 1-3 rule-generated
learner errors), about 30k sentences from DaLAJ-GED train (real learner errors in morphology, syntax
and word choice, and their corrections), and the assignment's 478 toy examples. Details in the
[dataset card](https://huggingface.co/datasets/Abubakar17/swedish-grammar-scorer-data).

## Results

| Test set | Spearman | ROC-AUC |
|---|---|---|
| Assignment toy test (120 texts) | 0.807 | 0.967 |
| DaLAJ-GED test (4,371 sentences, real learner Swedish, run once) | - | 0.898 |
| DaLAJ-GED dev (4,702 sentences) | - | 0.876 |
| Baseline (frozen ModernBERT-large + SVR) on the toy test | 0.528 | 0.783 |

Speed: about 740 texts/min for 120 texts including model loading (Tesla T4); loading dominates.

Note: generators were refined after error analysis on the public toy test, so toy-test numbers
are somewhat optimistic. DaLAJ dev was not used to design anything.

## Limitations

- Trained on single-sentence to short-paragraph texts (up to ~300 characters); long texts are truncated at 256 tokens.
- Weak on idioms and word choice ("lösa sig själv"), plural predicative agreement ("Barnen var trött"),
  and spelling/punctuation, which were not deliberately trained.
- Some false alarms on correct passives and participles ("startades om", "blev utsedd").
- Research artefact, like its base model; not intended for high-stakes assessment of people.
