# Swedish Grammaticality Scorer

Reads Swedish text and returns a score from 0 (poorly written) to 1 (grammatically correct).
A Swedish ModernBERT fine-tuned on synthetic learner errors and real learner sentences.

**Paper: [`paper/paper.pdf`](paper/paper.pdf)** · **Progress and decisions: [`NOTES.md`](NOTES.md)** · Colab runbook: [`notebooks/colab.ipynb`](notebooks/colab.ipynb)

## Results (assignment toy test, 120 texts, measured with the assignment's `evaluate.py`)

| Model | Spearman | ROC-AUC | Samples/min |
|---|---|---|---|
| Baseline: frozen ModernBERT-large + SVR | 0.529 | 0.784 | 570 |
| **This model** (ModernBERT-base, fine-tuned) | **0.807** | **0.967** | 742 |

On DaLAJ-GED (real learner Swedish, independent of our design): ROC-AUC **0.898** on test (4,371 sentences, run once), 0.876 on dev.
Hardware: Google Colab, Tesla T4. All runs: [`results.csv`](results.csv).

## Use

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

`predict.py` loads `model/` if present, otherwise the published model
[`Abubakar17/swedish-grammar-scorer`](https://huggingface.co/Abubakar17/swedish-grammar-scorer).

## Reproduce from scratch

```bash
pip install -r requirements.txt
git clone https://github.com/nicher92/swedish_correctness_classifier.git starter
export HF_TOKEN=...   # unauthenticated Hugging Face downloads are heavily throttled

# 1. data: FineWeb-2 + rule-based errors + DaLAJ-GED train + the assignment's toy examples
python build_data.py --n_texts 30000 --toy starter/data/train.jsonl --dalaj MSL --out data/built_v5
# 2. train (about 23 min on a T4)
python train.py --model AI-Sweden-Models/ModernBERT-base \
    --train data/built_v5/train.jsonl --dev data/built_v5/dev.jsonl \
    --toy_test starter/data/test.jsonl --toy_labels starter/data/test_labels.jsonl --out outputs/base_v5
# 3. evaluate
cp -r outputs/base_v5/best model
python starter/evaluate.py --repo . --input starter/data/test.jsonl --labels starter/data/test_labels.jsonl
python eval_dalaj.py --model model --split dev
```

All randomness is seeded (`--seed 42` in both scripts); library versions are pinned in `requirements.txt`.

## Repository

| File | Purpose |
|---|---|
| `corrupt.py` | 11 Swedish error generators, `corrupt()` to combine them, the score scale |
| `build_data.py` | Clean web text → good/corrupted pairs, error-type balancing, DaLAJ rows, group-based split |
| `train.py` | Fine-tuning: encoder + 1-unit head, MSE + pairwise ranking loss, group-aware batches, fp16 |
| `predict.py` | Submission entry point (required interface) |
| `eval_dalaj.py` | Independent evaluation on DaLAJ-GED, per error class |
| `error_analysis.py` | False alarms and missed errors on the toy test |
| `publish.py` | Uploads model and data to the Hugging Face Hub with their cards (`cards/`) |
| `tests/` | Unit tests (`python -m pytest`), run on every push by GitHub Actions |
