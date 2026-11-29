"""Independent evaluation on DaLAJ-GED (real learner Swedish, CC BY 4.0, Språkbanken).

    python eval_dalaj.py --model outputs/base_v3/best

We never look at DaLAJ while designing generators, so it is an honest held-out test,
unlike their 120-example toy set. Reports ROC-AUC overall and per error category
(when the dataset provides one).

The column names are detected automatically because they were not documented on the
dataset page; run with --inspect first to print the raw format.
"""

import argparse
import collections
import json

import torch
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TEXT_KEYS = ("sentence", "text", "Sentence")
LABEL_KEYS = ("label", "Label", "acceptable", "correct")
CATEGORY_KEYS = ("error_tag", "error_label", "category", "meta", "error")


def pick(row, keys):
    return next((k for k in keys if k in row), None)


def is_good(value):
    """Map whatever the label column holds to True = correct sentence."""
    if isinstance(value, str):
        return value.strip().lower() in {"correct", "1", "acceptable", "grammatical", "true"}
    return bool(value) if not isinstance(value, float) else value > 0.5


@torch.inference_mode()
def score(texts, model_dir, batch_size=128):
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, dtype=torch.float16 if cuda else torch.float32)
    model.to("cuda" if cuda else "cpu").eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [0.0] * len(texts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256,
                  return_tensors="pt").to(model.device)
        for i, p in zip(idx, torch.sigmoid(model(**enc).logits.squeeze(-1).float()).tolist()):
            out[i] = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="model")
    ap.add_argument("--split", default="test")
    ap.add_argument("--inspect", action="store_true", help="print the format and stop")
    args = ap.parse_args()

    ds = load_dataset("sbx/superlim-2", "dalaj-ged-superlim")
    rows = list(ds[args.split])
    if args.inspect:
        print(ds)
        for r in rows[:3]:
            print(json.dumps(r, ensure_ascii=False, default=str))
        return

    tk, lk, ck = pick(rows[0], TEXT_KEYS), pick(rows[0], LABEL_KEYS), pick(rows[0], CATEGORY_KEYS)
    assert tk and lk, f"unknown columns {list(rows[0])}; run with --inspect and edit TEXT/LABEL_KEYS"
    texts = [r[tk] for r in rows]
    good = [is_good(r[lk]) for r in rows]
    preds = score(texts, args.model)

    print(f"DaLAJ-GED {args.split}: {len(rows)} sentences, {sum(good)} correct")
    print(f"ROC-AUC overall: {roc_auc_score(good, preds):.3f}")

    if ck:
        # per category: incorrect sentences of that category vs. ALL correct sentences
        good_scores = [p for p, g in zip(preds, good) if g]
        by_cat = collections.defaultdict(list)
        for r, p, g in zip(rows, preds, good):
            if not g:
                by_cat[str(r[ck])[:40]].append(p)
        print(f"\nper category ('{ck}'), incorrect sentences vs all correct ones:")
        for cat, ps in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
            if len(ps) >= 20:
                auc = roc_auc_score([1] * len(good_scores) + [0] * len(ps), good_scores + ps)
                print(f"  {cat:40s} n={len(ps):5d}  AUC {auc:.3f}")


if __name__ == "__main__":
    main()
