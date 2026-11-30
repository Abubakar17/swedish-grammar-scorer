"""Independent evaluation on DaLAJ-GED (real learner Swedish, CC BY 4.0, Språkbanken).

    python eval_dalaj.py --model outputs/base_v3/best

We never look at DaLAJ while designing generators, so it is an honest held-out test,
unlike their 120-example toy set. Reports ROC-AUC overall and per error category
(when the dataset provides one).

Format (checked with --inspect): columns sentence, label, meta.
  label: 1 = INCORRECT sentence, 0 = correct   (note: the opposite of our "good" direction)
  meta["error_label"]: SweLL error tag of the incorrect sentence, e.g. "O" (orthography)
"""

import argparse
import collections
import json

import torch
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# SweLL top-level error classes (first letter of the tag)
CLASSES = {"O": "orthography (spelling, capitals)", "P": "punctuation", "L": "lexical (word choice)",
           "M": "morphology (word forms)", "S": "syntax (word order, missing words)",
           "C": "consistency", "X": "unintelligible"}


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

    texts = [r["sentence"] for r in rows]
    good = [r["label"] == 0 for r in rows]            # DaLAJ: 0 = correct
    preds = score(texts, args.model)

    print(f"DaLAJ-GED {args.split}: {len(rows)} sentences, {sum(good)} correct")
    print(f"ROC-AUC overall: {roc_auc_score(good, preds):.3f}")

    # per category: incorrect sentences with that tag vs ALL correct sentences
    good_scores = [p for p, g in zip(preds, good) if g]

    def report(title, key_fn, min_n):
        groups = collections.defaultdict(list)
        for r, p, g in zip(rows, preds, good):
            if not g:
                groups[key_fn(r["meta"].get("error_label") or "?")].append(p)
        print(f"\n{title}")
        for cat, ps in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            if len(ps) >= min_n:
                auc = roc_auc_score([1] * len(good_scores) + [0] * len(ps), good_scores + ps)
                print(f"  {cat:40s} n={len(ps):5d}  AUC {auc:.3f}")

    report("by error class:", lambda t: f"{t[0]} {CLASSES.get(t[0], '')}", 1)
    report("by detailed tag (n >= 30):", lambda t: t, 30)


if __name__ == "__main__":
    main()
