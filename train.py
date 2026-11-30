"""Fine-tune a Swedish encoder to score grammatical correctness (0 = poor, 1 = good).

Model: encoder + one-unit head (AutoModelForSequenceClassification, num_labels=1);
score = sigmoid(logit), so predictions always lie in [0, 1].

Loss: MSE on the score + a pairwise margin ranking loss inside each group
(a clean text must score higher than its corrupted copy). Spearman and ROC-AUC only
reward the ORDER of the scores, and the ranking loss trains that order directly.

Usage (Colab, T4):
    python train.py --model AI-Sweden-Models/ModernBERT-base --out outputs/base
"""

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)


# ---------------------------------------------------------------- data
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_toy_dev(test_path, labels_path):
    """Their 120-example test set + labels, used as our honest dev set ('dev-toy')."""
    labels = {r["id"]: r for r in read_jsonl(labels_path)}
    return [{"text": r["text"], "score": labels[r["id"]]["score"],
             "label": labels[r["id"]]["label"]} for r in read_jsonl(test_path)]


class GroupBatches:
    """Batches made of WHOLE groups, so a clean text and its corrupted copy share a
    batch - otherwise the ranking loss would have no pairs to compare."""

    def __init__(self, rows, batch_size, seed):
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[r["group"]].append(i)
        self.groups = list(groups.values())
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def __iter__(self):
        self.rng.shuffle(self.groups)
        batch = []
        for g in self.groups:
            batch.extend(g)
            if len(batch) >= self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def __len__(self):
        return math.ceil(sum(map(len, self.groups)) / self.batch_size)


# ---------------------------------------------------------------- loss
def ranking_loss(pred, target, groups, margin):
    """Mean hinge loss over pairs in the same group whose targets differ by > 0.1:
    max(0, margin - (pred_better - pred_worse))."""
    losses = []
    by_group = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    for idx in by_group.values():
        for a in idx:
            for b in idx:
                if target[a] - target[b] > 0.1:
                    losses.append(torch.relu(margin - (pred[a] - pred[b])))
    if not losses:
        return pred.sum() * 0.0
    return torch.stack(losses).mean()


# ---------------------------------------------------------------- evaluation
@torch.inference_mode()
def predict_scores(model, tok, texts, device, batch_size=128, max_len=256):
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # less padding
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            logits = model(**enc).logits.squeeze(-1)
        for i, s in zip(idx, torch.sigmoid(logits.float()).tolist()):
            scores[i] = s
    model.train()
    return scores


def metrics(rows, scores):
    y = [r["score"] for r in rows]
    good = [r["label"] == "good" for r in rows]
    return {"spearman": float(spearmanr(y, scores).correlation),
            "auc": float(roc_auc_score(good, scores))}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="AI-Sweden-Models/ModernBERT-base")
    ap.add_argument("--train", default="data/built/train.jsonl")
    ap.add_argument("--dev", default="data/built/dev.jsonl")
    ap.add_argument("--toy_test", default="/content/swedish_correctness_classifier/data/test.jsonl")
    ap.add_argument("--toy_labels",
                    default="/content/swedish_correctness_classifier/data/test_labels.jsonl")
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--rank_weight", type=float, default=0.5, help="0 = MSE only")
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--pooling", choices=["cls", "mean"], default="mean")
    ap.add_argument("--toy_upsample", type=int, default=5, help="repeat their toy rows")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="gradient checkpointing: ~3x less activation memory, ~30%% slower "
                         "(needed for ModernBERT-large on a 16 GB T4)")
    args = ap.parse_args()
    # reduce fragmentation-related out-of-memory errors on small GPUs
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    set_seed(args.seed)                      # python, numpy, torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- data
    train = read_jsonl(args.train)
    toy = [r for r in train if r["source"] == "toy"]
    for k in range(args.toy_upsample - 1):    # copies get new group ids to stay separable
        train += [{**r, "group": f"{r['group']}-copy{k}"} for r in toy]
    dev = read_jsonl(args.dev)
    dev_toy = load_toy_dev(args.toy_test, args.toy_labels) if Path(args.toy_test).exists() else []
    print(f"train {len(train)} | dev {len(dev)} | dev-toy {len(dev_toy)} | device {device}")

    # ---- model: encoder + 1-unit regression head
    tok = AutoTokenizer.from_pretrained(args.model)
    model_kwargs = {"num_labels": 1}
    if "modernbert" in args.model.lower() or Path(args.model).exists():
        model_kwargs["classifier_pooling"] = args.pooling
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **model_kwargs)
    if args.grad_ckpt:
        # recompute activations during the backward pass instead of storing them all
        model.gradient_checkpointing_enable()
    model.to(device).train()

    batches = GroupBatches(train, args.batch_size, args.seed)
    total_steps = int(len(batches) * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(args.warmup * total_steps), total_steps)
    # T4 has no bf16: use fp16 autocast + a gradient scaler against underflow
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    def evaluate(step):
        res = {"step": step}
        for name, rows in (("dev", dev), ("dev_toy", dev_toy)):
            if rows:
                m = metrics(rows, predict_scores(model, tok, [r["text"] for r in rows],
                                                 device, max_len=args.max_len))
                res.update({f"{name}_{k}": v for k, v in m.items()})
        # model selection: average Spearman of the synthetic dev and the toy dev
        keys = [k for k in ("dev_spearman", "dev_toy_spearman") if k in res]
        res["select"] = float(np.mean([res[k] for k in keys]))
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                          for k, v in res.items()}))
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        return res

    best, step, t0 = -1.0, 0, time.time()
    done = False
    while not done:
        for idx in batches:
            rows = [train[i] for i in idx]
            enc = tok([r["text"] for r in rows], padding=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt").to(device)
            target = torch.tensor([r["score"] for r in rows], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits = model(**enc).logits.squeeze(-1)
            pred = torch.sigmoid(logits.float())
            loss = torch.nn.functional.mse_loss(pred, target)
            if args.rank_weight > 0:
                loss = loss + args.rank_weight * ranking_loss(
                    pred, target, [r["group"] for r in rows], args.margin)

            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            step += 1

            if step % 50 == 0:
                rate = step / (time.time() - t0)
                print(f"step {step}/{total_steps}  loss {loss.item():.4f}  "
                      f"{rate:.1f} it/s  eta {(total_steps - step) / rate / 60:.1f} min")
            if step % args.eval_every == 0 or step == total_steps:
                res = evaluate(step)
                if res["select"] > best:          # keep only the best checkpoint
                    best = res["select"]
                    model.save_pretrained(out / "best")
                    tok.save_pretrained(out / "best")
                    print(f"  saved best (select={best:.4f})")
            if step >= total_steps:
                done = True
                break

    json.dump(vars(args) | {"best_select": best}, open(out / "config.json", "w"), indent=2)
    print(f"done in {(time.time() - t0) / 60:.1f} min, best model in {out / 'best'}")


if __name__ == "__main__":
    main()
