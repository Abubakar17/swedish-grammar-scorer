"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl

Input lines: {"id": ..., "text": "..."}; output lines: {"id": ..., "score": float in [0, 1]}.
The model is a fine-tuned encoder with a 1-unit head; score = sigmoid(logit).
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HUB_MODEL = "Abubakar17/swedish-grammar-scorer"     # published model (set after upload)
LOCAL_MODEL = Path(__file__).parent / "model"       # used first if present


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=None, help="local folder or Hugging Face model ID")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=256)
    args = ap.parse_args()

    model_id = args.model or (str(LOCAL_MODEL) if LOCAL_MODEL.exists() else HUB_MODEL)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, torch_dtype=torch.float16 if cuda else torch.float32).to(device).eval()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    texts = [r["text"] for r in rows]

    # Sort by length so each batch has similar lengths -> almost no padding.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)
    with torch.inference_mode():
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt").to(device)
            logits = model(**enc).logits.squeeze(-1).float()
            for i, s in zip(idx, torch.sigmoid(logits).tolist()):
                scores[i] = s

    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()
