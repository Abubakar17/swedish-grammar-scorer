"""Show where a model is wrong on a labelled set (default: their toy test set).

    python error_analysis.py --scores scores.jsonl

Prints the correct texts scored lowest (false alarms), the poor texts scored highest
(missed errors) and the minimal-pair accuracy. Use the output to decide which error
types the generators are missing.
"""

import argparse
import json

TOY = "/content/swedish_correctness_classifier/data"


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", default="scores.jsonl")
    ap.add_argument("--texts", default=f"{TOY}/test.jsonl")
    ap.add_argument("--labels", default=f"{TOY}/test_labels.jsonl")
    ap.add_argument("-n", type=int, default=10)
    args = ap.parse_args()

    texts = {r["id"]: r["text"] for r in read(args.texts)}
    labels = {r["id"]: r for r in read(args.labels)}
    preds = {r["id"]: r["score"] for r in read(args.scores)}

    good = sorted((i for i in labels if labels[i]["label"] == "good"), key=lambda i: preds[i])
    poor = sorted((i for i in labels if labels[i]["label"] == "poor"), key=lambda i: -preds[i])

    print("GOOD texts scored LOWEST (false alarms):")
    for i in good[:args.n]:
        print(f"  {preds[i]:.2f} | {texts[i]}")
    print("\nPOOR texts scored HIGHEST (missed errors):")
    for i in poor[:args.n]:
        print(f"  {preds[i]:.2f} (true {labels[i]['score']}) | {texts[i]}")

    # share of (good, poor) pairs ranked correctly = ROC-AUC, stated in plain words
    wins = sum(preds[g] > preds[p] for g in good for p in poor)
    print(f"\nA random good text beats a random poor text {wins / (len(good) * len(poor)):.1%} "
          f"of the time (= ROC-AUC)")


if __name__ == "__main__":
    main()
