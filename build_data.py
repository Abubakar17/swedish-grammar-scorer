"""Build the synthetic training set: clean Swedish text -> (good, corrupted) pairs.

Default source: FineWeb-2 Swedish web text (ODC-By 1.0), which is close to the task's
everyday texts (emails, news, recipes). Swedish Wikipedia is available with
--source wikipedia, but it is mostly third-person and full of bot-written stubs.

Usage (Colab):
    python build_data.py --n_texts 50000 --out data/built
    python build_data.py --source file --file my_clean.txt --n_texts 1000   # local test

Output: <out>/train.jsonl and <out>/dev.jsonl. Each line:
    {"id", "text", "score", "label", "n_errors", "errors", "group", "source"}
"""

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

import corrupt

# How many errors a corrupted copy gets. Matches the toy data: ~78% one error,
# ~15% two, ~7% three or more.
N_ERRORS_PROBS = {1: 0.78, 2: 0.15, 3: 0.07}

# Target share of each error type, from counting the keywords in their 239 poor texts.
TARGET_MIX = {"agreement": 43, "verb_form": 42, "definite": 32, "gender": 30, "v2": 37,
              "negation": 34, "pronoun": 18, "preposition": 18, "plural": 15,
              "compound": 15, "missing_subject": 9}

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])")


# ---------------------------------------------------------------- clean text
def looks_clean(s):
    """Keep sentences that look like ordinary running Swedish prose."""
    if not (15 <= len(s) <= 250) or not s[0].isupper() or s[-1] not in ".!?":
        return False
    if any(c in s for c in "()[]{}|=*#<>/\\\"") or "  " in s:
        return False
    letters = sum(c.isalpha() or c == " " for c in s)
    if letters / len(s) < 0.9:                  # lots of digits/symbols = tables, dates
        return False
    if sum(w[0].isupper() for w in s.split()[1:]) > len(s.split()) / 3:
        return False                            # name lists, titles
    return True


def chunk_paragraph(paragraph, rng, max_sents=3):
    """Split a paragraph into texts of 1-3 consecutive sentences, like the toy data."""
    sents = [s.strip() for s in SENT_SPLIT.split(paragraph) if looks_clean(s.strip())]
    chunks, i = [], 0
    while i < len(sents):
        k = rng.choices([1, 2, 3], weights=[0.6, 0.3, 0.1])[0]
        k = min(k, max_sents, len(sents) - i)
        text = " ".join(sents[i:i + k])
        if len(text) <= 300:
            chunks.append(text)
        i += k
    return chunks


HF_SOURCES = {
    "fineweb2": ("HuggingFaceFW/fineweb-2", "swe_Latn"),       # ODC-By 1.0
    "wikipedia": ("wikimedia/wikipedia", "20231101.sv"),        # CC BY-SA 4.0
}
# web boilerplate that looks like a sentence but isn't prose
BOILERPLATE = ("cookie", "cookies", "klicka", "prenumerera", "logga in", "©", "copyright",
               "läs mer", "kundvagn", "nyhetsbrev", "integritetspolicy", "frakt")


def hf_texts(source, n_texts, rng, seed, per_article=10):
    """Stream a Hugging Face corpus and yield short clean chunks (no full download)."""
    from datasets import load_dataset
    name, config = HF_SOURCES[source]
    ds = load_dataset(name, config, split="train", streaming=True)
    # small buffer: a big one has to download thousands of documents before the first
    ds = ds.shuffle(seed=seed, buffer_size=1_000)
    from tqdm.auto import tqdm
    seen, count = set(), 0
    bar = tqdm(total=n_texts, desc="clean texts", unit="text")
    for article in ds:
        taken = 0
        for paragraph in article["text"].split("\n"):
            for chunk in chunk_paragraph(paragraph, rng):
                if chunk in seen or any(b in chunk.lower() for b in BOILERPLATE):
                    continue
                seen.add(chunk)
                yield chunk
                count += 1
                bar.update(1)
                taken += 1
                if count >= n_texts:
                    return
                if taken >= per_article:          # spread across many articles
                    break
            if taken >= per_article:
                break


def file_texts(path, n_texts, rng):
    """One paragraph per line; handy for testing without downloading Wikipedia."""
    seen, out = set(), []
    for line in open(path, encoding="utf-8"):
        for chunk in chunk_paragraph(line.strip(), rng):
            if chunk not in seen:
                seen.add(chunk)
                out.append(chunk)
    rng.shuffle(out)
    return out[:n_texts]


# ---------------------------------------------------------------- pairs
def split_of(group, dev_fraction):
    """Deterministic split by hashing the group id: a pair never straddles splits."""
    h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 10_000
    return "dev" if h < dev_fraction * 10_000 else "train"


def make_pairs(clean_texts, rng, vocab):
    """For every clean text: one good row + one corrupted row (when a generator applies)."""
    used = collections.Counter()
    target_total = sum(TARGET_MIX.values())
    rows = []
    for i, text in enumerate(clean_texts):
        group = f"syn-{i}"
        rows.append({"text": text, "score": corrupt.score_for(0), "label": "good",
                     "n_errors": 0, "errors": [], "group": group, "source": "synthetic"})

        # Favour error types that are behind their target share.
        used_total = sum(used.values()) or 1
        weights = {}
        for name in corrupt.GENERATORS:
            target_share = TARGET_MIX[name] / target_total
            used_share = used[name] / used_total
            if used_total > 200 and used_share > 1.5 * target_share:
                weights[name] = 0.0                     # over-represented: skip for now
            else:
                weights[name] = target_share / (used_share + 0.01)
        n = rng.choices(list(N_ERRORS_PROBS), weights=list(N_ERRORS_PROBS.values()))[0]
        bad, errors = corrupt.corrupt(text, n, rng=rng, vocab=vocab, weights=weights)
        if not errors:                  # only capped types fit: better a common error than none
            bad, errors = corrupt.corrupt(text, n, rng=rng, vocab=vocab)
        if not errors:                  # nothing applied -> would duplicate the clean text
            continue
        used.update(e["type"] for e in errors)
        rows.append({"text": bad, "score": corrupt.score_for(len(errors)), "label": "poor",
                     "n_errors": len(errors), "errors": errors, "group": group,
                     "source": "synthetic"})
    return rows, used


def dalaj_rows(classes):
    """Real learner sentences from DaLAJ-GED train (CC BY 4.0, Språkbanken).

    label 1 = incorrect (exactly one error), 0 = correct. Incorrect sentences are kept only
    if their SweLL error class (first letter of meta.error_label) is in `classes`, e.g. "MSL"
    = morphology, syntax, lexical; spelling (O) and punctuation (P) are left out by default.
    Each incorrect sentence gets the same group id as its corrected version (rebuilt from
    the stored correction + character span), so the ranking loss sees real minimal pairs.
    """
    from datasets import load_dataset
    rows = []
    for r in load_dataset("sbx/superlim-2", "dalaj-ged-superlim", split="train"):
        text, meta = r["sentence"], r["meta"]
        if r["label"] == 0:
            rows.append({"text": text, "score": corrupt.score_for(0), "label": "good",
                         "n_errors": 0, "errors": [], "group": _gid(text), "source": "dalaj"})
            continue
        tag = (meta.get("error_label") or "").strip()
        if not tag or not set(c.strip()[0] for c in tag.split(",")) <= set(classes):
            continue
        span, fix = meta.get("error_span") or {}, (meta.get("confusion_pair") or {}).get("correction")
        if span.get("start") is not None and fix is not None:
            corrected = text[:span["start"]] + fix + text[span["stop"]:]
        else:
            corrected = text                       # no pair available: its own group
        rows.append({"text": text, "score": corrupt.score_for(1), "label": "poor", "n_errors": 1,
                     "errors": [{"type": f"dalaj-{tag}", "desc": f"{meta.get('confusion_pair')}"}],
                     "group": _gid(corrected), "source": "dalaj"})
    return rows


def _gid(text):
    return "dalaj-" + hashlib.md5(" ".join(text.split()).encode()).hexdigest()[:12]


def toy_rows(path):
    """Their 478 hand-made examples, kept with their own scores."""
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rows.append({"text": r["text"], "score": r["score"], "label": r["label"],
                     "n_errors": None, "errors": [r["error"]] if r["error"] else [],
                     "group": f"toy-{r['group']}", "source": "toy"})
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=["fineweb2", "wikipedia", "file"], default="fineweb2")
    ap.add_argument("--file", help="text file for --source file")
    ap.add_argument("--n_texts", type=int, default=50_000, help="number of clean texts")
    ap.add_argument("--toy", default="data/train.jsonl", help="their toy train set ('' to skip)")
    ap.add_argument("--dalaj", default="", help='add DaLAJ train errors of these classes, e.g. "MSL"')
    ap.add_argument("--dev_fraction", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/built")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    if args.source in HF_SOURCES:
        clean = list(hf_texts(args.source, args.n_texts, rng, args.seed))
    else:
        clean = file_texts(args.file, args.n_texts, rng)
    print(f"clean texts: {len(clean)}")

    vocab = corrupt.build_vocab(clean, min_count=2)
    print(f"vocabulary: {len(vocab)} words")

    rows, used = make_pairs(clean, rng, vocab)
    if args.toy and Path(args.toy).exists():
        rows += toy_rows(args.toy)
    if args.dalaj:
        d = dalaj_rows(args.dalaj)
        pairs = len({r["group"] for r in d if r["label"] == "poor"}
                    & {r["group"] for r in d if r["label"] == "good"})
        print(f"DaLAJ ({args.dalaj}): {sum(r['label'] == 'good' for r in d)} correct, "
              f"{sum(r['label'] == 'poor' for r in d)} incorrect, {pairs} groups with a real pair")
        rows += d

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {s: open(out / f"{s}.jsonl", "w", encoding="utf-8") for s in ("train", "dev")}
    split_counts = collections.Counter()
    for i, r in enumerate(rows):
        # toy rows always go to train: their test set is our dev-toy
        # toy and DaLAJ-train rows always go to train (their own dev/test sets stay separate)
        split = "train" if r["source"] in ("toy", "dalaj") else split_of(r["group"], args.dev_fraction)
        files[split].write(json.dumps({"id": i, **r}, ensure_ascii=False) + "\n")
        split_counts[split, r["label"]] += 1
    for f in files.values():
        f.close()

    # ---- stats: put these in the paper's data section
    print("\nrows per split/label:", dict(split_counts))
    print("errors per text:", collections.Counter(r["n_errors"] for r in rows
                                                  if r["source"] == "synthetic"))
    total = sum(used.values())
    print("\nerror type      used   share  target")
    tgt_total = sum(TARGET_MIX.values())
    for name in corrupt.GENERATORS:
        print(f"{name:15s} {used[name]:6d}  {used[name] / total:5.1%}  "
              f"{TARGET_MIX[name] / tgt_total:5.1%}")


if __name__ == "__main__":
    main()
