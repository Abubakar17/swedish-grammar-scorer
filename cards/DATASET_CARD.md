---
language: sv
license: other
license_name: mixed-odc-by-and-cc-by-4.0
task_categories:
  - text-classification
tags:
  - grammatical-error-detection
  - swedish
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: dev
        path: dev.jsonl
---

# Swedish grammaticality training data

Training data for [Abubakar17/swedish-grammar-scorer](https://huggingface.co/Abubakar17/swedish-grammar-scorer):
Swedish texts with a correctness score from 0 to 1.

Fields: `text`, `score` (0.95 correct; 0.40 / 0.22 / 0.12 / 0.05 for 1 / 2 / 3 / 4+ errors),
`label` (good/poor), `n_errors`, `errors` (type + description), `group` (a correct text and its
corrupted copy share a group), `source`.

## Sources

| source | What | Licence |
|---|---|---|
| `synthetic` | Short texts (1-3 sentences) from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `swe_Latn`, kept as correct, plus a copy with 1-3 errors from 11 rule-based generators (V2 word order, en/ett, adjective/possessive agreement, definiteness, verb forms, adverb placement, pronoun case, prepositions, compound splitting, plurals, missing subject) | ODC-By 1.0 (FineWeb-2) |
| `dalaj` | [DaLAJ-GED](https://spraakbanken.gu.se/resurser/superlim) train split (Språkbanken Text, University of Gothenburg): real learner sentences with one error in morphology, syntax or word choice, and correct sentences. Spelling and punctuation errors were excluded | CC BY 4.0 |

The assignment's 478 hand-made toy examples were also used in training but are not
redistributed here; `build_data.py --toy` re-adds them from the assignment's starter repo.

## How it was built

`python build_data.py --n_texts 30000 --toy <starter>/data/train.jsonl --dalaj MSL --seed 42`
from https://github.com/Abubakar17/swedish-grammar-scorer. Error types are balanced toward the
mix in the toy data; pairs are split by group so no text straddles train and dev.

## Attribution

- FineWeb-2: Penedo et al., HuggingFaceFW, ODC-By 1.0; also subject to CommonCrawl's terms of use.
- DaLAJ-GED: Volodina et al. (2023), "DaLAJ-GED - a dataset for Grammatical Error Detection tasks on Swedish", NLP4CALL; CC BY 4.0.
