# Progress notes

Last updated: 1 Dec 2026, 00:15. Read this first when you come back.

## Where we are

| Phase (see plan doc) | Status |
|---|---|
| 0. Setup + baseline | Done. Baseline reproduced: 0.529 / 0.784 |
| 1. Training data | Done for now: generators v3, FineWeb-2 builder. LLM-made errors not started |
| 2. Fine-tuning | In progress. Best so far: **E5 = 0.807 / 0.967**, DaLAJ dev 0.876 (base, v3 + DaLAJ train). Gate B2 passed |
| 3. Speed | Not started |
| 4. Evaluation | Started: error analysis twice. DaLAJ script written, not run yet |
| 5. Packaging | **Submittable.** base_v5 published: model `Abubakar17/swedish-grammar-scorer`, data `Abubakar17/swedish-grammar-scorer-data`. Graders' evaluate.py with the Hub model: 0.807 / 0.967, 726/min. Paper drafted: `paper/paper.tex` + PDF (TBDs: ablation, seeds, DaLAJ test) |

Plan doc (phases, gates, paper outline):
https://claude.ai/artifact/QAFd9kWZq233aRDL4G8zGV

## Results so far (all on their 120-example toy test, measured with their evaluate.py)

| Run | Change | Spearman | ROC-AUC |
|---|---|---|---|
| B0 | their baseline (frozen large + SVR) | 0.529 | 0.784 |
| E1 | fine-tune base + synthetic data (v1 generators) | 0.683 | 0.865 |
| E2 | v2 generators (error types found by error analysis) | 0.772 | 0.917 |
| E3 | ModernBERT-large, v2 data | not run yet (~32 min on T4) | |
| E4 | v3 generators (possessive, comparative, supine, mer/fler, predicative) | 0.791 | 0.953 |
| E5 | + DaLAJ-GED train (real learner errors, M/S/L classes) | **0.807** | **0.967** |

Full details in `results.csv`.

## Independent test: DaLAJ-GED (real learner Swedish)

E4 on DaLAJ **test** (looked at once, as a baseline; from now on decide on DaLAJ **dev**):
overall ROC-AUC **0.652**. By SweLL error class: morphology 0.720, orthography 0.654,
syntax 0.642, lexical 0.598, punctuation 0.522. Morphology (what most generators target) is
best; punctuation (never generated) is chance. Syntax is weak because our syntax generators
mostly fire after pronouns. The 0.95 -> 0.65 drop is the synthetic-vs-real gap.
NB: in DaLAJ, label 1 = INCORRECT.

DaLAJ **dev**, fair comparison: E4 0.621 -> **E5 0.876** (+0.255). Every class improved, even
spelling (0.63 -> 0.85) and punctuation (0.55 -> 0.80), which we did NOT train on. Leakage check:
only 0.2% of dev and 0.5% of test sentences (after correction) also occur in train, so the gain
is real. Likely reason for the O/P gains: DaLAJ's *correct* sentences teach the model what correct
learner-style Swedish looks like, so it stops flagging that register (fewer false alarms).
Caveat: DaLAJ dev is in-distribution for DaLAJ train; the toy test (+0.016 / +0.014) is the
out-of-distribution check and moved much less (within noise, but in the right direction).

**Final DaLAJ-GED test (run once, shipped base_v5): ROC-AUC 0.898** (M 0.936, S 0.912, L 0.876, O 0.861,
P 0.832). E4 on the same test: 0.652. Test is manually proofread (dev is not), which likely explains test > dev.

## What we learned (the story for the paper and the interview)

1. **Frozen embeddings + mean pooling can't see small errors.** "bro" vs "bron" changes
   1 of about 12 token vectors, and averaging washes it out. Fine-tuning fixes this: E1, +0.15 Spearman.
2. **Corrupting correct text is easier than detecting errors.** We start from correct text, so
   swapping en/ett is guaranteed wrong without a dictionary. That's why synthetic data works.
3. **Precision over coverage in generators.** We removed rules that can produce correct
   Swedish ("dansade till långt" -> "för långt"), because a wrong label teaches the model wrong things.
4. **The model learns our generators.** E1: synthetic dev 0.85 vs toy 0.68. The gap shrinks as
   generators cover more real error types (E2: 0.86 vs 0.77). Data matters more than model size here.
5. **Generators can cause false alarms.** "i hus" errors made the model distrust the correct
   "svara i telefon"; "har stängd" errors made it distrust the correct "blev utsedd".
6. **Intuition was wrong once.** I removed "Mig/Oss" subject errors as unrealistic; the
   test set contained "Oss två borde prata". Data beats intuition.
7. **120 examples is noisy.** dev-toy moves by about ±0.03 between checkpoints, so smaller
   differences are not meaningful. Use 3 seeds for the final numbers.
8. **Honesty point.** Generators v2/v3 were designed by looking at dev-toy mistakes, so
   dev-toy scores are optimistic. DaLAJ-GED (never inspected) is our independent check.
9. **Wikipedia was the wrong source.** It's third-person and full of bot stubs, so pronoun-based
   generators rarely applied. FineWeb-2 web text matches the task's everyday register.
10. **Unauthenticated HF downloads are throttled.** Setting HF_TOKEN made the build 20 min -> 7 s.

## Next steps, in order (commands are in notebooks/colab.ipynb)

1. ~~E4~~ done: 0.791 / 0.953. **Generators are now frozen** for dev-toy-driven changes:
   further fixes would just fit those 120 sentences. Any new generator work is guided by
   DaLAJ's *dev* split, keeping DaLAJ *test* untouched for the final number.
2. ~~E5~~ done, see above. Original note: **add DaLAJ train errors (M, S, L classes)** to v3 data:
   `build_data.py --dalaj MSL --out data/built_v5`, then train base. Real learner errors
   should cover syntax/lexical/idioms that rules can't. Judge on DaLAJ dev + toy.
   Ablation later: `--dalaj MSLOP` (with spelling + punctuation).
3. **E6: large on built_v5** (not run yet; the Drive folder `large_v5` is a leftover from the crash). First attempt ran out of GPU memory on the T4 at step ~250 (long DaLAJ
   sentences, batch 32). Needs `--grad_ckpt` (added 30 Nov), ~60-70 min. Optional: base is likely the
   shipped model anyway, because loading time dominates the speed metric. Answers "does model size help?"
   If large beats base by more than ~0.03, consider distilling large into base for speed.
3. **DaLAJ evaluation** (run on base_v3 first, before E3). Run `python eval_dalaj.py --inspect` first to see the columns, then
   `python eval_dalaj.py --model <best>`. Gives overall + per-category ROC-AUC on real learner text.
4. ~~Ablation~~ done: MSE-only gives toy 0.793 / 0.963 and DaLAJ dev 0.876 (identical). The ranking loss has no
   measurable effect: the labels (0.95 vs <=0.40) already separate pairs by ~0.55, more than its 0.2 margin.
   Shipped model stays base_v5. Original note: **Ablation for the paper:** best config with `--rank_weight 0` (no ranking loss).
   Is the ranking loss actually helping?
5. **Seeds:** rerun the final config with `--seed 1` and `--seed 2`; report mean ± std.
6. **Speed (Phase 3):** time model loading vs scoring; try `--epochs 1` (dev-toy peaked
   around step 1500 = 1 epoch); consider int8 on CPU.
7. **Optional, data:** LLM-written learner errors for idioms and collocations rules can't
   make ("lösa sig själv", "bestämde att stanna").
8. **Packaging:** versions pinned. After E6 picks the model: update `cards/MODEL_CARD.md` numbers,
   run `publish.py` (notebook section 8), set `HUB_MODEL` in predict.py if the repo name differs,
   test `predict.py` with no local `model/` folder, then write the paper (outline in the plan doc).
   Bug found by unit tests (30 Nov): modal rule skipped 'någon' ("Kan någon hjälpa") - fixed;
   affects data built after that date only.

## Open problems (go in the limitations section)

- Still missed after E5: plural predicative agreement ("Barnen var trött", "Fönstren är smutsig").
- Still missed after E4: "måste att jobba" (modal + att), "Gör ont" (missing subject with
  'gör'), "intresserad av och kan" (dangling preposition). "Ringa mig" came back as missed:
  imperatives are rare in web text, so that generator fires rarely.
- Still missed: idioms ("lösa sig själv" -> "av sig själv"), missing reflexive ("bestämde att").
- "tänker ofta om dig" still missed even with the collocation rule; "tänka om" is also a
  real phrase ("reconsider"), which may confuse the model.
- False alarms on correct participles ("blev utsedd") and passives ("startades om").
- Some web "good" texts are headline fragments without a verb.
- Agreement and negation are under-represented (5-6% vs 12-15% targets) because their patterns
  are rarer in web text.

## Where things are saved

- Code: this repo (`github.com/Abubakar17/swedish-grammar-scorer`).
- Google Drive `MyDrive/swegram/`: `built` (v1 data), `built_v2`, `base` (E1 model),
  `base_v2` (E2 model, current best), `versions.txt`, `E1_scores.jsonl`.
- Their starter repo is re-cloned into `/content/swedish_correctness_classifier` each session.

## Repo map

| File | What it does |
|---|---|
| `corrupt.py` | Swedish error generators + `corrupt()` + label scale |
| `build_data.py` | FineWeb-2 -> clean 1-3 sentence texts -> good/poor pairs, balanced, split by group |
| `train.py` | Fine-tunes encoder + 1-unit head; MSE + pairwise ranking loss; keeps best checkpoint |
| `predict.py` | Submission entry point (fixed interface), length-sorted batches, fp16 on GPU |
| `error_analysis.py` | False alarms / missed errors on the toy test |
| `eval_dalaj.py` | Independent evaluation on DaLAJ-GED |
| `results.csv` | Every experiment's numbers |
| `notebooks/colab.ipynb` | All Colab cells in order, to resume a session |
