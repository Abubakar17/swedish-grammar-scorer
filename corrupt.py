"""Swedish error generators.

Each generator takes a CORRECT Swedish text and returns (corrupted_text, description),
or None when the text doesn't have the shape the generator needs.

Key idea: we start from correct text, so we never need to *detect* errors - only create
them. Every generator is conservative: when unsure, it returns None rather than risk
producing a sentence that is accidentally still correct (which would be label noise).

All randomness goes through an `rng` argument (random.Random(seed)) for reproducibility.
"""

import random
import re

# ---------------------------------------------------------------- word lists
SUBJ = {"jag", "du", "han", "hon", "vi", "ni", "de", "det", "den", "man"}
SUBORDINATORS = {"att", "eftersom", "om", "när", "som", "därför", "fast", "medan",
                 "innan", "tills", "ifall", "då", "sedan", "trots", "fastän", "vilket"}
NOT_VERB = {"och", "eller", "men", "att", "som", "när", "om", "i", "på", "med", "till",
            "för", "av", "från", "efter", "inte", "en", "ett",
            # verb particles ("äta upp", "gå ut") are not verbs
            "upp", "ut", "in", "ner", "bort", "fram", "hem", "tillbaka", "över", "undan",
            # question words: "förklara hur det" must not become "förklara det hur"
            "hur", "vad", "vem", "varför", "vilken", "vilket", "vilka", "var"}
FUNCTION = {"som", "och", "i", "på", "till", "med", "för", "av", "att", "är", "var",
            "har", "från", "om", "men", "eller", "så", "när", "än"}
INTENSIFIERS = {"mycket", "ganska", "väldigt", "lite", "riktigt", "helt", "så", "för"}
SENT_ADVERBS = {"inte", "aldrig", "alltid", "ofta", "också", "redan", "fortfarande",
                "bara", "nog", "ju", "egentligen", "verkligen", "sällan"}
PREPOSITIONS = {"i", "på", "till", "från", "med", "över", "under", "vid", "genom",
                "efter", "för", "av", "om", "mot", "utan", "bakom", "framför"}
MODALS = {"kan", "kunde", "ska", "skulle", "vill", "ville", "måste", "får", "fick",
          "bör", "borde", "brukar", "behöver", "tänker", "försöker", "börjar", "slutade"}
PLURAL_DETS = {"två", "tre", "fyra", "fem", "sex", "tio", "många", "några", "alla",
               "flera", "inga", "olika", "mina", "dina", "våra", "era", "sina", "dessa"}
IMPERSONAL_VERBS = {"regnar", "snöar", "blåser", "är", "var", "finns", "fanns", "blir",
                    "blev", "verkar", "känns", "kändes", "gick", "går", "spelar"}
# words ending in -en/-n/-et/-t that are NOT definite nouns
NOT_DEFINITE = {"vatten", "öken", "fröken", "botten", "socken", "även", "igen", "sen",
                "men", "hen", "ben", "egen", "liten", "mycket", "litet", "eget", "allt",
                "något", "inget", "sent", "fort", "rätt", "lätt", "helt", "inuti",
                "mitten", "morgon", "himmel", "ingen", "någon", "annan", "ensam"}

PUNCT_RE = re.compile(r"^(.*?)([.,!?;:\"')]*)$")


def split_punct(tok):
    """'du?' -> ('du', '?') so punctuation stays put when words move."""
    m = PUNCT_RE.match(tok)
    return m.group(1), m.group(2)


def _is_plain_word(w):
    return w.isalpha() and w.islower()


# ---------------------------------------------------------------- generators
def v2_violation(text, rng=random, vocab=None):
    """Igår åkte jag -> Igår jag åkte ; Vad heter du? -> Vad du heter?"""
    toks = text.split()
    if len(toks) < 3 or toks[0].lower() in SUBJ:
        return None
    for k in range(2, min(6, len(toks))):
        word, punct = split_punct(toks[k])
        prev, prev_punct = split_punct(toks[k - 1])
        if word.lower() in SUBJ and prev.lower() not in NOT_VERB and not prev_punct \
                and prev.isalpha():
            toks[k - 1], toks[k] = word, prev + punct
            return " ".join(toks), f"V2 violation ('{prev} {word}' -> '{word} {prev}')"
    return None


def gender_swap(text, rng=random, vocab=None):
    """ett hus -> en hus ; en bil -> ett bil"""
    toks = text.split()
    skip_after = {"av", "och", "eller", "till", "gång", "annan", "annat"}
    idx = [i for i, t in enumerate(toks[:-1])
           if t.lower() in ("en", "ett")
           and toks[i + 1].lower() not in skip_after
           and toks[i + 1].isalpha()]
    if not idx:
        return None
    i = rng.choice(idx)
    old = toks[i]
    new = "ett" if old.lower() == "en" else "en"
    if old[0].isupper():
        new = new.capitalize()
    toks[i] = new
    return " ".join(toks), f"wrong gender ('{old} {toks[i + 1]}' -> '{new} {toks[i + 1]}')"


# each correct possessive -> wrong forms a learner might use
POSSESSIVES = {"min": ["mitt", "mina"], "din": ["ditt", "dina"], "sin": ["sitt", "sina"],
               "vår": ["vårt", "våra"], "mitt": ["min", "mina"], "ditt": ["din", "dina"],
               "sitt": ["sin", "sina"], "vårt": ["vår", "våra"], "mina": ["min", "mitt"],
               "dina": ["din", "ditt"], "sina": ["sin", "sitt"], "våra": ["vår", "vårt"]}
COMPARATIVE_CUES = {"blir", "är", "var", "blev", "bli", "mycket", "lite", "allt", "ännu",
                    "något", "betydligt"}


def adjective_agreement(text, rng=random, vocab=None):
    """ett stort hus -> ett stor hus ; en stor bil -> en stort bil"""
    toks = text.split()
    cands = []
    for i in range(len(toks) - 2):
        art, adj, nxt = toks[i].lower(), toks[i + 1], split_punct(toks[i + 2])[0].lower()
        if not _is_plain_word(adj) or adj in INTENSIFIERS or not nxt.isalpha():
            continue
        if nxt in FUNCTION:          # "en bil som" -> 'bil' is a noun, not an adjective
            continue
        if art == "ett" and adj.endswith("t") and not adj.endswith("tt") and len(adj) > 3:
            new = adj[:-1]
        elif art == "en" and not adj.endswith("t") and len(adj) > 2:
            new = adj + "t"
        else:
            continue
        # with a vocabulary, require the new form to be a real word (avoids "bilt")
        if vocab is not None and new not in vocab:
            continue
        cands.append((i + 1, new))
    for i in range(len(toks)):
        w, p = split_punct(toks[i])
        wl = w.lower()
        nxt = split_punct(toks[i + 1])[0] if i + 1 < len(toks) else ""
        # possessives: mina nycklar -> min nycklar ; mitt hus -> min hus ; min bil -> mitt bil
        if wl in POSSESSIVES and nxt and _is_plain_word(nxt) and nxt not in FUNCTION:
            new = rng.choice(POSSESSIVES[wl])
            cands.append((i, (new.capitalize() if w[0].isupper() else new) + p))
        # predicative: den blir mjuk -> den blir mjukt
        if i + 2 < len(toks) and wl in ("den", "han", "hon") \
                and toks[i + 1].lower() in ("är", "var", "blir", "blev"):
            adj, ap = split_punct(toks[i + 2])
            if _is_plain_word(adj) and not adj.endswith("t") and adj not in FUNCTION \
                    and adj not in SENT_ADVERBS and adj not in INTENSIFIERS \
                    and vocab is not None and adj + "t" in vocab:
                cands.append((i + 2, adj + "t" + ap))
        # comparative: blir kortare -> blir mer kort
        if _is_plain_word(w) and w.endswith("are") and len(w) >= 6 and vocab is not None \
                and w[:-3] in vocab \
                and ((i > 0 and toks[i - 1].lower() in COMPARATIVE_CUES) or nxt.lower() == "än"):
            cands.append((i, "mer " + w[:-3] + p))
    if not cands:
        return None
    j, new = rng.choice(cands)
    old = toks[j]
    toks[j] = new
    return " ".join(toks), f"agreement error ('{old}' -> '{new}')"


def _strip_definite(w, vocab):
    """bron -> bro, huset -> hus, bilen -> bil. Returns None when unsure."""
    if len(w) < 4 or w in NOT_DEFINITE:
        return None
    options = []
    if w.endswith(("en", "et")):
        options.append(w[:-2])
    if w.endswith(("n", "t")) and w[-2] in "aeiouyåäö":
        options.append(w[:-1])
    for base in options:
        if len(base) < 2:
            continue
        if vocab is not None:
            if base in vocab:
                return base
        elif base[-1] not in "aeiouyåäö" or w[-2] in "aeiouyåäö":
            return base
    return None


# "till fest", "efter mat" are correct Swedish, so only prepositions where a bare
# singular noun is almost always wrong ("över bro", "vid hav", "under natt")
# "i" was removed: "svara i telefon", "gå i skola" are correct, and generating
# "i hus" taught the model to flag them (a false alarm found in error analysis).
DEFINITE_PREPS = {"över", "under", "vid", "genom", "bakom", "framför", "mot"}


def definiteness(text, rng=random, vocab=None):
    """över bron -> över bro ; den nya chefen -> den nya chef"""
    toks = text.split()
    cands = []
    for i in range(len(toks) - 1):
        head = toks[i].lower()
        if head in DEFINITE_PREPS:
            j = i + 1
        elif head in ("den", "det", "de") and i + 2 < len(toks) \
                and _is_plain_word(toks[i + 1]) and toks[i + 1].endswith("a"):
            j = i + 2                       # den nya [chefen]
        else:
            continue
        word, punct = split_punct(toks[j])
        if not _is_plain_word(word):        # skips names: "i Sverige"
            continue
        base = _strip_definite(word, vocab)
        if base:
            cands.append((j, base + punct, word, base))
    # sentence-start subject noun: "Bilen stod parkerad" -> "Bil stod parkerad"
    if vocab and len(toks) > 2 and toks[0][:1].isupper() and toks[0].isalpha() \
            and _is_plain_word(toks[1]) and toks[1] not in FUNCTION:
        word = toks[0].lower()
        base = _strip_definite(word, vocab) if word in vocab else None
        if base:
            cands.append((0, base.capitalize(), toks[0], base.capitalize()))
    if not cands:
        return None
    j, new_tok, old, base = rng.choice(cands)
    toks[j] = new_tok
    return " ".join(toks), f"wrong definite/indefinite form ('{old}' -> '{base}')"


QUESTION_WORDS = {"vem", "vad", "var", "hur", "när", "varför", "vilken", "vilket", "vilka"}
# present-tense-looking words that are not verbs (or whose change isn't an error)
NOT_PRESENT = {"där", "här", "efter", "under", "över", "sedan", "eller", "kanske",
               "aldrig", "bara", "nästan", "inför", "andra", "mer", "fler", "ner"}
INDEF_SUBJ = {"någon", "ingen", "alla", "något", "inget", "båda", "många"}
IMPERATIVE_NEXT = {"mig", "dig", "oss", "honom", "henne", "dem", "inte", "hit", "hem",
                   "upp", "ut", "in", "på", "till", "den", "det"}


def verb_form(text, rng=random, vocab=None):
    """kan hjälpa -> kan hjälper ; har stängt -> har stängd / har stängde"""
    toks = text.split()
    cands = []
    for i, t in enumerate(toks[:-1]):
        tl = t.lower()
        if tl in MODALS or tl == "att":
            # find the infinitive within the next 2 words, skipping pronouns/adverbs
            for j in range(i + 1, min(i + 3, len(toks))):
                w, p = split_punct(toks[j])
                if w.lower() in SUBJ or w.lower() in SENT_ADVERBS or w.lower() in INDEF_SUBJ:
                    continue                        # "kan någon hjälpa", "ska vi inte gå"
                if w.endswith("rna"):               # plural nouns: "klimatförändringarna"
                    break
                if _is_plain_word(w) and w.endswith("a") and len(w) > 3 and tl != "att" \
                        or (tl == "att" and j == i + 1 and _is_plain_word(w)
                            and w.endswith("a") and len(w) > 3):
                    cands.append((j, w + "r" + p, w, w + "r"))
                break
        elif tl in ("har", "hade", "ha"):
            for j in range(i + 1, min(i + 3, len(toks))):
                w, p = split_punct(toks[j])
                if w.lower() in SUBJ or w.lower() in SENT_ADVERBS:
                    continue
                if _is_plain_word(w) and len(w) > 4:
                    if w.endswith("it") and len(w) > 4:
                        new = w[:-2] + "at"                 # stigit -> stigat, skrivit -> skrivat
                    elif w.endswith("at"):
                        new = w[:-2] + rng.choice(["ade", "ad"])
                    elif w.endswith("t") and w[-2] in "lnrgmvd":
                        new = w[:-1] + rng.choice(["de", "d"])
                    else:
                        break
                    cands.append((j, new + p, w, new))
                break
    for i in range(1, len(toks)):
        w, p = split_punct(toks[i])
        prev = toks[i - 1].lower()
        if not _is_plain_word(w) or len(w) < 4 or w in NOT_VERB or w in SENT_ADVERBS:
            continue
        after_subject = prev in SUBJ or (i == 1 and prev in QUESTION_WORDS) \
            or prev in SENT_ADVERBS
        if after_subject and w.endswith("er") and w not in NOT_PRESENT:
            cands.append((i, w[:-2] + "ar" + p, w, w[:-2] + "ar"))   # äger -> ägar
        if after_subject and w.endswith("ar") and w not in NOT_PRESENT:
            cands.append((i, w[:-1] + p, w, w[:-1]))                 # påverkar -> påverka
        if prev in ("är", "var", "blir", "blev") and w.endswith("et") and len(w) > 5:
            cands.append((i, w[:-2] + "it" + p, w, w[:-2] + "it"))   # tillåtet -> tillåtit
    # imperative: "Ring mig" -> "Ringa mig" (verb first, then an object/particle)
    first = toks[0]
    if len(toks) > 1 and first.isalpha() and first[0].isupper() and len(first) >= 3 \
            and first.lower() not in SUBJ | QUESTION_WORDS | NOT_VERB \
            and not first.lower().endswith("a") \
            and split_punct(toks[1])[0].lower() in IMPERATIVE_NEXT:
        cands.append((0, first + "a", first, first + "a"))
    if not cands:
        return None
    j, new_tok, old, new = rng.choice(cands)
    toks[j] = new_tok
    return " ".join(toks), f"wrong verb form ('{old}' -> '{new}')"


def negation_placement(text, rng=random, vocab=None):
    """jag hinner inte -> jag inte hinner ; att jag inte hinner -> att jag hinner inte"""
    toks = text.split()
    cands = []
    for k in range(len(toks) - 2):
        pron = toks[k].lower()
        if pron not in SUBJ:
            continue
        a, b = split_punct(toks[k + 1]), split_punct(toks[k + 2])
        if a[1]:                                   # punctuation between: different clause
            continue
        before = toks[k - 1].lower() if k > 0 else ""
        if before in SUBORDINATORS:
            # subordinate clause: correct order is pron + ADV + verb -> break it
            if a[0].lower() in SENT_ADVERBS and _is_plain_word(b[0]) \
                    and b[0] not in NOT_VERB:
                cands.append((k + 1, k + 2))
        else:
            # main clause: correct order is pron + verb + ADV -> break it
            if b[0].lower() in SENT_ADVERBS and _is_plain_word(a[0]) \
                    and a[0] not in NOT_VERB:
                cands.append((k + 1, k + 2))
    if not cands:
        return None
    x, y = rng.choice(cands)
    (wx, px), (wy, py) = split_punct(toks[x]), split_punct(toks[y])
    toks[x], toks[y] = wy, wx + py
    return " ".join(toks), f"adverb/negation placement ('{wx} {wy}' -> '{wy} {wx}')"


OBJ_TO_SUBJ = {"dem": "de", "honom": "han", "henne": "hon", "mig": "jag", "oss": "vi",
               "dig": "du"}
# Error analysis on their test set found "Oss två borde prata", so all of these are real.
SUBJ_TO_OBJ = {"de": "dem", "vi": "oss", "jag": "mig", "han": "honom", "hon": "henne"}
REFLEXIVE = {"sin": "", "sitt": "", "sina": ""}
POSSESSIVE_OF = {"han": "hans", "hon": "hennes", "de": "deras"}


def pronoun_form(text, rng=random, vocab=None):
    """med dem -> med de ; De bodde -> Dem bodde ; de sålde sitt hus -> de sålde deras hus"""
    toks = text.split()
    cands = []
    last_subj = None
    for i, t in enumerate(toks):
        w, p = split_punct(t)
        wl = w.lower()
        if wl in POSSESSIVE_OF:
            last_subj = wl
        if i > 0 and w in OBJ_TO_SUBJ and toks[i - 1].lower() in PREPOSITIONS:
            cands.append((i, OBJ_TO_SUBJ[w] + p, w, OBJ_TO_SUBJ[w]))
        elif i == 0 and wl in SUBJ_TO_OBJ:
            new = SUBJ_TO_OBJ[wl].capitalize()
            cands.append((i, new + p, w, new))
        elif wl in REFLEXIVE and last_subj:
            new = POSSESSIVE_OF[last_subj]
            cands.append((i, new + p, w, new))
    if not cands:
        return None
    j, new_tok, old, new = rng.choice(cands)
    toks[j] = new_tok
    return " ".join(toks), f"wrong pronoun form ('{old}' -> '{new}')"


# "till" -> "för" was dropped: "dansade till långt" -> "för långt" is still correct Swedish
PREP_SWAPS = {"i": "på", "på": "i", "om": "på"}


# Fixed verb/adjective + preposition pairs and a typical learner substitute.
COLLOCATIONS = {"tänka": ("på", "om"), "tänker": ("på", "om"), "tänkte": ("på", "om"),
                "vänta": ("på", "för"), "väntar": ("på", "för"), "väntade": ("på", "för"),
                "drömmer": ("om", "på"), "drömde": ("om", "på"), "intresserad": ("av", "i"),
                "intresserade": ("av", "i"), "stolt": ("över", "på"), "rädd": ("för", "av"),
                "beroende": ("av", "på"), "berättade": ("om", "på"), "handlar": ("om", "på"),
                "består": ("av", "på"), "bor": ("i", "på"), "bodde": ("i", "på")}


def preposition_swap(text, rng=random, vocab=None):
    """bor i Sverige -> bor på Sverige ; tänker på dig -> tänker om dig"""
    toks = text.split()
    cands = [(i, PREP_SWAPS[t]) for i, t in enumerate(toks[1:-1], 1) if t in PREP_SWAPS]
    for i in range(len(toks) - 1):
        key = toks[i].lower()
        # allow one adverb in between: "tänker ofta på"
        for j in (i + 1, i + 2):
            if key in COLLOCATIONS and j < len(toks) and toks[j] == COLLOCATIONS[key][0] \
                    and (j == i + 1 or toks[i + 1].lower() in SENT_ADVERBS):
                cands += [(j, COLLOCATIONS[key][1])] * 3     # prefer these: more realistic
    if not cands:
        return None
    i, new = rng.choice(cands)
    old = toks[i]
    toks[i] = new
    return " ".join(toks), f"wrong preposition ('{old}' -> '{new}')"


def compound_split(text, rng=random, vocab=None):
    """vinterjacka -> vinter jacka (särskrivning). Needs a vocabulary of real words."""
    if not vocab:
        return None
    toks = text.split()
    cands = []
    for i, t in enumerate(toks):
        w, p = split_punct(t)
        if not _is_plain_word(w) or len(w) < 8:
            continue
        for cut in range(4, len(w) - 3):
            left, right = w[:cut], w[cut:]
            if left in vocab and right in vocab and len(right) >= 4:
                cands.append((i, f"{left} {right}{p}", w, f"{left} {right}"))
                break
            # linking -s: arbetsmarknad -> arbets marknad
            if left.endswith("s") and left[:-1] in vocab and right in vocab and len(right) >= 4:
                cands.append((i, f"{left} {right}{p}", w, f"{left} {right}"))
                break
    if not cands:
        return None
    j, new_tok, old, new = rng.choice(cands)
    toks[j] = new_tok
    return " ".join(toks), f"compound written as two words ('{old}' -> '{new}')"


NOT_PLURAL_NOUN = PREPOSITIONS | FUNCTION | SENT_ADVERBS | NOT_VERB | {
    "fler", "mer", "andra", "olika", "sina", "mina", "dessa", "de", "dem", "hade", "var"}


def plural_form(text, rng=random, vocab=None):
    """många skolor -> många skolar ; två barn -> två barner ; fler -> mer"""
    toks = text.split()
    cands = [(i, "mer" + split_punct(t)[1], "fler", "mer") for i, t in enumerate(toks[:-1])
             if split_punct(t)[0] == "fler" and _is_plain_word(split_punct(toks[i + 1])[0])
             and split_punct(toks[i + 1])[0] not in FUNCTION]
    for i in range(len(toks) - 1):
        if toks[i].lower() not in PLURAL_DETS:
            continue
        j = i + 1
        if j + 1 < len(toks) and _is_plain_word(toks[j]) and toks[j].endswith("a") \
                and _is_plain_word(split_punct(toks[j + 1])[0]):
            j += 1                                   # många nya [skolor]
        w, p = split_punct(toks[j])
        if not _is_plain_word(w) or len(w) < 3 or w in NOT_PLURAL_NOUN:
            continue
        if w.endswith("or"):
            new = w[:-2] + "ar"
        elif w.endswith("ar"):
            new = w[:-2] + "or"
        elif w.endswith("er"):
            new = w[:-2] + "ar"
        elif w.endswith("are"):
            new = w + "r"                             # medarbetare -> medarbetarer
        elif w[-1] not in "aeiouyåäö":
            new = w + "er"                            # barn -> barner
        else:
            continue
        cands.append((j, new + p, w, new))
    if not cands:
        return None
    j, new_tok, old, new = rng.choice(cands)
    toks[j] = new_tok
    return " ".join(toks), f"wrong plural form ('{old}' -> '{new}')"


def missing_subject(text, rng=random, vocab=None):
    """Det snöar -> Snöar ; Det finns många -> Finns många"""
    toks = text.split()
    cands = [i for i in range(len(toks) - 1)
             if toks[i] in ("Det", "det") and (i == 0 or toks[i - 1].endswith((".", "!", "?")))
             and split_punct(toks[i + 1])[0].lower() in IMPERSONAL_VERBS]
    if not cands:
        return None
    i = rng.choice(cands)
    nxt = toks[i + 1]
    toks[i + 1] = nxt[0].upper() + nxt[1:]
    del toks[i]
    return " ".join(toks), f"missing subject ('Det {nxt}' -> '{toks[i]}')"


GENERATORS = {
    "v2": v2_violation,
    "gender": gender_swap,
    "agreement": adjective_agreement,
    "definite": definiteness,
    "verb_form": verb_form,
    "negation": negation_placement,
    "pronoun": pronoun_form,
    "preposition": preposition_swap,
    "compound": compound_split,
    "plural": plural_form,
    "missing_subject": missing_subject,
}


# ---------------------------------------------------------------- combining + labels
SCORE_BY_COUNT = {0: 0.95, 1: 0.40, 2: 0.22, 3: 0.12}


def score_for(n_errors):
    """Label scale copied from their toy data: 0 errors ~0.95, 1 ~0.40, 2 ~0.22, 3 ~0.12."""
    return SCORE_BY_COUNT.get(n_errors, 0.05)


def corrupt(text, n_errors, rng=random, vocab=None, weights=None):
    """Apply up to n_errors DIFFERENT generators to one text.

    weights: optional {generator_name: weight}. Higher weight = tried earlier, so rare
    error types can be favoured to keep the dataset balanced.

    Returns (new_text, errors) where errors is a list of {"type", "desc"} dicts. The list
    may be shorter than n_errors (or empty) if not enough generators apply; the label must
    always be based on len(errors), i.e. on what really happened.
    """
    names = list(GENERATORS)
    rng.shuffle(names)
    if weights:
        # weighted random order: each name gets key = random ** (1 / weight)
        names.sort(key=lambda n: -(rng.random() ** (1.0 / max(weights.get(n, 1.0), 1e-6))))
    errors = []
    for name in names:
        if weights and weights.get(name, 1.0) <= 0:   # weight 0 = this type is capped
            continue
        if len(errors) == n_errors:
            break
        out = GENERATORS[name](text, rng=rng, vocab=vocab)
        if out and out[0] != text:
            text = out[0]
            errors.append({"type": name, "desc": out[1]})
    return text, errors


def build_vocab(texts, min_count=2):
    """Set of lowercase words seen at least min_count times; used to reject non-words."""
    counts = {}
    for t in texts:
        for w in re.findall(r"[a-zåäöé]+", t.lower()):
            counts[w] = counts.get(w, 0) + 1
    return {w for w, c in counts.items() if c >= min_count}
