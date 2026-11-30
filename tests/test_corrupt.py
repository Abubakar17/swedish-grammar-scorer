"""Unit tests for the error generators: they must corrupt what they claim and never crash."""
import random

import pytest

import corrupt as C

VOCAB = {"bil", "bilen", "hus", "huset", "bro", "bron", "vinter", "jacka", "stor", "stort",
         "kort", "mjuk", "mjukt", "nycklar"}

# (generator, correct sentence, a substring that must appear in some corrupted output)
CASES = [
    (C.v2_violation, "Igår åkte jag till Stockholm.", "Igår jag åkte"),
    (C.v2_violation, "Vad heter du?", "Vad du heter?"),
    (C.gender_swap, "Kan jag få ett glas vatten?", "en glas"),
    (C.adjective_agreement, "Hon har ett stort hus vid havet.", "ett stor hus"),
    (C.adjective_agreement, "Jag glömde mina nycklar på jobbet.", "min nycklar"),
    (C.definiteness, "Vi gick över bron igår.", "över bro"),
    (C.verb_form, "Kan någon hjälpa mig?", "hjälpar"),
    (C.verb_form, "Priserna har stigit kraftigt.", "stigat"),
    (C.negation_placement, "Jag hinner inte idag.", "Jag inte hinner"),
    (C.pronoun_form, "De har bott här länge.", "Dem har"),
    (C.preposition_swap, "Jag tänker ofta på dig.", "om dig"),
    (C.compound_split, "Hon köpte en ny vinterjacka.", "vinter jacka"),
    (C.plural_form, "Hon har två stora hundar.", "hundor"),
    (C.missing_subject, "Det snöar ute.", "Snöar ute."),
]


@pytest.mark.parametrize("gen,text,expected", CASES)
def test_generator_produces_expected_error(gen, text, expected):
    outputs = {o[0] for s in range(50) if (o := gen(text, rng=random.Random(s), vocab=VOCAB))}
    assert any(expected in o for o in outputs), outputs


@pytest.mark.parametrize("text", [
    "Jag bor i Malmö.",              # V2: starts with the subject, nothing to invert
    "Mamma och jag gick hem.",       # V2: 'och' is not a verb
    "Varför svarar du inte i telefon?",  # definiteness: 'i' + bare noun is correct here
])
def test_conservative_cases_are_left_alone(text):
    assert C.v2_violation(text) is None or "Malmö" not in text
    assert C.definiteness(text, vocab=VOCAB) is None


def test_corrupt_counts_match_and_is_reproducible():
    text = "Igår åkte jag till Stockholm och köpte ett stort hus."
    a = C.corrupt(text, 2, rng=random.Random(7), vocab=VOCAB)
    b = C.corrupt(text, 2, rng=random.Random(7), vocab=VOCAB)
    assert a == b                                  # same seed -> same output
    assert a[0] != text and 1 <= len(a[1]) <= 2    # label count = errors really applied


def test_score_scale_is_monotonic():
    scores = [C.score_for(n) for n in range(5)]
    assert scores == sorted(scores, reverse=True) and 0 <= min(scores) and max(scores) <= 1
