"""Tests for data building: pairs stay together, clean-text filter behaves."""
import random

import build_data as B


def test_split_is_deterministic_and_group_based():
    assert B.split_of("syn-1", 0.5) == B.split_of("syn-1", 0.5)
    rows, _ = B.make_pairs(["Igår åkte jag till Stockholm.", "Hon har ett stort hus."],
                           random.Random(0), vocab=None)
    splits = {}
    for r in rows:
        splits.setdefault(r["group"], set()).add(B.split_of(r["group"], 0.5))
    assert all(len(s) == 1 for s in splits.values())   # a pair never straddles splits


def test_make_pairs_labels():
    rows, _ = B.make_pairs(["Igår åkte jag till Stockholm."], random.Random(0), vocab=None)
    good = [r for r in rows if r["label"] == "good"]
    poor = [r for r in rows if r["label"] == "poor"]
    assert good[0]["score"] == 0.95
    assert poor and poor[0]["text"] != good[0]["text"] and poor[0]["score"] < 0.95


def test_looks_clean():
    assert B.looks_clean("Hon tog tåget till Stockholm igår.")
    assert not B.looks_clean("Läs mer här: www.exempel.se/sida")       # url
    assert not B.looks_clean("Tabell 3 (2019) 45 67 89 12 34 56.")      # digits/brackets
    assert not B.looks_clean("kort")                                     # too short
