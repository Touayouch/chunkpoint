import random

from train.data import crop
from train.metrics import BreakScorer, match


def test_match_tolerance():
    assert match([10, 20], [12, 30], tol=3) == 1
    assert match([10, 12], [11], tol=3) == 1
    assert match([10], [14], tol=3) == 0


def test_scorer_levels():
    s = BreakScorer(tol=1)
    s.add(gold=[0, 1, 0, 0, 2, 0], pred=[0, 0, 1, 0, 1, 0])
    r = s.result()
    assert r["any_f1"] == 1.0
    assert r["paragraph_p"] == 0.5 and r["paragraph_r"] == 1.0
    assert r["section_r"] == 0.0


def test_crop_keeps_alignment():
    ids = list(range(100))
    labels = [i % 7 for i in ids]
    x, y = crop(ids, labels, 30, random.Random(0))
    assert len(x) == 30 and all(b == a % 7 for a, b in zip(x, y, strict=True))
    assert crop(ids[:10], labels[:10], 30, random.Random(0)) == (ids[:10], labels[:10])
