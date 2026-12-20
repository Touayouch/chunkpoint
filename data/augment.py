"""Augmentations applied to windows before they are rendered."""

import re
import unicodedata
from dataclasses import replace

from .segment import NO_SPACE_LANGS
from .windows import drop_empty


def strip_punct(text, lang):
    sub = "" if lang in NO_SPACE_LANGS else " "
    text = "".join(sub if unicodedata.category(c).startswith("P") else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def asr(units, lang, rng):
    """Lowercase and remove punctuation, like a speech transcript."""
    return drop_empty([replace(u, text=strip_punct(u.text.lower(), lang)) for u in units])


def drop_headings(units, lang, rng):
    return drop_empty([replace(u, text="") if u.heading else u for u in units])


def _noisy(text, lang, rng):
    words = text.split(" ")
    out = []
    for w in words:
        r = rng.random()
        if lang not in NO_SPACE_LANGS and r < 0.03 and len(w) > 6:
            k = rng.randint(2, len(w) - 3)
            out.append(f"{w[:k]}- {w[k:]}")
        elif r < 0.05:
            out.append(w + " ")
        else:
            out.append(w)
    if rng.random() < 0.15:
        i = rng.randint(0, len(out))
        out.insert(i, rng.choice(["{}", "- {} -", "Page {}", "{} |"]).format(rng.randint(1, 400)))
    return " ".join(out)


def noise(units, lang, rng):
    """Extraction noise: hyphenation, double spaces, page numbers."""
    return [replace(u, text=_noisy(u.text, lang, rng)) for u in units]


AUGMENTATIONS = {"asr": asr, "noise": noise, "drop_headings": drop_headings}
WEIGHTS = {"asr": 0.4, "noise": 0.4, "drop_headings": 0.2}


def pick(rng, prob):
    if rng.random() >= prob:
        return "none"
    return rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
