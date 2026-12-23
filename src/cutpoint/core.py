"""Turn token break probabilities into chunk boundaries."""

import numpy as np


def window_starts(n, size, stride):
    """Start offsets of windows of `size` tokens that cover n tokens."""
    if n <= size:
        return [0]
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] + size < n:
        starts.append(n - size)
    return starts


def merge_windows(n, starts, window_probs):
    """Per-token class probabilities from overlapping windows.

    Each token keeps the prediction of the window where its break probability is highest.
    """
    probs = np.zeros((n, 3), dtype=np.float32)
    probs[:, 0] = 1.0
    for start, p in zip(starts, window_probs, strict=True):
        part = probs[start : start + len(p)]
        better = 1 - p[:, 0] > 1 - part[:, 0]
        part[better] = p[better]
    return probs


def peaks(score, threshold, radius=3):
    """Token indices above threshold, keeping the best one within `radius` tokens."""
    taken = np.zeros(len(score), dtype=bool)
    out = []
    for i in np.argsort(-score, kind="stable"):
        if score[i] < threshold:
            break
        if not taken[max(0, i - radius) : i + radius + 1].any():
            out.append(int(i))
            taken[i] = True
    return sorted(out)


def _split_long(a, b, score, max_tokens, min_tokens, ok):
    """Cut [a, b) at its best points until every part has at most max_tokens."""
    todo, done = [(a, b)], []
    while todo:
        a, b = todo.pop()
        if b - a <= max_tokens:
            done.append((a, b))
            continue
        m = max(min_tokens, 1)
        lo, hi = a + m - 1, b - m - 1
        if lo > hi:
            lo, hi = a, b - 2
        cand = np.arange(lo, hi + 1)
        good = cand[ok[cand]]
        if len(good):
            cand = good
        i = int(cand[np.argmax(score[cand])])
        todo += [(i + 1, b), (a, i + 1)]
    return sorted(done)


def _merge_small(segs, score, max_tokens, min_tokens):
    """Join parts shorter than min_tokens to the neighbour across the weaker boundary."""
    segs = list(segs)
    stuck = set()
    while True:
        small = [k for k, (a, b) in enumerate(segs) if b - a < min_tokens and segs[k] not in stuck]
        if not small or len(segs) == 1:
            return segs
        k = min(small, key=lambda k: segs[k][1] - segs[k][0])
        options = []
        if k > 0:
            options.append((score[segs[k][0] - 1], k - 1))
        if k + 1 < len(segs):
            options.append((score[segs[k][1] - 1], k + 1))
        for _, j in sorted(options):
            lo, hi = min(j, k), max(j, k)
            if max_tokens is None or segs[hi][1] - segs[lo][0] <= max_tokens:
                segs[lo : hi + 1] = [(segs[lo][0], segs[hi][1])]
                break
        else:
            stuck.add(segs[k])


def plan(score, cuts, max_tokens=None, min_tokens=0, ok=None):
    """Token spans [a, b) of the chunks.

    score: break score after each token. cuts: token indices to cut after.
    ok: tokens after which a forced cut is acceptable (word ends).
    """
    n = len(score)
    if n == 0:
        return []
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if max_tokens is not None and min_tokens > max_tokens:
        raise ValueError("min_tokens must not exceed max_tokens")
    if ok is None:
        ok = np.ones(n, dtype=bool)
    bounds = [0, *sorted(c + 1 for c in cuts if 0 <= c < n - 1), n]
    segs = list(zip(bounds[:-1], bounds[1:], strict=True))
    if max_tokens is not None:
        segs = [s for a, b in segs for s in _split_long(a, b, score, max_tokens, min_tokens, ok)]
    if min_tokens > 0:
        segs = _merge_small(segs, score, max_tokens, min_tokens)
    return segs
