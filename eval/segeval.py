"""Pk and WindowDiff on token positions.

A boundary at index i means a break right after token i. Errors and comparisons are
returned as counts, so results can be summed over many sequences.
"""


def _prefix(bounds, n):
    marks = [0] * n
    for b in bounds:
        if 0 <= b < n:
            marks[b] = 1
    out = [0]
    for m in marks:
        out.append(out[-1] + m)
    return out


def half_mean_segment(gold, n):
    """The usual window size: half the mean reference segment length."""
    return max(2, round(n / (len(set(gold)) + 1) / 2))


def pk_wd(gold, pred, n, k=None):
    """Return (pk_errors, wd_errors, comparisons) for one sequence."""
    k = k or half_mean_segment(gold, n)
    if n <= k:
        return 0, 0, 0
    g, p = _prefix(gold, n), _prefix(pred, n)
    pk = wd = 0
    for i in range(n - k):
        dg = g[i + k] - g[i]
        dp = p[i + k] - p[i]
        pk += (dg > 0) != (dp > 0)
        wd += dg != dp
    return pk, wd, n - k
