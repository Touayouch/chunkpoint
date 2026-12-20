from bisect import bisect_left

IGNORE = -100


def token_labels(offsets, cut_pos, cut_level):
    """Map character cuts to token labels.

    The label goes on the last token that starts before the cut. Special tokens
    (empty offsets) get IGNORE.
    """
    labels = [IGNORE if start == end else 0 for start, end in offsets]
    idx = [i for i, (start, end) in enumerate(offsets) if start != end]
    starts = [offsets[i][0] for i in idx]
    for pos, level in zip(cut_pos, cut_level, strict=True):
        j = bisect_left(starts, pos) - 1
        if j >= 0:
            labels[idx[j]] = max(labels[idx[j]], level)
    return labels
