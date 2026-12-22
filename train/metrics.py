"""Break detection metrics on token positions."""


def match(gold, pred, tol):
    """Greedy one-to-one matching of sorted positions within `tol`. Returns true positives."""
    tp, j = 0, 0
    for g in gold:
        while j < len(pred) and pred[j] < g - tol:
            j += 1
        if j < len(pred) and pred[j] <= g + tol:
            tp += 1
            j += 1
    return tp


def positions(labels, keep):
    return [i for i, x in enumerate(labels) if keep(x)]


class BreakScorer:
    """Accumulates F1 for any break, and per level, with a token tolerance."""

    LEVELS = {"any": lambda x: x > 0, "paragraph": lambda x: x == 1, "section": lambda x: x == 2}

    def __init__(self, tol=3):
        self.tol = tol
        self.counts = {k: [0, 0, 0] for k in self.LEVELS}  # tp, n_pred, n_gold

    def add(self, gold, pred):
        """gold and pred are label lists for one sequence (ignored positions removed)."""
        for name, keep in self.LEVELS.items():
            g, p = positions(gold, keep), positions(pred, keep)
            c = self.counts[name]
            c[0] += match(g, p, self.tol)
            c[1] += len(p)
            c[2] += len(g)

    def result(self):
        out = {}
        for name, (tp, n_pred, n_gold) in self.counts.items():
            p = tp / n_pred if n_pred else 0.0
            r = tp / n_gold if n_gold else 0.0
            out[f"{name}_p"], out[f"{name}_r"] = p, r
            out[f"{name}_f1"] = 2 * p * r / (p + r) if p + r else 0.0
        return out
