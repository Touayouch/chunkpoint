"""Score segmentation methods on the test split and the out-of-domain sets.

    python -m eval.benchmark --methods chunkpoint@0.8 sat-12l@0.2 chonky \
        --model outputs/small/model --data outputs/full/chunkpoint-data --sets-dir outputs/eval-sets

Cuts are mapped to mmBERT tokens. Metrics: break F1 with a +/-3 token tolerance on any
break, recall per gold level, F1 per level (methods with levels), Pk and WindowDiff.
One JSON line per method, set and language is appended to --out. Lines already in --out
are skipped, so an interrupted run can be resumed with the same command.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from data.labels import token_labels
from eval import methods
from eval.segeval import pk_wd
from train.metrics import match

LANGS = ["en", "fr", "de", "es", "it", "pt", "nl", "ar", "zh", "ja"]
SETS = ["test", "news", "transcript", "legal", "markdown", "speech", "speech_raw"]


def load_set(name, data, sets_dir, per_lang):
    rows = defaultdict(list)
    root = Path(data) if name in ("val", "val_markdown", "test") else Path(sets_dir)
    paths = sorted(Path(root, name).glob("*.parquet"))
    for path in paths:
        for r in pq.read_table(path, columns=["lang", "text", "cut_pos", "cut_level"]).to_pylist():
            if len(rows[r["lang"]]) < per_lang:
                rows[r["lang"]].append(r)
    return rows


class Scores:
    """Counts summed over sequences."""

    def __init__(self, tol=3):
        self.tol = tol
        self.c = defaultdict(int)

    def add(self, gold, pred, n):
        """gold and pred map token index -> level."""
        g_any, p_any = sorted(gold), sorted(pred)
        c = self.c
        c["tp"] += match(g_any, p_any, self.tol)
        c["pred"] += len(p_any)
        c["gold"] += len(g_any)
        for level, name in ((1, "para"), (2, "section")):
            g = sorted(i for i, x in gold.items() if x == level)
            p = sorted(i for i, x in pred.items() if x == level)
            c[f"{name}_gold"] += len(g)
            c[f"{name}_found"] += match(g, p_any, self.tol)
            c[f"{name}_tp"] += match(g, p, self.tol)
            c[f"{name}_pred"] += len(p)
        pk, wd, m = pk_wd(g_any, p_any, n)
        c["pk"] += pk
        c["wd"] += wd
        c["cmp"] += m

    def result(self):
        c = self.c

        def f1(tp, n_pred, n_gold):
            p = tp / n_pred if n_pred else 0.0
            r = tp / n_gold if n_gold else 0.0
            return p, r, (2 * p * r / (p + r) if p + r else 0.0)

        p, r, f = f1(c["tp"], c["pred"], c["gold"])
        out = {"any_p": p, "any_r": r, "any_f1": f}
        for name in ("para", "section"):
            out[f"{name}_recall"] = (
                c[f"{name}_found"] / c[f"{name}_gold"] if c[f"{name}_gold"] else 0
            )
            out[f"{name}_f1"] = f1(c[f"{name}_tp"], c[f"{name}_pred"], c[f"{name}_gold"])[2]
        out["pk"] = c["pk"] / c["cmp"] if c["cmp"] else 0.0
        out["wd"] = c["wd"] / c["cmp"] if c["cmp"] else 0.0
        return {k: round(v, 4) for k, v in out.items()}


def token_cuts(offsets, cuts):
    """Map (char_pos, level) cuts to {token_index: level}."""
    labels = token_labels(offsets, [c for c, _ in cuts], [lvl for _, lvl in cuts])
    return {i: x for i, x in enumerate(labels) if x > 0}


def clean(cuts, size):
    best = {}
    for pos, level in cuts:
        if 0 < pos < size:
            best[pos] = max(level, best.get(pos, 0))
    return sorted(best.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--model", help="chunkpoint model directory")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--data", default="outputs/full/chunkpoint-data")
    ap.add_argument("--sets-dir", default="outputs/eval-sets")
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--per-lang", type=int, default=300)
    ap.add_argument("--out", default="outputs/benchmark.jsonl")
    args = ap.parse_args()

    done = set()
    if Path(args.out).exists():
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["method"], r["set"], r["lang"]))

    tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
    data = {s: load_set(s, args.data, args.sets_dir, args.per_lang) for s in args.sets}
    for name in args.methods:
        todo = [(s, lang) for s in args.sets for lang in LANGS if data[s][lang]]
        todo = [x for x in todo if (name, *x) not in done]
        if not todo:
            continue
        run = methods.build(name, args.model, args.window, args.stride)
        for s, lang in todo:
            scores, t0, n_tok = Scores(), time.time(), 0
            for r in data[s][lang]:
                offsets = tok(r["text"], add_special_tokens=False, return_offsets_mapping=True)[
                    "offset_mapping"
                ]
                gold = token_cuts(offsets, list(zip(r["cut_pos"], r["cut_level"], strict=True)))
                pred = token_cuts(offsets, clean(run(r["text"]), len(r["text"])))
                scores.add(gold, pred, len(offsets))
                n_tok += len(offsets)
            row = {
                "method": name,
                "set": s,
                "lang": lang,
                "n": len(data[s][lang]),
                "tokens": n_tok,
                **scores.result(),
                "seconds": round(time.time() - t0, 3),
            }
            print(json.dumps(row), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
