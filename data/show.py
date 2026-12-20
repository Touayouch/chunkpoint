"""Print windows with their cuts marked, for manual checks.

    python -m data.show outputs/data --lang fr --n 5

Paragraph cuts are shown as ' ¶ ' and section cuts as ' §§ '.
"""

import argparse
import random
from pathlib import Path

import pyarrow.parquet as pq

MARKS = {1: " ¶ ", 2: " §§ "}


def mark(text, cut_pos, cut_level):
    out, last = [], 0
    for pos, level in zip(cut_pos, cut_level, strict=True):
        out += [text[last:pos], MARKS[level]]
        last = pos
    out.append(text[last:])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--aug")
    ap.add_argument("--chars", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for path in sorted(Path(args.root, args.split).glob(f"{args.lang}-*.parquet")):
        rows += pq.read_table(path).to_pylist()
    if args.aug:
        rows = [r for r in rows if r["aug"] == args.aug]
    for r in random.Random(args.seed).sample(rows, min(args.n, len(rows))):
        print(f"=== {r['id']} aug={r['aug']} tokens={r['n_tokens']} cuts={len(r['cut_pos'])}")
        print(mark(r["text"], r["cut_pos"], r["cut_level"])[: args.chars])
        print()


if __name__ == "__main__":
    main()
