"""Per language and split statistics of a built dataset, as a markdown table.

python -m data.stats outputs/data
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    args = ap.parse_args()

    rows = defaultdict(lambda: {"n": 0, "tokens": 0, "p": 0, "s": 0, "aug": Counter()})
    for path in sorted(Path(args.root).glob("*/*.parquet")):
        split = path.parent.name
        cols = ["lang", "aug", "n_tokens", "cut_level"]
        for r in pq.read_table(path, columns=cols).to_pylist():
            st = rows[(r["lang"], split)]
            st["n"] += 1
            st["tokens"] += r["n_tokens"]
            st["p"] += r["cut_level"].count(1)
            st["s"] += r["cut_level"].count(2)
            st["aug"][r["aug"]] += 1

    print(
        "| lang | split | windows | tokens (M) | mean tokens | para cuts / 1k tok "
        "| section cuts / 1k tok | augmented |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for (lang, split), st in sorted(rows.items()):
        k = st["tokens"] / 1000
        aug = 1 - st["aug"]["none"] / st["n"]
        mean = st["tokens"] / st["n"]
        print(
            f"| {lang} | {split} | {st['n']} | {st['tokens'] / 1e6:.1f} | {mean:.0f}"
            f" | {st['p'] / k:.1f} | {st['s'] / k:.1f} | {aug:.0%} |"
        )


if __name__ == "__main__":
    main()
