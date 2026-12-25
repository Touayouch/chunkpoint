"""Choose thresholds on the validation split.

    python -m eval.tune --model outputs/small/model

Runs eval.benchmark on val for every candidate threshold, then prints the best method
of each family by mean break F1, on one line, for eval/run_all.sh.
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict

CANDIDATES = {
    "chunkpoint": [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95],
    "sat-12l": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    "fine-chunker": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--window", default="1024")
    ap.add_argument("--stride", default="512")
    ap.add_argument("--data", default="outputs/full/chunkpoint-data")
    ap.add_argument("--per-lang", default="100")
    ap.add_argument("--out", default="outputs/tune_val.jsonl")
    args = ap.parse_args()

    names = [f"{fam}@{t}" for fam, ts in CANDIDATES.items() for t in ts]
    cmd = [sys.executable, "-m", "eval.benchmark", "--sets", "val", "--methods", *names]
    cmd += ["--model", args.model, "--window", args.window, "--stride", args.stride]
    cmd += ["--data", args.data, "--per-lang", args.per_lang, "--out", args.out]
    subprocess.run(cmd, check=True, stdout=sys.stderr)

    f1 = defaultdict(list)
    for line in open(args.out):
        r = json.loads(line)
        f1[r["method"]].append(r["any_f1"])
    best = []
    for fam in CANDIDATES:
        scores = {m: sum(v) / len(v) for m, v in f1.items() if m.startswith(fam + "@")}
        for m, v in sorted(scores.items()):
            print(f"{m} {v:.4f}", file=sys.stderr)
        best.append(max(scores, key=scores.get))
    print(" ".join(best))


if __name__ == "__main__":
    main()
