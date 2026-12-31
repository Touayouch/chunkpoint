# Compare versions 1 and 2, one per GPU: threshold on the validation sets, then every test set.
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

MODELS = {"v1": "cutpoint-train-small-4096", "v2": "chunkpoint-train-small-v2"}
THRESHOLDS = ["0.5", "0.6", "0.7", "0.8", "0.85", "0.9", "0.95"]
CODE = Path("/tmp/code")
OUT = Path("/kaggle/working")
SETS = Path("/tmp/eval-sets")

for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)
inputs = Path("/kaggle/input")
data = next(inputs.rglob("cutpoint-data/test")).parent
mix = next(inputs.rglob("chunkpoint-mix/val_markdown")).parent
shutil.copytree(next(inputs.rglob("eval-sets/news")).parent, SETS, dirs_exist_ok=True)
speech = ["-m", "eval.sets", "--sets", "speech", "speech_raw", "--langs", "en", "--out", str(SETS)]
subprocess.run([sys.executable, *speech], cwd=CODE, check=True)


def run_all(jobs):
    """Run one command per model, each on its own GPU."""
    running = []
    for gpu, (name, args) in enumerate(jobs.items()):
        config = next(p for p in inputs.rglob("run/model/config.json") if MODELS[name] in str(p))
        base = [sys.executable, "-m", *args, "--model", str(config.parent)]
        base += ["--window", "4096", "--stride", "2048"]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        running.append(subprocess.Popen(base, cwd=CODE, env=env))
    if any([p.wait() for p in running]):
        raise SystemExit("a run failed")


def best(path):
    """Threshold with the best mean F1, the two validation sets weighted the same."""
    scores = defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines():
        r = json.loads(line)
        scores[r["method"]][r["set"]].append(r["any_f1"])
    mean = {m: sum(sum(v) / len(v) for v in s.values()) / len(s) for m, s in scores.items()}
    print(path.name, {m: round(x, 4) for m, x in mean.items()}, flush=True)
    return max(mean, key=mean.get)


methods = [f"chunkpoint@{t}" for t in THRESHOLDS]
val = ["eval.benchmark", "--data", str(mix), "--sets", "val", "val_markdown", "--per-lang", "150"]
run_all({m: [*val, "--methods", *methods, "--out", str(OUT / f"{m}_val.jsonl")] for m in MODELS})
chosen = {m: best(OUT / f"{m}_val.jsonl") for m in MODELS}
print(chosen, flush=True)
test = ["eval.benchmark", "--data", str(data), "--sets-dir", str(SETS)]
run_all({m: [*test, "--methods", chosen[m], "--out", str(OUT / f"{m}_test.jsonl")] for m in MODELS})
rag = ["eval.rag", "--data", str(data)]
run_all({m: [*rag, "--methods", chosen[m], "--out", str(OUT / f"{m}_rag.jsonl")] for m in MODELS})
