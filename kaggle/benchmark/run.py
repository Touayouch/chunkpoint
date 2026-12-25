# Run eval/run_all.sh on a Kaggle GPU: thresholds on val, benchmark, RAG, CPU speed, report.
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODEL_KERNEL = "cutpoint-train-small-4096"
WINDOW, STRIDE = "4096", "2048"
CODE = Path("/tmp/code")
OUT = Path("/kaggle/working")

pkgs = ["wtpsplit", "chonkie[semantic]", "langchain-text-splitters", "fine-chunker"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)
inputs = Path("/kaggle/input")
data = next(inputs.rglob("cutpoint-data/test")).parent
sets = next(inputs.rglob("eval-sets/news")).parent
model = next(p for p in inputs.rglob("run/model/config.json") if MODEL_KERNEL in str(p)).parent
print(data, sets, model, flush=True)
for f in inputs.rglob("*.jsonl"):
    if "cutpoint-benchmark" in str(f):
        # the first runs used the old project name
        lines = f.read_text().replace('"cutpoint@', '"chunkpoint@')
        (OUT / f.name).write_text(lines)
        print("resume from", f, flush=True)

env = {**os.environ, "WINDOW": WINDOW, "STRIDE": STRIDE}
cmd = ["bash", "eval/run_all.sh", str(model), str(data), str(sets), str(OUT)]
subprocess.run(cmd, cwd=CODE, env=env, check=True)
report = [sys.executable, "-m", "eval.report", "--doc", "none"]
report += ["--bench", str(OUT / "benchmark.jsonl"), "--rag", str(OUT / "rag.jsonl")]
report += ["--cpu", str(OUT / "benchmark_cpu.jsonl")]
with open(OUT / "tables.md", "w") as f:
    subprocess.run(report, cwd=CODE, check=True, stdout=f)
