# Compare chunkpoint with Chonky and SaT on the validation split, on GPU.
import shutil
import subprocess
import sys
from pathlib import Path

METHODS = [
    "chunkpoint@0.5",
    "chunkpoint@0.6",
    "chunkpoint@0.7",
    "chunkpoint@0.8",
    "chonky",
    "sat-12l@0.1",
    "sat-12l@0.2",
]
PER_LANG = 200
CODE = Path("/tmp/code")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wtpsplit"], check=True)
for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)
data = next(Path("/kaggle/input").rglob("cutpoint-data/val")).parent
model = next(Path("/kaggle/input").rglob("run/model/config.json")).parent

cmd = [
    sys.executable,
    "-m",
    "eval.compare_val",
    "--data",
    str(data),
    "--model",
    str(model),
    "--per-lang",
    str(PER_LANG),
    "--methods",
    *METHODS,
    "--out",
    "/kaggle/working/compare_val.jsonl",
]
subprocess.run(cmd, cwd=CODE, check=True)
