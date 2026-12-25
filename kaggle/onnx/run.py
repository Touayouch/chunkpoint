# Export the phase 2 model to ONNX (fp32 and int8), then compare F1 and CPU speed on test.
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODEL_KERNEL = "cutpoint-train-small-4096"
THRESHOLD = 0.8
PER_LANG = "30"
CODE = Path("/tmp/code")
OUT = Path("/kaggle/working")

pkgs = ["onnx", "onnxruntime"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)
inputs = Path("/kaggle/input")
data = next(inputs.rglob("cutpoint-data/test")).parent
src = next(p for p in inputs.rglob("run/model/config.json") if MODEL_KERNEL in str(p)).parent
model = OUT / "chunkpoint-small"
shutil.copytree(src, model, dirs_exist_ok=True)
config = json.loads((model / "config.json").read_text())
config["chunkpoint"] = {"threshold": THRESHOLD, "window": 4096}
(model / "config.json").write_text(json.dumps(config, indent=2))
flags = Path("/proc/cpuinfo").read_text().split("flags", 1)[1].split("\n", 1)[0].split()
simd = [f for f in flags if f == "avx2" or "avx512" in f or "vnni" in f]
print(data, model, os.cpu_count(), simd, flush=True)

env = {**os.environ, "PYTHONPATH": f"{CODE / 'src'}:{CODE}"}


def run(*args):
    subprocess.run([sys.executable, *args], cwd=CODE, env=env, check=True)


assert "/mlp/Wo/" in (CODE / "src/chunkpoint/backends.py").read_text(), "old code"
export = "import sys; from chunkpoint.backends import export_onnx; export_onnx(sys.argv[1])"
run("-c", export, str(model))
run(
    "-m", "eval.benchmark", "--methods", f"int8@{THRESHOLD}", f"lib@{THRESHOLD}",
    "--model", str(model), "--window", "4096", "--stride", "2048", "--data", str(data),
    "--sets", "test", "--per-lang", PER_LANG, "--out", str(OUT / "onnx_4096.jsonl"),
)  # fmt: skip
