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

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)
for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)
inputs = Path("/kaggle/input")
data = next(inputs.rglob("cutpoint-data/test")).parent
src = next(p for p in inputs.rglob("run/model/config.json") if MODEL_KERNEL in str(p)).parent
model = OUT / "cutpoint-small"
shutil.copytree(src, model, dirs_exist_ok=True)
config = json.loads((model / "config.json").read_text())
config["cutpoint"] = {"threshold": THRESHOLD, "window": 4096}
(model / "config.json").write_text(json.dumps(config, indent=2))
print(data, model, os.cpu_count(), flush=True)

env = {**os.environ, "PYTHONPATH": f"{CODE / 'src'}:{CODE}"}


def run(*args):
    subprocess.run([sys.executable, *args], cwd=CODE, env=env, check=True)


export = "import sys; from cutpoint.backends import export_onnx; export_onnx(sys.argv[1])"
run("-c", export, str(model))
methods = [f"{m}@{THRESHOLD}" for m in ("int8", "onnx", "lib")]
for window in (4096, 1024):
    run(
        "-m", "eval.benchmark", "--methods", *methods, "--model", str(model),
        "--window", str(window), "--stride", str(window // 2), "--data", str(data),
        "--sets", "test", "--per-lang", PER_LANG, "--out", str(OUT / f"onnx_{window}.jsonl"),
    )  # fmt: skip
