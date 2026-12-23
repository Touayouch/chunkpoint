# Phase 2 on the Kaggle GPUs: start from the phase 1 model (cutpoint-train-small output).
import shutil
import subprocess
import sys
from pathlib import Path

import torch

CONFIG = "train/configs/small-4096.yaml"
OVERRIDES = ["time_limit=660"]  # leave time to save before the 12 h limit
CODE = Path("/tmp/code")

for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)
data = next(Path("/kaggle/input").rglob("cutpoint-data/train")).parent
init = next(Path("/kaggle/input").rglob("run/model/config.json")).parent

subprocess.run(["nvidia-smi", "-L"], check=False)
subprocess.run(
    [
        sys.executable,
        "-c",
        "import torch, transformers, accelerate as a; "
        "print(torch.__version__, transformers.__version__, a.__version__)",
    ],
    check=True,
)

gpus = torch.cuda.device_count()
launch = ["accelerate", "launch", "--num_processes", str(gpus), "--mixed_precision", "fp16"]
if gpus > 1:
    launch.append("--multi_gpu")
sets = [f"data={data}", f"model={init}", "output_dir=/kaggle/working/run", *OVERRIDES]
cmd = [*launch, "-m", "train.train", CONFIG, *[x for s in sets for x in ("--set", s)]]
subprocess.run(cmd, cwd=CODE, check=True)
