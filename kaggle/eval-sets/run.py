# Build the out-of-domain evaluation sets on a CPU machine.
import shutil
import subprocess
import sys
from pathlib import Path

CODE = Path("/tmp/code")

for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)
cmd = [sys.executable, "-m", "eval.sets", "--out", "/kaggle/working/eval-sets", "--per-lang", "200"]
subprocess.run(cmd, cwd=CODE, check=True)
