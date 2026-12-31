# Build the second training mix (Markdown, transcripts, original windows). CPU only.
import shutil
import subprocess
import sys
from pathlib import Path

CODE = Path("/tmp/code")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasketch"], check=True)

for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)
base = next(Path("/kaggle/input").rglob("cutpoint-data/train")).parent
subprocess.run(
    [sys.executable, "-m", "data.extra", "--base", base, "--out", "/kaggle/working/chunkpoint-mix"],
    cwd=CODE,
    check=True,
)
