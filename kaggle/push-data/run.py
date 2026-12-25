# Upload the built dataset to a private Hugging Face repo.
# Needs a Kaggle secret named HF_TOKEN attached to this notebook.
import os
import shutil
import subprocess
import sys
from pathlib import Path

from kaggle_secrets import UserSecretsClient

REPO = "Hassan-touayouch/chunkpoint-data"
CODE = Path("/tmp/code")

for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)
data = next(Path("/kaggle/input").rglob("cutpoint-data/train")).parent

env = {**os.environ, "HF_TOKEN": UserSecretsClient().get_secret("HF_TOKEN")}
subprocess.run(
    [sys.executable, "-m", "data.push_hub", str(data), REPO], cwd=CODE, env=env, check=True
)
