# Build the dataset on a Kaggle CPU session, one process per language.
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

LANGS = ["en", "fr", "de", "es", "it", "pt", "nl", "ar", "zh", "ja"]
EXTRA = []  # extra arguments for data.build, e.g. ["--train", "300"]
OUT = "/kaggle/working/cutpoint-data"
TIMEOUT = 3.5 * 3600  # per language, 3 rounds must fit in a 12 h session
CODE = Path("/tmp/code")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasketch"], check=True)

for f in Path("/kaggle/input").rglob("*--*"):
    dest = CODE / f.name.replace("--", "/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(f, dest)


def run(lang):
    log = open(f"/kaggle/working/build-{lang}.log", "w")
    cmd = [sys.executable, "-m", "data.build", "--langs", lang, "--out", OUT, *EXTRA]
    try:
        res = subprocess.run(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return lang, "timeout"
    return lang, res.returncode


with Pool(4) as pool:
    for lang, code in pool.imap_unordered(run, LANGS):
        print(lang, "exit", code, flush=True)

subprocess.run([sys.executable, "-m", "data.stats", OUT], cwd=CODE, check=False)
