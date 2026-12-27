"""The browser demo must cut like the library."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from chunkpoint import Splitter

CORE = Path(__file__).parent.parent / "space" / "core.js"
WORDS = [
    "cat",
    "l'eau",
    "\u65e5\u672c\u8a9e",
    "\u00e9t\u00e9",
    "\U0001f600",
    "3.5",
    "\u0633\u0644\u0627\u0645",
]
SCRIPT = """
import fs from "fs";
const source = fs.readFileSync(process.argv[1], "utf8");
const core = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
const out = cases.map((c) => {
  const ends = core.tokenEnds(c.text, c.tokens);
  return core.buildChunks(c.text, ends, c.probs, c.options);
});
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_same_chunks_as_library():
    rng = np.random.default_rng(0)
    splitter = Splitter.__new__(Splitter)
    splitter.threshold = 0.8
    cases, expected = [], []
    for _ in range(300):
        text, tokens, offsets = "", [], []
        for w in rng.choice(WORDS, rng.integers(1, 120)):
            space = " " if text and rng.random() < 0.7 else ""
            cut = int(rng.integers(1, len(w) + 1))
            for piece in filter(None, [space + w[:cut], w[cut:]]):
                offsets.append((len(text), len(text) + len(piece)))
                tokens.append(piece.replace(" ", "\u2581"))
                text += piece
        tokens[0] = "\u2581" + tokens[0]
        probs = rng.dirichlet([0.5, 0.3, 0.3], len(tokens)).astype(np.float32)
        max_tokens = int(rng.integers(1, 80))
        min_tokens = int(rng.integers(0, max_tokens + 1))
        level = str(rng.choice(["paragraph", "section"]))
        chunks = splitter._chunks(text, offsets, probs, max_tokens, min_tokens, level)
        expected.append([{"text": c.text, "tokens": c.tokens} for c in chunks])
        options = {"maxTokens": max_tokens, "minTokens": min_tokens, "level": level}
        probs = probs.ravel().tolist()
        cases.append({"text": text, "tokens": tokens, "probs": probs, "options": options})
    run = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT, str(CORE)],
        input=json.dumps(cases), capture_output=True, text=True, check=True, encoding="utf-8",
    )  # fmt: skip
    assert json.loads(run.stdout) == expected
