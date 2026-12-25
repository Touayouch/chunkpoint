"""The Splitter: text in, chunks out."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clean import clean as clean_text
from .core import merge_windows, peaks, plan, window_starts

MODELS = {"chunkpoint-small": "Hassan-touayouch/chunkpoint-small"}
LEVELS = ("paragraph", "section")


@dataclass(frozen=True)
class Chunk:
    text: str
    start: int
    end: int
    tokens: int


def resolve(model, backend="torch", revision=None):
    """Local directory of a model given by path, short name or Hugging Face repo id."""
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.model", "*.txt"]
    patterns += ["onnx/model_int8.onnx"] if backend == "onnx" else ["*.safetensors"]
    repo = MODELS.get(model, model)
    return Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))


def _is_cjk(c):
    return "\u3040" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff" or "\uff00" <= c <= "\uffef"


def word_ends(text, offsets):
    """For each token, whether a cut right after it falls between words."""
    out = np.ones(len(offsets), dtype=bool)
    for i, (_, e) in enumerate(offsets):
        if 0 < e < len(text):
            a, b = text[e - 1], text[e]
            out[i] = not (a.isalnum() and b.isalnum()) or _is_cjk(a) or _is_cjk(b)
    return out


class Splitter:
    """Split text into chunks at the breaks a chunkpoint model predicts.

    model: short name ("chunkpoint-small"), Hugging Face repo id or local directory.
    backend: "torch" or "onnx". threshold: break probability needed for a cut,
    read from the model config when not given. window and stride are in tokens.
    """

    def __init__(
        self,
        model="chunkpoint-small",
        backend="torch",
        threshold=None,
        window=None,
        stride=None,
        batch_size=8,
        device=None,
        revision=None,
    ):
        from transformers import AutoTokenizer

        if backend not in ("torch", "onnx"):
            raise ValueError(f"unknown backend: {backend!r}")
        path = resolve(model, backend, revision)
        config = json.loads((path / "config.json").read_text()).get("chunkpoint", {})
        self.threshold = config.get("threshold", 0.5) if threshold is None else threshold
        self.window = window or config.get("window", 4096)
        self.stride = stride or self.window // 2
        if self.window < 3 or not 0 < self.stride <= self.window - 2:
            raise ValueError("need window >= 3 and 0 < stride <= window - 2")
        self.batch_size = batch_size
        tok = AutoTokenizer.from_pretrained(path)
        self.encoder = tok.backend_tokenizer
        self.bos, self.eos = tok.bos_token_id, tok.eos_token_id
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.eos
        if backend == "onnx":
            from .backends import OnnxBackend

            self.run = OnnxBackend(path)
        else:
            from .backends import TorchBackend

            self.run = TorchBackend(path, device=device)

    def predict(self, texts):
        """Per text: token offsets and class probabilities (none, paragraph, section)."""
        encs = self.encoder.encode_batch(list(texts), add_special_tokens=False)
        size = self.window - 2
        jobs = []
        for t, enc in enumerate(encs):
            for s in window_starts(len(enc.ids), size, self.stride):
                ids = enc.ids[s : s + size]
                if ids:
                    jobs.append((t, s, [self.bos, *ids, self.eos]))
        jobs.sort(key=lambda j: len(j[2]))
        parts = [([], []) for _ in encs]
        for i in range(0, len(jobs), self.batch_size):
            batch = jobs[i : i + self.batch_size]
            for (t, s, _), p in zip(batch, self.run([j[2] for j in batch], self.pad), strict=True):
                parts[t][0].append(s)
                parts[t][1].append(p[1:-1])
        return [
            (enc.offsets, merge_windows(len(enc.ids), *part))
            for enc, part in zip(encs, parts, strict=True)
        ]

    def _chunks(self, text, offsets, probs, max_tokens, min_tokens, level):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        if not offsets:
            return []
        score = 1 - probs[:, 0]
        cuts = peaks(score, self.threshold)
        if level == "section":
            cuts = [i for i in cuts if probs[i, 2] > probs[i, 1]]
        spans = plan(score, cuts, max_tokens, min_tokens, word_ends(text, offsets))
        out, start = [], 0
        for k, (a, b) in enumerate(spans):
            end = len(text) if k == len(spans) - 1 else offsets[b - 1][1]
            piece = text[start:end]
            lead = len(piece) - len(piece.lstrip())
            body = piece.strip()
            if body:
                out.append(Chunk(body, start + lead, start + lead + len(body), b - a))
            start = end
        return out

    def chunks_batch(self, texts, max_tokens=512, min_tokens=64, level="paragraph", clean=None):
        """Chunk objects (text, start, end, tokens) for each text.

        start and end index the text after cleaning.
        """
        texts = [clean_text(t, clean) for t in texts]
        return [
            self._chunks(t, offsets, probs, max_tokens, min_tokens, level)
            for t, (offsets, probs) in zip(texts, self.predict(texts), strict=True)
        ]

    def chunks(self, text, max_tokens=512, min_tokens=64, level="paragraph", clean=None):
        return self.chunks_batch([text], max_tokens, min_tokens, level, clean)[0]

    def split_batch(self, texts, max_tokens=512, min_tokens=64, level="paragraph", clean=None):
        """Split several texts; returns one list of chunk strings per text."""
        found = self.chunks_batch(texts, max_tokens, min_tokens, level, clean)
        return [[c.text for c in cs] for cs in found]

    def split(self, text, max_tokens=512, min_tokens=64, level="paragraph", clean=None):
        """Split a text into chunk strings.

        max_tokens: longer parts are cut at their best inner break (None: no limit).
        min_tokens: shorter parts are joined to a neighbour. level: "paragraph" or
        "section". clean: None, "markdown" or "html".
        """
        return self.split_batch([text], max_tokens, min_tokens, level, clean)[0]
