"""Segmentation methods. Each builder returns a function text -> [(char_pos, level)].

Level is 1 (paragraph) or 2 (section). Methods without levels return 1.
"""

import re

from transformers import AutoTokenizer


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def chunks_to_cuts(text, chunks):
    """Character cuts at the end of each chunk but the last."""
    cuts, start = [], 0
    for c in chunks[:-1]:
        c = c.strip()
        i = text.find(c, start) if c else -1
        if i >= 0:
            start = i + len(c)
            cuts.append((start, 1))
    return cuts


def align_cuts(text, chunks):
    """Character cuts for chunks whose spacing may differ from the text.

    Chunks are matched by counting non-space characters.
    """
    pos, seen, cuts = 0, 0, []
    for c in chunks[:-1]:
        seen += sum(not ch.isspace() for ch in c)
        count = 0 if not cuts else cuts[-1][1]
        while pos < len(text) and count < seen:
            count += not text[pos].isspace()
            pos += 1
        cuts.append((pos, count))
    return [(p, 1) for p, _ in cuts if 0 < p < len(text)]


def window_starts(n, size, stride):
    """Start offsets of windows of `size` tokens that cover n tokens."""
    if n <= size:
        return [0]
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] + size < n:
        starts.append(n - size)
    return starts


_CHUNKPOINT = {}


def _chunkpoint_probs(path, window, stride):
    """A function text -> (offsets, P(break), class probs), cached per text.

    The cache lets several thresholds share one forward pass.
    """
    key = (path, window, stride)
    if key in _CHUNKPOINT:
        return _CHUNKPOINT[key]
    import torch
    from transformers import AutoModelForTokenClassification

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForTokenClassification.from_pretrained(path).eval().to(device())
    if device() == "cuda":
        model.half()
    cache = {}

    @torch.no_grad()
    def probs_of(text):
        if text in cache:
            return cache[text]
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        best = torch.zeros(len(ids))
        probs = torch.zeros(len(ids), 3)
        for start in window_starts(len(ids), window - 2, stride):
            chunk = [tok.bos_token_id, *ids[start : start + window - 2], tok.eos_token_id]
            x = torch.tensor([chunk], device=model.device)
            p = model(input_ids=x).logits[0, 1:-1].float().softmax(-1).cpu()
            end = start + len(p)
            better = 1 - p[:, 0] > best[start:end]
            best[start:end] = torch.where(better, 1 - p[:, 0], best[start:end])
            probs[start:end][better] = p[better]
        cache[text] = (offsets, best, probs)
        return cache[text]

    _CHUNKPOINT[key] = probs_of
    return probs_of


def chunkpoint(path, threshold=0.5, window=1024, stride=512):
    probs_of = _chunkpoint_probs(path, window, stride)

    def run(text):
        offsets, best, probs = probs_of(text)
        return [
            (offsets[i][1], 1 if probs[i, 1] >= probs[i, 2] else 2)
            for i in range(len(offsets))
            if best[i] > threshold
        ]

    return run


def chonky(name="mirth/chonky_mmbert_small_multilingual_1"):
    from transformers import pipeline

    pipe = pipeline(
        "token-classification", model=name, aggregation_strategy="simple", device=device()
    )
    return lambda text: [(e["end"], 1) for e in pipe(text) if e["entity_group"] == "separator"]


def sat(name, threshold):
    from wtpsplit import SaT

    model = SaT(name)
    if device() == "cuda":
        model.half().to("cuda")

    def run(text):
        paras = model.split(text, do_paragraph_segmentation=True, paragraph_threshold=threshold)
        return chunks_to_cuts(text, ["".join(p) for p in paras])

    return run


def fixed(size, tokenizer="jhu-clsp/mmBERT-small"):
    tok = AutoTokenizer.from_pretrained(tokenizer)

    def run(text):
        offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        return [(offsets[i][1], 1) for i in range(size - 1, len(offsets) - 1, size)]

    return run


def recursive(size):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=0)
    return lambda text: chunks_to_cuts(text, splitter.split_text(text))


def semantic(model="minishlab/potion-multilingual-128M", size=256):
    from chonkie import SemanticChunker

    # CJK sentence ends added, or zh and ja text is one long sentence
    delim = [". ", "! ", "? ", "\n", "。", "！", "？"]
    chunker = SemanticChunker(embedding_model=model, chunk_size=size, delim=delim)
    return lambda text: chunks_to_cuts(text, [c.text for c in chunker.chunk(text)])


def fine_chunker(threshold=0.5):
    from fine_chunker import Chunker

    # max_chunk_size=1 and max_depth=0 turn off its merging and re-splitting: raw model cuts
    chunker = Chunker.from_pretrained(
        device=device(),
        use_onnx=False,
        threshold_start=threshold,
        min_chunk_size=1,
        max_chunk_size=1,
        max_depth=0,
    )
    return lambda text: align_cuts(text, [c.content for c in chunker.chunk(text)])


def library(path, threshold, window, stride, backend="torch", file=None):
    """The chunkpoint library: cuts at break peaks, before any size limits."""
    from chunkpoint import Splitter
    from chunkpoint.backends import OnnxBackend
    from chunkpoint.core import peaks

    splitter = Splitter(path, backend=backend, threshold=threshold, window=window, stride=stride)
    if file:
        splitter.run = OnnxBackend(path, file=file)

    def run(text):
        offsets, probs = splitter.predict([text])[0]
        return [
            (offsets[i][1], 1 if probs[i, 1] >= probs[i, 2] else 2)
            for i in peaks(1 - probs[:, 0], threshold)
        ]

    return run


LIBRARY = {
    "lib": ("torch", None),
    "onnx": ("onnx", "model.onnx"),
    "int8": ("onnx", "model_int8.onnx"),
}


def build(name, model=None, window=1024, stride=512):
    """Build a method from its name, such as chunkpoint@0.8, sat-12l@0.2, fixed-128."""
    base, _, arg = name.partition("@")
    if base == "chunkpoint":
        return chunkpoint(model, float(arg or 0.5), window, stride)
    if base in LIBRARY:
        return library(model, float(arg or 0.5), window, stride, *LIBRARY[base])
    if base == "chonky":
        return chonky()
    if re.fullmatch(r"sat-\d+l", base):
        return sat(base, float(arg or 0.2))
    if base.startswith("fixed-"):
        return fixed(int(base.split("-")[1]))
    if base.startswith("recursive-"):
        return recursive(int(base.split("-")[1]))
    if base == "fine-chunker":
        return fine_chunker(float(arg or 0.5))
    if base == "semantic":
        return semantic()
    raise ValueError(f"unknown method {name}")
