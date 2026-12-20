"""Quick CPU probe of existing chunkers on Wikipedia paragraphs.

Each document is flattened (paragraphs joined by a space, or by nothing for zh/ja)
and every method is asked where to cut. Cuts are compared to the original paragraph
ends with a character tolerance. This is a rough first look, not the final benchmark.
"""

import argparse
import json
import re
import string
import time

from datasets import load_dataset

LANGS = ["en", "fr", "de", "es", "ar", "zh", "ja"]
NO_SPACE = {"zh", "ja"}
CHONKY = [
    "mirth/chonky_distilbert_base_uncased_1",
    "mirth/chonky_modernbert_base_1",
    "mirth/chonky_mmbert_small_multilingual_1",
    "mamei16/chonky_distilbert-base-multilingual-cased",
]
PUNCT = re.compile(f"[{re.escape(string.punctuation)}،。、，．！？「」『』（）：；]")


def load_docs(lang, n, max_chars):
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    docs = []
    for row in ds:
        paras = [p.strip() for p in row["text"].split("\n") if len(p.strip()) >= 20]
        kept, size = [], 0
        for p in paras:
            if size + len(p) > max_chars:
                break
            kept.append(p)
            size += len(p) + 1
        if len(kept) >= 4:
            docs.append(kept)
        if len(docs) == n:
            break
    return docs


def to_asr(paras):
    return [re.sub(r"\s+", " ", PUNCT.sub(" ", p.lower())).strip() for p in paras]


def flatten(paras, sep=" "):
    text = sep.join(paras)
    cuts, pos = [], 0
    for p in paras[:-1]:
        pos += len(p)
        cuts.append(pos)
        pos += len(sep)
    return text, cuts


def chunks_to_cuts(text, chunks):
    cuts, start = [], 0
    for c in chunks[:-1]:
        c = c.strip()
        if not c:
            continue
        i = text.find(c, start)
        if i < 0:
            continue
        start = i + len(c)
        cuts.append(start)
    return cuts


def score(gold, pred, tol):
    pred = sorted(set(pred))
    used, tp = set(), 0
    for g in gold:
        best = None
        for j, p in enumerate(pred):
            if j in used or abs(p - g) > tol:
                continue
            if best is None or abs(p - g) < abs(pred[best] - g):
                best = j
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(pred), len(gold)


def chonky_method(name):
    from transformers import pipeline

    pipe = pipeline("token-classification", model=name, aggregation_strategy="simple", device=-1)
    stride = 128 if pipe.tokenizer.model_max_length <= 512 else None

    def run(text):
        out = pipe(text, stride=stride) if stride else pipe(text)
        return [e["end"] for e in out if e["entity_group"] == "separator"]

    return run


def sat_method(name, threshold):
    from wtpsplit import SaT

    sat = SaT(name)

    def run(text):
        paras = sat.split(text, do_paragraph_segmentation=True, paragraph_threshold=threshold)
        return chunks_to_cuts(text, ["".join(p) for p in paras])

    return run


def recursive_method(size):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=0)
    return lambda text: chunks_to_cuts(text, splitter.split_text(text))


def semantic_method():
    from chonkie import SemanticChunker

    chunker = SemanticChunker(chunk_size=256)
    return lambda text: chunks_to_cuts(text, [c.text for c in chunker.chunk(text)])


def build_methods():
    methods = {name.split("/")[-1]: (lambda n=name: chonky_method(n)) for name in CHONKY}
    # the default paragraph threshold (0.5) almost never fires on flattened text
    for model in ("sat-3l", "sat-12l"):
        for th in (0.3, 0.2, 0.1):
            methods[f"{model}@{th}"] = lambda m=model, t=th: sat_method(m, t)
    methods["recursive-500"] = lambda: recursive_method(500)
    methods["chonkie-semantic"] = semantic_method
    return methods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=30)
    ap.add_argument("--max-chars", type=int, default=2500)
    ap.add_argument("--tol", type=int, default=5)
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--out", default="outputs/probe_competitors.jsonl")
    args = ap.parse_args()

    sets = {}
    for lang in args.langs:
        docs = load_docs(lang, args.docs, args.max_chars)
        sets[lang] = docs
        if lang in ("en", "fr"):
            sets[f"{lang}-asr"] = [to_asr(d) for d in docs]

    methods = build_methods()
    names = args.methods or list(methods)
    results = []
    for name in names:
        run = methods[name]()
        for key, docs in sets.items():
            # a space between paragraphs would leak the answer in scripts without spaces
            sep = "" if key in NO_SPACE else " "
            tp = n_pred = n_gold = chars = 0
            t0 = time.perf_counter()
            for paras in docs:
                text, gold = flatten(paras, sep)
                a, b, c = score(gold, run(text), args.tol)
                tp, n_pred, n_gold, chars = tp + a, n_pred + b, n_gold + c, chars + len(text)
            elapsed = time.perf_counter() - t0
            p = tp / n_pred if n_pred else 0.0
            r = tp / n_gold if n_gold else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            row = {
                "method": name,
                "set": key,
                "p": round(p, 3),
                "r": round(r, 3),
                "f1": round(f1, 3),
                "ms_per_1k_chars": round(1000 * elapsed / chars * 1000, 1),
            }
            results.append(row)
            print(json.dumps(row), flush=True)

    with open(args.out, "a") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
