"""Compare break predictions of several methods on the validation split.

    python -m eval.compare_val --methods chonky sat-12l --per-lang 100
    python -m eval.compare_val --methods chunkpoint --model outputs/small-1024/model

Every method returns character cuts. Cuts are mapped to mmBERT tokens and scored with
the same +/-3 token F1 as training, on any break (competitors have a single level).
Results are appended to --out as JSON lines, one per method and language.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from data.labels import token_labels
from train.metrics import BreakScorer

LANGS = ["en", "fr", "de", "es", "it", "pt", "nl", "ar", "zh", "ja"]


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_rows(root, per_lang):
    rows = defaultdict(list)
    for path in sorted(Path(root, "val").glob("*.parquet")):
        for r in pq.read_table(path).to_pylist():
            if len(rows[r["lang"]]) < per_lang:
                rows[r["lang"]].append(r)
    return rows


def chonky(name="mirth/chonky_mmbert_small_multilingual_1"):
    from transformers import pipeline

    pipe = pipeline(
        "token-classification", model=name, aggregation_strategy="simple", device=device()
    )
    return lambda text: [e["end"] for e in pipe(text) if e["entity_group"] == "separator"]


def sat(name, threshold):
    from wtpsplit import SaT

    model = SaT(name)
    if device() == "cuda":
        model.half().to("cuda")

    def run(text):
        cuts, pos = [], 0
        for para in model.split(
            text, do_paragraph_segmentation=True, paragraph_threshold=threshold
        ):
            chunk = "".join(para).strip()
            i = text.find(chunk, pos)
            if chunk and i >= 0:
                pos = i + len(chunk)
                cuts.append(pos)
        return cuts[:-1]

    return run


def window_starts(n, size, stride):
    """Start offsets of windows of `size` tokens that cover n tokens."""
    if n <= size:
        return [0]
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] + size < n:
        starts.append(n - size)
    return starts


def chunkpoint(path, window, stride, threshold=0.5):
    import torch
    from transformers import AutoModelForTokenClassification

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForTokenClassification.from_pretrained(path).eval().to(device())

    @torch.no_grad()
    def run(text):
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        probs = torch.zeros(len(ids))
        for start in window_starts(len(ids), window - 2, stride):
            chunk = [tok.bos_token_id, *ids[start : start + window - 2], tok.eos_token_id]
            x = torch.tensor([chunk], device=model.device)
            p = 1 - model(input_ids=x).logits[0, 1:-1].float().softmax(-1)[:, 0].cpu()
            end = start + len(p)
            probs[start:end] = torch.maximum(probs[start:end], p)
        return [offsets[i][1] for i in range(len(ids)) if probs[i] > threshold]

    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/full/chunkpoint-data")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--model", help="chunkpoint model directory")
    ap.add_argument("--per-lang", type=int, default=100)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--out", default="outputs/compare_val.jsonl")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
    rows = load_rows(args.data, args.per_lang)
    builders = {
        "chonky": chonky,
        "sat-12l@0.1": lambda: sat("sat-12l", 0.1),
        "sat-12l@0.2": lambda: sat("sat-12l", 0.2),
        "chunkpoint": lambda: chunkpoint(args.model, args.window, args.stride),
    }
    for name in args.methods:
        if name.startswith("chunkpoint@"):
            th = float(name.split("@")[1])
            run = chunkpoint(args.model, args.window, args.stride, th)
        else:
            run = builders[name]()
        for lang in LANGS:
            scorer, t0 = BreakScorer(tol=3), time.time()
            for r in rows[lang]:
                offsets = tok(r["text"], add_special_tokens=False, return_offsets_mapping=True)[
                    "offset_mapping"
                ]
                gold = token_labels(offsets, r["cut_pos"], [1] * len(r["cut_pos"]))
                cuts = sorted(c for c in set(run(r["text"])) if 0 < c < len(r["text"]))
                scorer.add(gold, token_labels(offsets, cuts, [1] * len(cuts)))
            res = {k: round(v, 4) for k, v in scorer.result().items() if k.startswith("any")}
            row = {
                "method": name,
                "lang": lang,
                "n": len(rows[lang]),
                **res,
                "seconds": round(time.time() - t0),
            }
            print(json.dumps(row), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
