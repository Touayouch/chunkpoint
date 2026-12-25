"""End-to-end retrieval test of chunking methods on XQuAD.

    python -m eval.rag --methods fixed-256 chunkpoint@0.8 sat-12l@0.2 --model outputs/small/model

XQuAD keeps the 48 SQuAD articles in order, five paragraphs each, in the same order in
every language. Each article becomes one document, with paragraphs joined like in the
training data (no line breaks). A method gives break positions; breaks are packed
greedily into chunks of at most --max-tokens mmBERT tokens, so every method is compared
at the same size limit. Windows of the chunkpoint test split are added as distractors and
chunked by the same method. All chunks are embedded with multilingual-e5-small. A question
counts as found when one of the top k chunks contains the whole answer.
"""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

from data.labels import token_labels
from data.segment import NO_SPACE_LANGS
from eval import methods
from eval.benchmark import load_set

XQUAD = ("google/xquad", "51adfef1c1287aab1d2d91b5bead9bcfb9c68583")
LANGS = ["en", "de", "es", "ar", "zh"]
PER_DOC = 5
KS = (1, 5, 10)


def load_xquad(lang):
    """Return (documents, paragraph cuts, questions).

    A question is (text, doc index, answer start, answer end).
    """
    path = hf_hub_download(
        XQUAD[0],
        f"xquad.{lang}/validation-00000-of-00001.parquet",
        repo_type="dataset",
        revision=XQUAD[1],
    )
    rows = pq.read_table(path).to_pylist()
    paras = list(dict.fromkeys(r["context"] for r in rows))
    sep = "" if lang in NO_SPACE_LANGS else " "
    docs, gold, where = [], [], {}
    for i in range(0, len(paras), PER_DOC):
        text, cuts = "", []
        for p in paras[i : i + PER_DOC]:
            if text:
                cuts.append((len(text), 1))
                text += sep
            where[p] = (len(docs), len(text))
            text += p
        docs.append(text)
        gold.append(cuts)
    questions = []
    for r in rows:
        d, off = where[r["context"]]
        start = off + r["answers"]["answer_start"][0]
        questions.append((r["question"], d, start, start + len(r["answers"]["text"][0])))
    return docs, gold, questions


def pack(text, cuts, offsets, max_tokens):
    """Group the segments between cuts into chunks of at most max_tokens tokens.

    Returns (start, end) character spans. A segment longer than the limit is split
    every max_tokens tokens.
    """
    ends = sorted({c for c, _ in cuts if 0 < c < len(text)})
    labels = token_labels(offsets, ends, [1] * len(ends))
    bounds = [i for i, x in enumerate(labels) if x > 0]
    segments, start = [], 0
    for b in [*bounds, len(offsets) - 1]:
        if b >= start:
            segments.append((start, b))
            start = b + 1
    chunks, cur = [], None
    for a, b in segments:
        while b - a + 1 > max_tokens:
            if cur:
                chunks.append(cur)
                cur = None
            chunks.append((a, a + max_tokens - 1))
            a += max_tokens
        if cur and b - cur[0] + 1 > max_tokens:
            chunks.append(cur)
            cur = None
        cur = (cur[0], b) if cur else (a, b)
    if cur:
        chunks.append(cur)
    return [(offsets[a][0], offsets[b][1]) for a, b in chunks]


class Embedder:
    def __init__(self, name="intfloat/multilingual-e5-small"):
        import torch

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval().to(self.dev)
        if self.dev == "cuda":
            self.model.half()

    def __call__(self, texts, prefix, batch=64):
        torch, out = self.torch, []
        for i in range(0, len(texts), batch):
            enc = self.tok(
                [prefix + t for t in texts[i : i + batch]],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.dev)
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu())
        return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--model", help="chunkpoint model directory")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--data", default="outputs/full/chunkpoint-data")
    ap.add_argument("--distractors", type=int, default=300, help="test windows per language")
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--out", default="outputs/rag.jsonl")
    args = ap.parse_args()

    done = set()
    if Path(args.out).exists():
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["method"], r["lang"], r["max_tokens"]))

    tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
    emb = Embedder()
    sizes = args.max_tokens
    data = {lang: load_xquad(lang) for lang in args.langs}
    noise = load_set("test", args.data, None, args.distractors)
    query_vecs = {lang: emb([q for q, *_ in data[lang][2]], "query: ") for lang in args.langs}

    for name in args.methods:
        todo = [lang for lang in args.langs if any((name, lang, m) not in done for m in sizes)]
        if not todo:
            continue
        run = None if name == "gold" else methods.build(name, args.model, args.window, args.stride)
        for lang in todo:
            docs, gold, questions = data[lang]
            texts_in = docs + [r["text"] for r in noise[lang]]
            gold_in = gold + [
                list(zip(r["cut_pos"], r["cut_level"], strict=True)) for r in noise[lang]
            ]
            enc = [
                tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                for t in texts_in
            ]
            cuts = [g if run is None else run(t) for t, g in zip(texts_in, gold_in, strict=True)]
            for max_tokens in sizes:
                if (name, lang, max_tokens) in done:
                    continue
                spans, texts = [], []
                for d, text in enumerate(texts_in):
                    for a, b in pack(text, cuts[d], enc[d], max_tokens):
                        spans.append((d, a, b))
                        texts.append(text[a:b])
                vecs = emb(texts, "passage: ")
                top = (query_vecs[lang] @ vecs.T).topk(10, dim=-1).indices.tolist()
                hits = dict.fromkeys(KS, 0)
                for (_, d, s, e), ranked in zip(questions, top, strict=True):
                    ok = [
                        spans[i][0] == d and spans[i][1] <= s and e <= spans[i][2] for i in ranked
                    ]
                    for k in KS:
                        hits[k] += any(ok[:k])
                n_tok = [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]
                row = {
                    "method": name,
                    "lang": lang,
                    "max_tokens": max_tokens,
                    "questions": len(questions),
                    "distractors": len(noise[lang]),
                    "chunks": len(texts),
                    "mean_tokens": round(sum(n_tok) / len(n_tok), 1),
                    **{f"recall@{k}": round(hits[k] / len(questions), 4) for k in KS},
                }
                print(json.dumps(row), flush=True)
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
