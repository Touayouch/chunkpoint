"""Build the second training mix: Markdown documentation, more transcripts, original windows.

    python -m data.extra --base outputs/full/chunkpoint-data --out outputs/mix

Markdown pages come from the Kubernetes and React documentation (CC-BY 4.0) at fixed commits.
Transcript windows are original windows, lowercased and without punctuation. Talk windows are
new Wikipedia articles with their headings removed, most of them as transcripts too. Writes
<out>/train, <out>/val (original validation windows) and <out>/val_markdown.
"""

import argparse
import json
import math
import os
import random
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from transformers import AutoTokenizer

from .augment import asr, drop_headings
from .build import documents, split_of
from .markdown import clean_page, markdown_blocks
from .segment import NO_SPACE_LANGS
from .windows import Packer, Unit, doc_units, render

LANGS = ["en", "fr", "de", "es", "it", "pt", "nl", "ar", "zh", "ja"]
REACT = {
    "en": ("reactjs/react.dev", "3d9862bce9612a3aefb110d6e1f623e907e8bce2"),
    "fr": ("reactjs/fr.react.dev", "ff619e45a24455979a59818644d3fee893e3dde0"),
    "de": ("reactjs/de.react.dev", "33196ee254287486ed01413cf0257b988091bd9b"),
    "es": ("reactjs/es.react.dev", "e91a76a98e0291fd3ae2abeb3da31442981a77f1"),
    "it": ("reactjs/it.react.dev", "0770f8296ae791b8da064fa402b1cc55292bdb18"),
    "pt": ("reactjs/pt-br.react.dev", "7e227ae25c28043dd45069c62b8be1d643671abf"),
    "ar": ("reactjs/ar.react.dev", "2da48d6c96d6e5ae6aa6618e074504efc2717d30"),
    "zh": ("reactjs/zh-hans.react.dev", "337378d3566cadf2b525fa665533edba867a1975"),
    "ja": ("reactjs/ja.react.dev", "d58449a339c0e06fb735380d321c4d2164471033"),
}
KUBERNETES = ("kubernetes/website", "8bbbfc83b4eb123b9e7f0f982dfbef98dad9cb0d")
KUBERNETES_LANGS = {"pt-br": "pt", "zh-cn": "zh"}
# split shares of data.build, so that no test document is used here
FRACTIONS = {"train": 30000 / 31500, "val": 500 / 31500, "test": 1000 / 31500}
COLUMNS = ["lang", "aug", "text", "cut_pos", "cut_level", "n_tokens", "docs"]


def fetch(repo, sha, prefix):
    """Markdown files of a repository under prefix, as {path below prefix: text}."""
    url = f"https://codeload.github.com/{repo}/tar.gz/{sha}"
    pages = {}
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
            for member in tar:
                path = member.name.partition("/")[2]
                if member.isfile() and path.startswith(prefix) and path.endswith(".md"):
                    raw = tar.extractfile(member).read()
                    pages[path.removeprefix(prefix)] = raw.decode("utf-8", "ignore")
    return pages


def documentation():
    """{(source, lang): {page: text}}"""
    out = {}
    for lang, (repo, sha) in REACT.items():
        out["react", lang] = fetch(repo, sha, "src/content/")
    grouped = defaultdict(dict)
    for path, text in fetch(*KUBERNETES, "content/").items():
        folder, _, page = path.partition("/")
        grouped[KUBERNETES_LANGS.get(folder, folder)][page] = text
    for lang in LANGS:
        if grouped[lang]:
            out["kubernetes", lang] = grouped[lang]
    return out


def page_blocks(text):
    return markdown_blocks(clean_page(text))


def translated(blocks, english):
    """Whether most prose blocks differ from the English page."""
    known = {text for text, _ in english}
    prose = [text for text, _ in blocks if not text.startswith("```")]
    return sum(text in known for text in prose) <= 0.3 * len(prose)


def markdown_rows(lang, docs, tok, args):
    """Windows of whole pages. A page and its translations always share a split."""
    rng = random.Random(f"{args.seed}-markdown-{lang}")
    lo, hi = math.log(args.min_tokens), math.log(args.max_tokens)
    sep = "" if lang in NO_SPACE_LANGS else " "
    out = {"train": [], "val_markdown": []}
    pages = [
        (src, page, text) for (src, k), d in docs.items() if k == lang for page, text in d.items()
    ]
    rng.shuffle(pages)
    packers = {s: Packer(lambda: int(math.exp(rng.uniform(lo, hi))) - 8) for s in out}

    def emit(split, units, tags):
        text, cut_pos, cut_level = render(units, sep)
        n = len(tok(text)["input_ids"])
        if cut_pos and args.min_tokens // 2 <= n <= args.max_tokens + 64:
            row = [lang, "markdown", text, cut_pos, cut_level, n, sorted(set(tags))]
            out[split].append(dict(zip(COLUMNS, row, strict=True)))

    for src, page, text in pages:
        blocks = page_blocks(text)
        if len(blocks) < 3:
            continue
        if lang != "en" and page in docs[src, "en"]:
            if not translated(blocks, page_blocks(docs[src, "en"][page])):
                continue
        held_out = random.Random(f"{src}/{PurePosixPath(page)}").random() < args.val_share
        split = "val_markdown" if held_out else "train"
        units = doc_units(blocks)
        ids = tok([u.text for u in units], add_special_tokens=False)["input_ids"]
        used = 0
        for unit, k in zip(units, map(len, ids), strict=True):
            used += k
            if used > args.max_doc_tokens or k > args.max_tokens // 2:
                break
            done = packers[split].add(unit, k, f"{src}:{lang}:{page}")
            if done:
                emit(split, *done)
    for split, p in packers.items():
        if p.units:
            emit(split, p.units, p.tags)
    rng.shuffle(out["train"])
    out["train"] = out["train"][: args.markdown]
    return out


def transcript_row(row, tok):
    """The same window, lowercased and without punctuation, with its cuts moved."""
    lang = row["lang"]
    bounds = [0, *row["cut_pos"], len(row["text"])]
    levels = [2, *row["cut_level"]]
    parts = [row["text"][a:b].strip() for a, b in zip(bounds, bounds[1:], strict=False)]
    units = asr([Unit(p, c) for p, c in zip(parts, levels, strict=True)], lang, None)
    text, cut_pos, cut_level = render(units, "" if lang in NO_SPACE_LANGS else " ")
    n = len(tok(text)["input_ids"])
    return {
        **row,
        "aug": "asr",
        "text": text,
        "cut_pos": cut_pos,
        "cut_level": cut_level,
        "n_tokens": n,
    }


def talk_rows(lang, tok, args):
    """Wikipedia sections that follow each other without a heading, as in speech."""
    rng = random.Random(f"{args.seed}-talk-{lang}")
    lo, hi = math.log(args.min_tokens), math.log(args.max_tokens)
    packer = Packer(lambda: int(math.exp(rng.uniform(lo, hi))) - 8)
    sep = "" if lang in NO_SPACE_LANGS else " "
    rows = []
    for key, _, blocks in documents(lang, args.seed + 1, 1.0, defaultdict(int)):
        if len(rows) >= args.talks:
            break
        if split_of(key, FRACTIONS) != "train" or sum(h for _, h in blocks) < 3:
            continue
        units = drop_headings(doc_units(blocks), lang, rng)
        ids = tok([u.text for u in units], add_special_tokens=False)["input_ids"]
        used = 0
        for unit, k in zip(units, map(len, ids), strict=True):
            used += k
            if used > args.max_tokens:
                break
            done = packer.add(unit, k, key)
            if not done:
                continue
            window = asr(done[0], lang, rng) if rng.random() < 0.7 else done[0]
            text, cut_pos, cut_level = render(window, sep)
            if cut_pos:
                n = len(tok(text)["input_ids"])
                row = [lang, "talk", text, cut_pos, cut_level, n, sorted(set(done[1]))]
                rows.append(dict(zip(COLUMNS, row, strict=True)))
    return rows[: args.talks]


def base_rows(folder, lang):
    paths = sorted(Path(folder).glob(f"{lang}-*.parquet"))
    return [r for p in paths for r in pq.read_table(p, columns=COLUMNS).to_pylist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="directory made by data.build")
    ap.add_argument("--out", default="outputs/mix")
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--original", type=int, default=3000, help="original windows per language")
    ap.add_argument("--transcripts", type=int, default=1200, help="new ones per language")
    ap.add_argument("--talks", type=int, default=800, help="per language")
    ap.add_argument("--markdown", type=int, default=1500, help="at most, per language")
    ap.add_argument("--val-share", type=float, default=0.08)
    ap.add_argument("--min-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-doc-tokens", type=int, default=12000)
    ap.add_argument("--tokenizer", default="jhu-clsp/mmBERT-small")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    docs = documentation()
    for lang in args.langs:
        rng = random.Random(f"{args.seed}-mix-{lang}")
        base = base_rows(Path(args.base, "train"), lang)
        rng.shuffle(base)
        plain = [r for r in base[args.original :] if r["aug"] == "none"][: args.transcripts]
        splits = markdown_rows(lang, docs, tok, args)
        splits["train"] += base[: args.original] + [transcript_row(r, tok) for r in plain]
        splits["train"] += talk_rows(lang, tok, args)
        splits["val"] = base_rows(Path(args.base, "val"), lang)
        rng.shuffle(splits["train"])
        counts = defaultdict(int)
        for split, rows in splits.items():
            for r in rows:
                counts[f"{split}/{r['aug']}"] += 1
            if rows:
                path = Path(args.out, split, f"{lang}-00000.parquet")
                path.parent.mkdir(parents=True, exist_ok=True)
                rows = [{"id": f"{lang}-{split}-{i:06d}", **r} for i, r in enumerate(rows)]
                pq.write_table(pa.Table.from_pylist(rows), path)
        print(json.dumps({"lang": lang, **counts}), flush=True)

    # streaming threads can block a normal interpreter exit
    os._exit(0)


if __name__ == "__main__":
    main()
