"""Build out-of-domain evaluation sets in the same window format as chunkpoint-data.

    python -m eval.sets --out outputs/eval-sets --per-lang 200

Sets:
- news: Wikinews articles (CC-BY 2.5).
- transcript: the news windows, lowercased and without punctuation.
- legal: EU legal acts from EUR-Lex-Sum (CC-BY 4.0), EU languages only.
- markdown: MDN Web Docs pages (CC-BY-SA 2.5), markup kept, line breaks removed.

Sources are pinned to fixed revisions, so the sets can be rebuilt exactly.
"""

import argparse
import json
import math
import random
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from data.augment import asr
from data.segment import NO_SPACE_LANGS, segment
from data.windows import Packer, Unit, doc_units, render

LANGS = ["en", "fr", "de", "es", "it", "pt", "nl", "ar", "zh", "ja"]

WIKINEWS = ("Fumika/Wikinews-multilingual", "a77f72fe12cdba09b1d5819876520671706a1529")
EURLEX = ("dennlinger/eur-lex-sum", "33ecb2d630298e3f912d067aaaa71aaf4ee92404")
EURLEX_LANGS = {
    "en": "english",
    "fr": "french",
    "de": "german",
    "es": "spanish",
    "it": "italian",
    "pt": "portuguese",
    "nl": "dutch",
}
MDN = {
    "en": ("mdn/content", "bf3ae29c839071db41d54ba917e01b5571a809fc", "en-us"),
    "es": ("mdn/translated-content", "fd6e6c748f9aa153dc43f74edfd9c0b51bb9b06f", "es"),
    "fr": ("mdn/translated-content", "fd6e6c748f9aa153dc43f74edfd9c0b51bb9b06f", "fr"),
    "ja": ("mdn/translated-content", "fd6e6c748f9aa153dc43f74edfd9c0b51bb9b06f", "ja"),
    "pt": ("mdn/translated-content", "fd6e6c748f9aa153dc43f74edfd9c0b51bb9b06f", "pt-br"),
    "zh": ("mdn/translated-content", "fd6e6c748f9aa153dc43f74edfd9c0b51bb9b06f", "zh-cn"),
}
SETS = ["news", "transcript", "legal", "markdown"]


def news_docs(lang, rng):
    path = hf_hub_download(
        WIKINEWS[0],
        "en_and_linked_multilingual_wikinews-v1.jsonl",
        repo_type="dataset",
        revision=WIKINEWS[1],
    )
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    rows = [r for r in rows if r["lang"] == lang]
    rng.shuffle(rows)
    for r in rows:
        blocks = segment("\n".join(r["text"]), lang, title=r["title"])
        if blocks and len(blocks) >= 3:
            yield f"wikinews:{lang}:{r['pageid']}", blocks


def legal_docs(lang, rng):
    if lang not in EURLEX_LANGS:
        return
    path = hf_hub_download(
        EURLEX[0], f"data/{EURLEX_LANGS[lang]}/test.json", repo_type="dataset", revision=EURLEX[1]
    )
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    rng.shuffle(rows)
    for r in rows:
        blocks = segment(r["reference"], lang)
        if blocks and len(blocks) >= 3:
            yield f"eurlex:{lang}:{r['celex_id']}", blocks


MACRO_LINE = re.compile(r"^\{\{[^{}]*\}\}$")
MACRO = re.compile(r"\{\{\s*\w+\(\s*\"([^\"]*)\"[^{}]*\)\s*\}\}|\{\{[^{}]*\}\}")


def markdown_blocks(text):
    """Split a Markdown page into (text, is_heading) blocks on blank lines.

    Front matter and macro-only lines are removed. Fenced code stays in one block.
    Line breaks inside a block become spaces.
    """
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    blocks, cur, fence = [], [], False

    def close():
        body = re.sub(r"\s+", " ", MACRO.sub(lambda m: m.group(1) or "", " ".join(cur))).strip()
        if len(body) >= 3:
            blocks.append((body, body.startswith("#")))
        cur.clear()

    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        if not fence and not line.strip():
            close()
        elif not MACRO_LINE.match(line.strip()):
            cur.append(line)
            if not fence and line.startswith("#"):
                close()
    close()
    return blocks


def mdn_docs(lang, rng):
    if lang not in MDN:
        return
    repo, sha, folder = MDN[lang]
    api = f"https://api.github.com/repos/{repo}"
    files = requests.get(f"{api}/contents/files/{folder}?ref={sha}", timeout=60).json()
    web = next(f["sha"] for f in files if f["name"] == "web")
    tree = requests.get(f"{api}/git/trees/{web}?recursive=1", timeout=120).json()["tree"]
    paths = sorted(t["path"] for t in tree if t["path"].endswith("index.md"))
    rng.shuffle(paths)
    for p in paths:
        url = f"https://raw.githubusercontent.com/{repo}/{sha}/files/{folder}/web/{p}"
        r = requests.get(url, timeout=60)
        if r.status_code != 200:
            continue
        blocks = markdown_blocks(r.text)
        if len(blocks) >= 3:
            yield f"mdn:{lang}:{p}", blocks


SOURCES = {"news": news_docs, "legal": legal_docs, "markdown": mdn_docs}


def build(name, lang, tok, n, args):
    rng = random.Random(f"{args.seed}-{name}-{lang}")
    lo, hi = math.log(args.min_tokens), math.log(args.max_tokens)
    packer = Packer(lambda: int(math.exp(rng.uniform(lo, hi))) - 8)
    sep = "" if lang in NO_SPACE_LANGS else " "
    rows = []

    def emit(units, tags):
        text, cut_pos, cut_level = render(units, sep)
        if cut_pos:
            rows.append(
                {
                    "id": f"{name}-{lang}-{len(rows):05d}",
                    "lang": lang,
                    "set": name,
                    "text": text,
                    "cut_pos": cut_pos,
                    "cut_level": cut_level,
                    "n_tokens": len(tok(text)["input_ids"]),
                    "docs": sorted(set(tags)),
                }
            )

    for key, blocks in SOURCES[name](lang, rng):
        if len(rows) >= n:
            break
        units = doc_units(blocks)
        lengths = [
            len(x) for x in tok([u.text for u in units], add_special_tokens=False)["input_ids"]
        ]
        used = 0
        for unit, k in zip(units, lengths, strict=True):
            used += k
            if used > args.max_doc_tokens:
                break
            done = packer.add(unit, k, key)
            if done and len(rows) < n:
                emit(*done)
    if packer.units and len(rows) < n:
        emit(packer.units, packer.tags)
    return rows


def transcript(rows, lang):
    """Lowercase and strip punctuation, keeping the gold cuts aligned."""
    out = []
    for r in rows:
        bounds = [0, *r["cut_pos"], len(r["text"])]
        parts = [r["text"][a:b] for a, b in zip(bounds, bounds[1:], strict=False)]
        units = [Unit(p.strip(), lvl) for p, lvl in zip(parts, [2, *r["cut_level"]], strict=True)]
        text, cut_pos, cut_level = render(
            asr(units, lang, None), "" if lang in NO_SPACE_LANGS else " "
        )
        out.append(
            {
                **r,
                "id": r["id"].replace("news", "transcript"),
                "set": "transcript",
                "text": text,
                "cut_pos": cut_pos,
                "cut_level": cut_level,
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/eval-sets")
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--per-lang", type=int, default=200)
    ap.add_argument("--min-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-doc-tokens", type=int, default=6000)
    ap.add_argument("--tokenizer", default="jhu-clsp/mmBERT-small")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    for lang in args.langs:
        news = None
        for name in args.sets:
            if name == "transcript":
                news = news if news is not None else build("news", lang, tok, args.per_lang, args)
                rows = transcript(news, lang)
            else:
                rows = build(name, lang, tok, args.per_lang, args)
                if name == "news":
                    news = rows
            if not rows:
                continue
            path = Path(args.out, name, f"{lang}.parquet")
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), path)
            print(json.dumps({"set": name, "lang": lang, "windows": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
