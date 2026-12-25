"""Build the chunkpoint dataset.

    python -m data.build --langs fr ja --out outputs/data

Writes parquet shards to <out>/<split>/<lang>-<shard>.parquet.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from datasketch import MinHash, MinHashLSH
from transformers import AutoTokenizer

from .augment import AUGMENTATIONS, pick
from .blocklist import AdultFilter
from .segment import NO_SPACE_LANGS, segment
from .windows import Packer, doc_units, render

LANGS = ["en", "fr", "de", "es", "it", "pt", "nl", "ar", "zh", "ja"]
WIKI = ("wikimedia/wikipedia", "20231101.{lang}")
WEB = {
    "en": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "fr": ("HuggingFaceFW/fineweb-2", "fra_Latn"),
    "de": ("HuggingFaceFW/fineweb-2", "deu_Latn"),
    "es": ("HuggingFaceFW/fineweb-2", "spa_Latn"),
    "it": ("HuggingFaceFW/fineweb-2", "ita_Latn"),
    "pt": ("HuggingFaceFW/fineweb-2", "por_Latn"),
    "nl": ("HuggingFaceFW/fineweb-2", "nld_Latn"),
    "ar": ("HuggingFaceFW/fineweb-2", "arb_Arab"),
    "zh": ("HuggingFaceFW/fineweb-2", "cmn_Hani"),
    "ja": ("HuggingFaceFW/fineweb-2", "jpn_Jpan"),
}
SPLITS = ("train", "val", "test")
SHARD_ROWS = 5000


def stream(name, config, seed):
    ds = load_dataset(name, config, split="train", streaming=True)
    return iter(ds.shuffle(seed=seed, buffer_size=2000))


def documents(lang, seed, wiki_share, stats):
    rng = random.Random(seed)
    is_adult = AdultFilter.load(lang)
    wiki = stream(WIKI[0], WIKI[1].format(lang=lang), seed)
    web = stream(*WEB[lang], seed)
    while True:
        if rng.random() < wiki_share:
            src, row = "wiki", next(wiki)
            blocks = segment(row["text"], lang, title=row["title"])
        else:
            src, row = "web", next(web)
            blocks = segment(row["text"], lang, web=True)
        stats[f"{src}_seen"] += 1
        if blocks and is_adult(row["text"], row["url"] if src == "web" else ""):
            stats[f"{src}_adult"] += 1
            continue
        if blocks:
            yield f"{src}:{row['id']}", row["text"], blocks


class Dedup:
    def __init__(self, lang, threshold=0.8, num_perm=64):
        self.lang = lang
        self.num_perm = num_perm
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)

    def shingles(self, text):
        if self.lang in NO_SPACE_LANGS:
            items, joiner = list(re.sub(r"\s+", "", text)), ""
        else:
            items, joiner = text.lower().split(), " "
        grams = {joiner.join(items[i : i + 5]) for i in range(max(1, len(items) - 4))}
        return [g.encode() for g in grams]

    def seen(self, key, text):
        m = MinHash(num_perm=self.num_perm)
        m.update_batch(self.shingles(text))
        if self.lsh.query(m):
            return True
        self.lsh.insert(key, m)
        return False


def split_of(key, fractions):
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 2**32
    acc = 0.0
    for split, frac in fractions.items():
        acc += frac
        if h < acc:
            return split
    return SPLITS[0]


class ShardWriter:
    def __init__(self, out, split, lang):
        self.dir = Path(out) / split
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lang, self.rows, self.shard = lang, [], 0

    def write(self, row):
        self.rows.append(row)
        if len(self.rows) >= SHARD_ROWS:
            self.flush()

    def flush(self):
        if self.rows:
            path = self.dir / f"{self.lang}-{self.shard:03d}.parquet"
            pq.write_table(pa.Table.from_pylist(self.rows), path)
            self.rows, self.shard = [], self.shard + 1


def build_lang(lang, args, tok):
    seed = args.seed + LANGS.index(lang)
    rng = random.Random(seed)
    sep = "" if lang in NO_SPACE_LANGS else " "
    targets = {"train": args.train, "val": args.val, "test": args.test}
    total = sum(targets.values())
    fractions = {s: n / total for s, n in targets.items()}
    lo, hi = math.log(args.min_tokens), math.log(args.max_tokens)

    def budget():
        return int(math.exp(rng.uniform(lo, hi))) - 8

    packers = {s: Packer(budget) for s in SPLITS}
    writers = {s: ShardWriter(args.out, s, lang) for s in SPLITS}
    counts = dict.fromkeys(SPLITS, 0)
    stats = {"wiki_seen": 0, "web_seen": 0, "wiki_adult": 0, "web_adult": 0, "docs": 0, "dupes": 0}
    dedup = Dedup(lang)
    t0 = time.time()

    def emit(split, units, tags):
        aug = pick(rng, args.aug_prob)
        if aug != "none":
            units = AUGMENTATIONS[aug](units, lang, rng)
        text, cut_pos, cut_level = render(units, sep)
        if not cut_pos:
            return
        writers[split].write(
            {
                "id": f"{lang}-{split}-{counts[split]:06d}",
                "lang": lang,
                "aug": aug,
                "text": text,
                "cut_pos": cut_pos,
                "cut_level": cut_level,
                "n_tokens": len(tok(text)["input_ids"]),
                "docs": sorted(set(tags)),
            }
        )
        counts[split] += 1

    for key, text, blocks in documents(lang, seed, args.wiki_share, stats):
        if all(counts[s] >= targets[s] for s in SPLITS):
            break
        split = split_of(key, fractions)
        if counts[split] >= targets[split]:
            continue
        if dedup.seen(key, text):
            stats["dupes"] += 1
            continue
        stats["docs"] += 1
        units = doc_units(blocks)
        lengths = [
            len(ids) for ids in tok([u.text for u in units], add_special_tokens=False)["input_ids"]
        ]
        used = 0
        for unit, n in zip(units, lengths, strict=True):
            used += n
            if used > args.max_doc_tokens:
                break
            done = packers[split].add(unit, n, key)
            if done and counts[split] < targets[split]:
                emit(split, *done)
        if stats["docs"] % 2000 == 0:
            rate = stats["docs"] / (time.time() - t0)
            print(f"{lang} docs={stats['docs']} {counts} {rate:.0f} docs/s", flush=True)

    for w in writers.values():
        w.flush()
    stats.update({f"windows_{s}": n for s, n in counts.items()}, seconds=round(time.time() - t0))
    print(json.dumps({"lang": lang, **stats}), flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--out", default="outputs/data")
    ap.add_argument("--train", type=int, default=30000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--min-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-doc-tokens", type=int, default=6000)
    ap.add_argument("--wiki-share", type=float, default=0.4)
    ap.add_argument("--aug-prob", type=float, default=0.3)
    ap.add_argument("--tokenizer", default="jhu-clsp/mmBERT-small")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "build_stats.jsonl", "a") as f:
        for lang in args.langs:
            f.write(json.dumps({"lang": lang, **build_lang(lang, args, tok)}) + "\n")

    # streaming threads can block a normal interpreter exit
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
