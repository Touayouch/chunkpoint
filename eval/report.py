"""Write the benchmark tables into docs/benchmark.md.

    python -m eval.report --bench outputs/benchmark.jsonl --rag outputs/rag.jsonl \
        --cpu outputs/benchmark_cpu.jsonl

The tables replace the text between the <!-- tables --> and <!-- /tables --> markers.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

SETS = ["test", "news", "transcript", "legal", "markdown"]
OOD = SETS[1:]
LANGS = ["en", "fr", "de", "es", "it", "pt", "nl", "ar", "zh", "ja"]


def read(path):
    if not path or not Path(path).exists():
        return []
    return [json.loads(line) for line in open(path)]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def fmt(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def by_method(rows):
    out = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        out[r["method"]][r["set"]][r["lang"]] = r
    return out


def set_mean(m, name, key):
    return mean(r[key] for r in m.get(name, {}).values())


def ood_mean(m, key):
    """Mean over the out-of-domain sets, each set weighted the same."""
    return mean(x for x in (set_mean(m, s, key) for s in OOD) if x is not None)


def bench_tables(rows):
    methods = by_method(rows)
    order = sorted(methods, key=lambda k: -(set_mean(methods[k], "test", "any_f1") or 0))
    parts = []

    rows_f1 = [
        [
            f"`{k}`",
            *[fmt(set_mean(methods[k], s, "any_f1")) for s in SETS],
            fmt(ood_mean(methods[k], "any_f1")),
        ]
        for k in order
    ]
    parts.append(
        "### Break F1 (any break, +/-3 tokens), mean over languages\n\n"
        + table(["Method", *SETS, "out-of-domain mean"], rows_f1)
    )

    rows_lang = [
        [f"`{k}`", *[fmt(methods[k]["test"].get(lang, {}).get("any_f1")) for lang in LANGS]]
        for k in order
    ]
    parts.append(
        "### Break F1 on the test split, per language\n\n" + table(["Method", *LANGS], rows_lang)
    )

    rows_seg = [
        [
            f"`{k}`",
            fmt(set_mean(methods[k], "test", "pk")),
            fmt(set_mean(methods[k], "test", "wd")),
            fmt(ood_mean(methods[k], "pk")),
            fmt(ood_mean(methods[k], "wd")),
        ]
        for k in order
    ]
    parts.append(
        "### Pk and WindowDiff (lower is better)\n\n"
        + table(["Method", "Pk test", "WD test", "Pk out-of-domain", "WD out-of-domain"], rows_seg)
    )

    rows_lvl = [
        [
            f"`{k}`",
            fmt(set_mean(methods[k], "test", "para_recall")),
            fmt(set_mean(methods[k], "test", "section_recall")),
            fmt(set_mean(methods[k], "test", "para_f1")),
            fmt(set_mean(methods[k], "test", "section_f1")),
        ]
        for k in order
    ]
    parts.append(
        "### Per label on the test split\n\n"
        "Recall counts a gold break as found by a predicted break of any level. Level F1 also "
        "needs the right level, so it only makes sense for methods that predict levels.\n\n"
        + table(
            ["Method", "paragraph recall", "section recall", "paragraph F1", "section F1"], rows_lvl
        )
    )
    return parts, order


def speed_table(gpu_rows, cpu_rows, order):
    def ms(rows, k):
        rs = [r for r in rows if r["method"] == k]
        tok = sum(r["tokens"] for r in rs)
        return 1000 * sum(r["seconds"] for r in rs) / tok * 1000 if tok else None

    rows = [[f"`{k}`", fmt(ms(cpu_rows, k), 0), fmt(ms(gpu_rows, k), 1)] for k in order]
    return "### Speed, milliseconds per 1,000 tokens\n\n" + table(
        ["Method", "CPU", "GPU (T4)"], rows
    )


def rag_tables(rows):
    if not rows:
        return []
    sizes = sorted({r["max_tokens"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    langs = [lang for lang in LANGS if any(r["lang"] == lang for r in rows)]

    def get(k, size, key, lang=None):
        return mean(
            r[key]
            for r in rows
            if r["method"] == k and r["max_tokens"] == size and (lang is None or r["lang"] == lang)
        )

    order = sorted(methods, key=lambda k: -(get(k, sizes[0], "recall@5") or 0))
    header = ["Method"] + [f"R@{k} ({s})" for s in sizes for k in (1, 5, 10)]
    body = [
        [f"`{k}`", *[fmt(get(k, s, f"recall@{n}")) for s in sizes for n in (1, 5, 10)]]
        for k in order
    ]
    out = [
        "### RAG: answer recall by chunk size limit (tokens), mean over languages\n\n"
        + table(header, body)
    ]
    s = sizes[len(sizes) // 2]
    body = [[f"`{k}`", *[fmt(get(k, s, "recall@5", lang)) for lang in langs]] for k in order]
    out.append(
        f"### RAG: recall@5 per language, chunks of at most {s} tokens\n\n"
        + table(["Method", *langs], body)
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="outputs/benchmark.jsonl")
    ap.add_argument("--rag", default="outputs/rag.jsonl")
    ap.add_argument("--cpu", default="outputs/benchmark_cpu.jsonl")
    ap.add_argument("--doc", default="docs/benchmark.md")
    args = ap.parse_args()

    rows = [r for r in read(args.bench) if r["set"] in SETS]
    parts, order = bench_tables(rows)
    parts.append(speed_table(rows, read(args.cpu), order))
    parts += rag_tables(read(args.rag))
    tables = "\n\n".join(parts)

    print(tables)
    if not Path(args.doc).exists():
        return
    doc = Path(args.doc).read_text()
    new = re.sub(
        r"<!-- tables -->.*<!-- /tables -->",
        lambda _: f"<!-- tables -->\n{tables}\n<!-- /tables -->",
        doc,
        flags=re.S,
    )
    Path(args.doc).write_text(new)


if __name__ == "__main__":
    main()
