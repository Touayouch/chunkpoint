# Dataset

Training data for chunkpoint: long texts with all line breaks removed, and the character
positions where the original text had a paragraph or section break.

## Sources

| Source | Hub id | Languages | License |
|---|---|---|---|
| Wikipedia (2023-11-01 dump) | `wikimedia/wikipedia` | all 10 | CC-BY-SA 3.0, GFDL |
| FineWeb-2 | `HuggingFaceFW/fineweb-2` | fr, de, es, it, pt, nl, ar, zh, ja | ODC-By 1.0 |
| FineWeb-Edu (sample-10BT) | `HuggingFaceFW/fineweb-edu` | en | ODC-By 1.0 |

Languages: en, fr, de, es, it, pt, nl, ar, zh, ja. About 40% of documents come from
Wikipedia and 60% from the web sources.

A released version of the dataset has to keep CC-BY-SA for the Wikipedia part and the
ODC-By attribution for the FineWeb part. Each window lists the source documents it was
built from (`docs` column).

## Availability

The dataset is not published. It is built from public web pages, and a scan of the 315,000
windows found personal data in some of them:

| Type | Found |
|---|---|
| Email addresses | 8,758, of which 8,595 are `example.com` placeholders set by FineWeb |
| Phone numbers | up to 5,300 windows (under 2%), false matches included |
| IBANs with a valid checksum | 134 |
| Card-like numbers with a valid checksum | 22, mostly ISBNs and other codes |
| API keys | 0 |

Names and postal addresses were not searched for. The scripts in `data/` rebuild the dataset
from its public sources.

## Construction

Code: `data/`. Entry point: `python -m data.build`.

1. **Segmentation** (`data/segment.py`). Each document is split on newlines.
   - A run of one or two short lines without final punctuation, followed by text, is a
     heading. The Wikipedia article title is added as the first heading.
   - Longer runs of such lines are lists: merged into one paragraph (Wikipedia) or
     dropped (web).
   - Lines under 20 characters are dropped. Documents with a line over 3000 characters or
     fewer than 3 paragraphs are dropped.
   - Wikipedia articles stop at the first reference section (References, See also, ...).
   - Web pages are dropped when less than 80% of their text is in kept paragraphs, when
     more than 30% of their lines are short, or when paragraphs are short on average
     (menus, listings, shop pages).
2. **Adult content filter** (`data/blocklist.py`), on all sources: a document is dropped on
   one explicit term or an adult URL, on two different terms of the LDNOOBW word lists
   (CC-BY 4.0), or on one such term next to a word about minors. Word lists miss things:
   the filter lowers the risk, it does not remove it.
3. **Deduplication**: MinHash LSH (5-gram shingles, words or characters for zh/ja,
   threshold 0.8) per language, across sources.
4. **Split**: each document goes to train, val or test by a hash of its id, so no
   document appears in two splits.
5. **Labels** (`data/windows.py`):
   - `1` paragraph break between two paragraphs.
   - `2` section break before a heading and between two documents.
   - No break right after a heading: the heading stays with its section.
6. **Packing**: documents are packed one after another into windows. The window budget is
   drawn log-uniformly between 512 and 4096 tokens (mmBERT tokenizer). Windows end at a
   paragraph boundary. At most 6000 tokens are taken from one document.
7. **Rendering**: paragraphs are joined with one space, or with nothing for zh and ja (a
   space between paragraphs would give the answer away in scripts without spaces).
8. **Augmentation** (`data/augment.py`), on 30% of windows:
   - `asr` (40%): lowercase, punctuation removed.
   - `noise` (40%): hyphenated words split across a fake line end, double spaces, page
     numbers.
   - `drop_headings` (20%): headings removed, the section break is kept.

Token labels are computed at training time from the character cuts
(`data/labels.py`): the label goes on the last token that starts before the cut.

## Format

Parquet shards in `<split>/<lang>-<shard>.parquet`:

| Column | Type | Content |
|---|---|---|
| `id` | str | `<lang>-<split>-<n>` |
| `lang` | str | language code |
| `aug` | str | `none`, `asr`, `noise` or `drop_headings` |
| `text` | str | the window, without line breaks |
| `cut_pos` | list[int] | character offsets of the breaks |
| `cut_level` | list[int] | `1` paragraph, `2` section |
| `n_tokens` | int | mmBERT tokens, special tokens included |
| `docs` | list[str] | source document ids (`wiki:<id>` or `web:<id>`) |

Target size per language: 30,000 train, 500 val, 1,000 test windows.

## Statistics

Full build of 2026-12-21: 315,000 windows, about 520M tokens, 1.3 GB of parquet, built
from about 603,000 documents. Every language has 30,000 train, 500 val and 1,000 test
windows. No source document appears in two splits.

Train split (val and test have similar statistics):

| lang | split | windows | tokens (M) | mean tokens | para cuts / 1k tok | section cuts / 1k tok | augmented |
|---|---|---|---|---|---|---|---|
| ar | train | 30000 | 49.8 | 1659 | 9.0 | 3.1 | 30% |
| de | train | 30000 | 49.7 | 1656 | 10.5 | 4.2 | 30% |
| en | train | 30000 | 49.4 | 1646 | 13.3 | 3.4 | 31% |
| es | train | 30000 | 49.8 | 1660 | 12.4 | 4.2 | 30% |
| fr | train | 30000 | 49.8 | 1659 | 11.9 | 4.6 | 30% |
| it | train | 30000 | 49.2 | 1639 | 10.8 | 3.6 | 30% |
| ja | train | 30000 | 49.0 | 1635 | 12.9 | 5.1 | 30% |
| nl | train | 30000 | 49.8 | 1660 | 11.6 | 4.3 | 30% |
| pt | train | 30000 | 49.4 | 1646 | 12.3 | 3.8 | 30% |
| zh | train | 30000 | 48.4 | 1614 | 8.5 | 3.7 | 30% |

About 0.2% of windows are slightly over 4096 tokens (4376 at most), because noise is added
after packing. Training truncates them.

## Tools

- `python -m data.stats <root>`: per language and split table.
- `python -m data.show <root> --lang fr --n 5`: windows with breaks marked as `¶`
  (paragraph) and `§§` (section).

## Passages shared with the test split

No document appears in two splits, but different pages can share text such as notices and
templates. Over 300 test windows, 2.0% (en) and 1.6% (nl) of the sampled 90-character passages
also occur in the training split. The other languages were not measured.

## Mix for the next model

`python -m data.extra` builds a smaller set to continue training from chunkpoint-small. Windows:

| Type | Windows | Source |
|---|---|---|
| original | 30,000 | the training split above |
| markdown | 6,125 | Kubernetes and React documentation (CC-BY 4.0), all languages but nl |
| asr | 12,000 | other windows of the training split, lowercased, no punctuation |
| talk | 8,000 | new Wikipedia articles without their headings, 70% of them also as `asr` |

Pages left in English in a translated documentation are dropped. A page and its translations
are always in the same split; 622 Markdown windows are kept for validation.
