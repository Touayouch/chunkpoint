---
license: cc-by-sa-3.0
language: [en, fr, de, es, it, pt, nl, ar, zh, ja]
task_categories: [token-classification]
tags: [text-segmentation, chunking, rag]
configs:
  - config_name: default
    data_files:
      - {split: train, path: "train/*.parquet"}
      - {split: validation, path: "val/*.parquet"}
      - {split: test, path: "test/*.parquet"}
---

# chunkpoint-data

Long texts in 10 languages with all line breaks removed, and the character positions where
the original had a paragraph break (level 1) or a section or document break (level 2).

| Column | Content |
|---|---|
| `id`, `lang` | row id and language code |
| `text` | about 512 to 4096 tokens of text, without line breaks |
| `cut_pos`, `cut_level` | character offsets of the breaks and their level |
| `aug` | `none`, `asr`, `noise` or `drop_headings` |
| `n_tokens` | length with the mmBERT tokenizer |
| `docs` | source document ids |

## Sources and licenses

- Wikipedia, `wikimedia/wikipedia` 20231101 (CC-BY-SA 3.0, GFDL)
- `HuggingFaceFW/fineweb-2` and `HuggingFaceFW/fineweb-edu` (ODC-By 1.0)

## Limits

- Breaks come from the original line breaks and headings, not from human annotation.
- Web pages can contain personal information. It has not been removed.
- Adult pages are filtered with word lists (LDNOOBW, CC-BY 4.0). Some may remain.
