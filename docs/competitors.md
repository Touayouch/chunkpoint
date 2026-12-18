# Competitors

Status: model metadata collected from the Hugging Face Hub (2026-12-18). CPU tests not run yet.

## Neural chunkers (token classification)

| Model | Base | Max context | Labels | Languages | License | Downloads |
|---|---|---|---|---|---|---|
| `mirth/chonky_distilbert_base_uncased_1` | DistilBERT base uncased | 512 | O / separator | en | MIT | ~37.8k |
| `mirth/chonky_modernbert_base_1` | ModernBERT-base | 8192 | O / separator | en | MIT | ~30.2k |
| `mirth/chonky_modernbert_large_1` | ModernBERT-large | 8192 | O / separator | en | MIT | ~90 |
| `mirth/chonky_mmbert_small_multilingual_1` | mmBERT-small | 8192 | O / separator | en, de, es, fr, it, nl, pl, pt, sv | MIT | ~270 |
| `mamei16/chonky_distilbert-base-multilingual-cased` | DistilBERT multilingual cased | 512 | O / separator | ~100 (Wikipedia) | Apache-2.0 | ~100 |
| `tim1900/bert-chunker-3` | BERT | 512 | custom | en, zh | MIT | ~1.8k |
| `tim1900/bert-chunker-3.5` | BERT (custom head) | 512 | custom | en, zh | MIT | ~250 |
| `0xKitkat/semantic-chunker-modernbert-base` | ModernBERT-base | 8192 | continuity / shift | en | Apache-2.0 | ~10 |
| `LocalDoc/semantic_chunker` | XLM-R base | 512 | O / chunk | az | CC-BY-4.0 | ~20 |

Training data:
- Chonky models: BookCorpus, MiniPile, Project Gutenberg (multilingual variant).
- `mamei16`: multilingual Wikipedia paragraphs.
- `0xKitkat`: wiki727k (topic segmentation). Ships an ONNX file.

## Sentence and paragraph segmentation

- SaT (`segment-any-text/sat-*`, `wtpsplit`): 1, 3, 6, 9 and 12 layer models, `-sm` variants are the most downloaded (`sat-3l-sm` ~630k). Supports paragraph segmentation in `wtpsplit`.

## First observations

- Chonky already has a multilingual model on our planned base (mmBERT-small). It covers 9 European languages and has no Arabic, Chinese or Japanese. It is the main model to beat.
- All Chonky models predict a single break level. None separates paragraph breaks from section or topic breaks.
- Training data is mostly books (BookCorpus, Gutenberg): little web, HTML, PDF or Markdown text.
- Only one small model ships ONNX weights.
- "fine-chunker" was not found on the Hub under that name. To check.

## To do

- Run each model on CPU on the same texts (en, fr, ar, zh, ja), measure speed.
- Test SaT paragraph mode, LangChain recursive splitter, Chonkie semantic chunker.
- Check neural chunker support in Chonkie, LangChain and LlamaIndex.
