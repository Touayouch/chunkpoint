# Competitors

Survey done on 2026-12-18/20. Hub metadata plus a CPU probe (`eval/probe_competitors.py`).

## Neural chunkers on the Hub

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
- Chonky: BookCorpus, MiniPile, Project Gutenberg (multilingual variant).
- `mamei16`: multilingual Wikipedia paragraphs (so it is in-domain on the probe below).
- `0xKitkat`: wiki727k (topic segmentation). Ships an ONNX file.

SaT (`segment-any-text/sat-*`, `wtpsplit`, MIT): 1 to 12 layer models. The `-sm` variants
are sentence-only (they cut at every sentence in paragraph mode). Paragraph segmentation
needs the plain variants and a lower `paragraph_threshold` than the default 0.5, which
almost never fires on flattened text.

"fine-chunker" was not found on the Hub under that name.

## CPU probe

Setup: 30 Wikipedia articles per language (`wikimedia/wikipedia`, 20231101 dump), first
paragraphs up to 2500 characters, paragraphs of at least 20 characters, at least 4
paragraphs per document. Paragraphs are joined with a space (no separator for zh/ja, where
a space would give the answer away). A predicted cut counts if it is within 5 characters
of a paragraph end. `-asr` sets are lowercased with punctuation removed.

Paragraph-break F1:

| Method | en | fr | de | es | ar | zh | ja | avg | en-asr | fr-asr | ms / 1k chars (en) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chonky distilbert (en) | 0.45 | 0.34 | 0.01 | 0.37 | 0.11 | 0.03 | 0.03 | 0.19 | 0.27 | 0.01 | 114 |
| chonky modernbert-base (en) | 0.48 | 0.52 | 0.09 | 0.52 | 0.48 | 0.12 | 0.09 | 0.33 | 0.40 | 0.25 | 256 |
| chonky mmbert-small (multi) | 0.80 | 0.58 | 0.81 | 0.60 | 0.64 | 0.06 | 0.06 | 0.51 | 0.52 | 0.48 | 134 |
| mamei16 distilbert (multi) | 0.50 | 0.61 | 0.01 | 0.58 | 0.53 | 0.15 | 0.19 | 0.37 | 0.08 | 0.04 | 130 |
| SaT-3l, th 0.2 | 0.49 | 0.65 | 0.74 | 0.60 | 0.60 | 0.43 | 0.61 | 0.59 | 0.22 | 0.23 | 98 |
| SaT-3l, th 0.1 | 0.54 | 0.64 | 0.79 | 0.58 | 0.55 | 0.51 | 0.59 | 0.60 | 0.39 | 0.36 | 97 |
| SaT-12l, th 0.3 | 0.53 | 0.68 | 0.81 | 0.67 | 0.66 | 0.53 | 0.70 | 0.65 | 0.52 | 0.32 | 374 |
| SaT-12l, th 0.2 | 0.58 | 0.72 | 0.88 | 0.66 | 0.64 | 0.55 | 0.68 | **0.67** | 0.59 | 0.39 | 379 |
| SaT-12l, th 0.1 | 0.61 | 0.70 | 0.92 | 0.62 | 0.60 | 0.56 | 0.62 | 0.66 | 0.60 | 0.48 | 345 |
| LangChain recursive, 500 chars | 0.03 | 0.01 | 0.03 | 0.03 | 0.02 | 0.04 | 0.03 | 0.03 | 0.02 | 0.01 | <1 |
| Chonkie semantic, 256 tokens | 0.23 | 0.31 | 0.01 | 0.29 | 0.47 | 0.00 | 0.00 | 0.19 | 0.00 | 0.00 | 7 |

SaT-3l at threshold 0.3 averages 0.54. Speed on zh/ja is about 4 to 11 times slower per
character than on English for every model (more tokens per character).

Limits of this probe:
- 30 short documents per language, Wikipedia only, paragraph breaks only. Context length,
  section breaks and noisy HTML/PDF text are not tested.
- SaT thresholds were picked on the same data, so its numbers are optimistic.
- On German, the English Chonky models and the `mamei16` model almost never fire (high
  precision, recall near 0). Not investigated yet.
- Fixed-size and semantic chunkers are not paragraph detectors. Their F1 is shown only as
  a floor; they will be compared on RAG recall in the real benchmark.

## Library support

- Chonkie: `NeuralChunker` exists, built on Chonky. By name it only accepts the three
  English `mirth` models (hard-coded list). A custom `transformers` model object is also
  accepted. It uses the token-classification pipeline with `aggregation_strategy="simple"`
  and treats every predicted entity as a cut, so a 3-label model stays compatible.
- LangChain (`langchain-text-splitters` 1.2): no neural splitter. Recursive, token,
  Markdown, HTML and code splitters only.
- LlamaIndex core: no neural parser. `SemanticSplitterNodeParser` (embeddings) and
  `SentenceSplitter` only.

## Weak points of existing models

1. Chinese and Japanese: every token-classification chunker is below 0.2 F1. SaT-12l
   reaches 0.55 to 0.70.
2. Text without punctuation: Chonky mmBERT-small loses about 30 points on English
   (0.80 to 0.52); most other chunkers fall near zero.
3. One level only: no model separates paragraph breaks from section or topic breaks.
4. Training data is mostly books (Chonky) or Wikipedia: little web, HTML, PDF or Markdown.
5. Speed: the strongest model overall (SaT-12l) costs about 3 times the CPU time of
   mmBERT-small, and almost no chunker ships ONNX weights.
6. Integration: Chonkie only accepts English Chonky models by name; LangChain and
   LlamaIndex have no neural splitter.

## Consequences for chunkpoint

- The bar is SaT-12l in paragraph mode (avg F1 about 0.67 here), not only Chonky
  mmBERT-small (0.51). Both go into the benchmark.
- zh/ja data must be joined without spaces, otherwise the model learns to cut at spaces.
- The ASR augmentation and CJK data are where the largest gains are.
