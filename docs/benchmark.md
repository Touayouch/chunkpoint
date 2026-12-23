# Benchmark

How well do chunkers find the places where a text changes paragraph or topic?
This page compares cutpoint with the main open alternatives on ten languages
(en, fr, de, es, it, pt, nl, ar, zh, ja), in domain and out of domain, and in an
end-to-end retrieval test.

## Rerun it

```bash
pip install -e ".[dev]" wtpsplit chonkie[semantic] langchain-text-splitters fine-chunker
python -m eval.sets --out outputs/eval-sets                    # out-of-domain sets
bash eval/run_all.sh outputs/small/model                     # benchmark, RAG, report
```

`eval/run_all.sh` runs `eval.benchmark` (break detection), `eval.rag` (retrieval) and
`eval.report` (the tables below). Every script appends one JSON line per result and
skips results already in its output file, so an interrupted run can be resumed with the
same command. All sources are pinned to fixed revisions.

## Test sets

All texts are flattened: paragraphs are joined by a space (no separator in Chinese and
Japanese), with no line breaks, so a method cannot read the answer from the layout.
Windows are 512 to 4,096 mmBERT tokens long and may hold several documents.

| Set | Source | Languages | Gold breaks |
|---|---|---|---|
| test | cutpoint-data test split (Wikipedia, FineWeb-2, FineWeb-Edu) | 10 | paragraphs, headings, document ends |
| news | Wikinews (CC-BY 2.5) | 10 | paragraphs, article ends |
| transcript | the news windows, lowercased, punctuation removed | 10 | same as news |
| legal | EU legal acts from EUR-Lex-Sum (CC-BY 4.0) | en fr de es it pt nl | lines of the official text |
| markdown | MDN Web Docs pages (CC-BY-SA 2.5), markup kept | en fr es pt ja zh | blank lines, headings |

Up to 300 windows per language for test and 200 for the other sets. Wikinews is small in
some languages, so news and transcript have fewer windows there (it 153, zh 157, ja 71,
nl 49, ar 12).

## Metrics

- **Break F1**: a predicted break matches a gold break if it is within 3 mmBERT tokens.
  Each gold break matches at most one prediction. "Any" ignores the level.
- **Per label**: recall of paragraph and section breaks; level F1 when the method
  predicts levels.
- **Pk and WindowDiff**: classic segmentation errors, with the window set to half the
  mean gold segment length. Lower is better.
- **RAG**: XQuAD articles (48 per language, en de es ar zh) are chunked with each method,
  with 300 test windows per language added as distractors. Breaks are packed into
  chunks of at most 128, 256 or 512 tokens, the same rule for every method.
  Chunks are embedded with `intfloat/multilingual-e5-small`. A question is answered when
  a top-k chunk contains the whole answer span (recall@1, @5, @10). `gold` uses the real
  paragraph breaks.
- **Speed**: milliseconds per 1,000 tokens, measured on the benchmark itself.

## Methods

| Name | What it is |
|---|---|
| `cutpoint@T` | cutpoint, break when P(break) > T, sliding window of 1,024 tokens |
| `chonky` | `mirth/chonky_mmbert_small_multilingual_1` |
| `sat-12l@T` | wtpsplit SaT 12 layers, paragraph mode, paragraph threshold T |
| `fine-chunker@T` | `jboksa/modbert-chunker-base` (Polish and English), raw model cuts |
| `semantic` | chonkie SemanticChunker with `minishlab/potion-multilingual-128M` |
| `recursive-N` | LangChain RecursiveCharacterTextSplitter, N characters |
| `fixed-N` | a cut every N tokens |

Thresholds were chosen on the validation split, never on test.

## Results

<!-- tables -->
<!-- /tables -->

## Limits

- The test split comes from the same sources as the training data. The out-of-domain
  sets are there to check that the gains are not only a match with our own data.
- The transcript set is made like one of the training augmentations (lowercase, no
  punctuation), on new texts.
- Wikinews pages may appear in FineWeb-2 crawls, so news is "new source" more than
  "never seen".
- The RAG test covers five languages, the ones XQuAD shares with cutpoint.
