# Benchmark

How well do chunkers find the places where a text changes paragraph or topic?
This page compares chunkpoint with the main open alternatives on ten languages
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
| test | chunkpoint-data test split (Wikipedia, FineWeb-2, FineWeb-Edu) | 10 | paragraphs, headings, document ends |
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
- **Speed**: milliseconds per 1,000 tokens, measured on the benchmark itself: GPU on one
  Kaggle T4, CPU on the same Kaggle machine with the GPU hidden (10 test windows per
  language).

## Methods

| Name | What it is |
|---|---|
| `chunkpoint@T` | chunkpoint-small, break when P(break) > T, window of 4,096 tokens, stride 2,048 |
| `chonky` | `mirth/chonky_mmbert_small_multilingual_1` |
| `sat-12l@T` | wtpsplit SaT 12 layers, paragraph mode, paragraph threshold T |
| `fine-chunker@T` | `jboksa/modbert-chunker-base` (Polish and English), raw model cuts |
| `semantic` | chonkie SemanticChunker with `minishlab/potion-multilingual-128M` |
| `recursive-N` | LangChain RecursiveCharacterTextSplitter, N characters |
| `fixed-N` | a cut every N tokens |

Thresholds were chosen on the validation split (100 windows per language), never on test.
Mean break F1 on validation for each threshold tried:

| Method | F1 by threshold | Chosen |
|---|---|---|
| `chunkpoint` | 0.5: 0.770, 0.6: 0.797, 0.7: 0.814, 0.8: 0.819, 0.85: 0.813, 0.9: 0.792, 0.95: 0.746 | 0.8 |
| `sat-12l` | 0.05: 0.589, 0.1: 0.631, 0.2: 0.665, 0.3: 0.672, 0.4: 0.656, 0.5: 0.624, 0.6: 0.577 | 0.3 |
| `fine-chunker` | 0.05: 0.349, 0.1: 0.435, 0.2: 0.468, 0.3: 0.445, 0.5: 0.346, 0.7: 0.194 | 0.2 |

`fine-chunker@0.3` comes from an earlier run and stays in the tables for reference.

## Results

<!-- tables -->
### Break F1 (any break, +/-3 tokens), mean over languages

| Method | test | news | transcript | legal | markdown | out-of-domain mean |
|---|---|---|---|---|---|---|
| `chunkpoint@0.8` | 0.825 | 0.779 | 0.679 | 0.821 | 0.666 | 0.736 |
| `sat-12l@0.3` | 0.675 | 0.679 | 0.580 | 0.728 | 0.597 | 0.646 |
| `fine-chunker@0.2` | 0.478 | 0.527 | 0.119 | 0.563 | 0.513 | 0.431 |
| `fine-chunker@0.3` | 0.456 | 0.490 | 0.081 | 0.578 | 0.468 | 0.405 |
| `chonky` | 0.443 | 0.441 | 0.244 | 0.666 | 0.397 | 0.437 |
| `semantic` | 0.319 | 0.406 | 0.000 | 0.372 | 0.328 | 0.277 |
| `fixed-256` | 0.040 | 0.040 | 0.040 | 0.038 | 0.042 | 0.040 |
| `recursive-1000` | 0.040 | 0.038 | 0.042 | 0.043 | 0.039 | 0.041 |

### Break F1 on the test split, per language

| Method | en | fr | de | es | it | pt | nl | ar | zh | ja |
|---|---|---|---|---|---|---|---|---|---|---|
| `chunkpoint@0.8` | 0.802 | 0.862 | 0.806 | 0.833 | 0.822 | 0.822 | 0.787 | 0.859 | 0.831 | 0.823 |
| `sat-12l@0.3` | 0.694 | 0.693 | 0.642 | 0.693 | 0.714 | 0.693 | 0.660 | 0.743 | 0.551 | 0.666 |
| `fine-chunker@0.2` | 0.546 | 0.531 | 0.407 | 0.507 | 0.449 | 0.515 | 0.440 | 0.536 | 0.441 | 0.409 |
| `fine-chunker@0.3` | 0.505 | 0.524 | 0.412 | 0.495 | 0.430 | 0.507 | 0.448 | 0.488 | 0.392 | 0.360 |
| `chonky` | 0.588 | 0.495 | 0.507 | 0.554 | 0.550 | 0.561 | 0.541 | 0.488 | 0.067 | 0.075 |
| `semantic` | 0.300 | 0.344 | 0.245 | 0.348 | 0.328 | 0.335 | 0.286 | 0.374 | 0.323 | 0.309 |
| `fixed-256` | 0.039 | 0.043 | 0.042 | 0.042 | 0.040 | 0.036 | 0.039 | 0.042 | 0.042 | 0.041 |
| `recursive-1000` | 0.052 | 0.044 | 0.045 | 0.044 | 0.037 | 0.045 | 0.041 | 0.035 | 0.023 | 0.029 |

### Pk and WindowDiff (lower is better)

| Method | Pk test | WD test | Pk out-of-domain | WD out-of-domain |
|---|---|---|---|---|
| `chunkpoint@0.8` | 0.139 | 0.163 | 0.204 | 0.247 |
| `sat-12l@0.3` | 0.237 | 0.294 | 0.269 | 0.348 |
| `fine-chunker@0.2` | 0.378 | 0.472 | 0.373 | 0.457 |
| `fine-chunker@0.3` | 0.364 | 0.429 | 0.371 | 0.429 |
| `chonky` | 0.298 | 0.357 | 0.308 | 0.377 |
| `semantic` | 0.393 | 0.433 | 0.396 | 0.424 |
| `fixed-256` | 0.448 | 0.454 | 0.457 | 0.462 |
| `recursive-1000` | 0.444 | 0.450 | 0.455 | 0.461 |

### Per label on the test split

Recall counts a gold break as found by a predicted break of any level. Level F1 also needs the right level, so it only makes sense for methods that predict levels.

| Method | paragraph recall | section recall | paragraph F1 | section F1 |
|---|---|---|---|---|
| `chunkpoint@0.8` | 0.757 | 0.960 | 0.752 | 0.884 |
| `sat-12l@0.3` | 0.632 | 0.836 | 0.522 | 0.000 |
| `fine-chunker@0.2` | 0.490 | 0.687 | 0.359 | 0.000 |
| `fine-chunker@0.3` | 0.383 | 0.604 | 0.337 | 0.000 |
| `chonky` | 0.306 | 0.602 | 0.305 | 0.000 |
| `semantic` | 0.223 | 0.331 | 0.249 | 0.000 |
| `fixed-256` | 0.025 | 0.024 | 0.038 | 0.000 |
| `recursive-1000` | 0.024 | 0.025 | 0.037 | 0.000 |

### Speed, milliseconds per 1,000 tokens

| Method | CPU | GPU (T4) |
|---|---|---|
| `chunkpoint@0.8` | 1069 | 38.4 |
| `sat-12l@0.3` | 6493 | 103.5 |
| `fine-chunker@0.2` | 14020 | 385.5 |
| `fine-chunker@0.3` | 14165 | 415.2 |
| `chonky` | 1061 | 96.7 |
| `semantic` | 35 | 13.3 |
| `fixed-256` | 6 | 6.1 |
| `recursive-1000` | 4 | 4.2 |

### RAG: answer recall by chunk size limit (tokens), mean over languages

| Method | R@1 (128) | R@5 (128) | R@10 (128) | R@1 (256) | R@5 (256) | R@10 (256) | R@1 (512) | R@5 (512) | R@10 (512) |
|---|---|---|---|---|---|---|---|---|---|
| `sat-12l@0.3` | 0.777 | 0.929 | 0.948 | 0.793 | 0.934 | 0.951 | 0.758 | 0.909 | 0.931 |
| `fine-chunker@0.2` | 0.759 | 0.927 | 0.950 | 0.770 | 0.926 | 0.948 | 0.746 | 0.904 | 0.930 |
| `fine-chunker@0.3` | 0.759 | 0.926 | 0.949 | 0.769 | 0.930 | 0.952 | 0.749 | 0.907 | 0.933 |
| `chunkpoint@0.8` | 0.772 | 0.919 | 0.938 | 0.827 | 0.943 | 0.959 | 0.779 | 0.920 | 0.942 |
| `gold` | 0.772 | 0.919 | 0.937 | 0.839 | 0.951 | 0.963 | 0.791 | 0.922 | 0.943 |
| `chonky` | 0.753 | 0.915 | 0.935 | 0.797 | 0.928 | 0.952 | 0.767 | 0.910 | 0.935 |
| `semantic` | 0.735 | 0.904 | 0.926 | 0.788 | 0.926 | 0.945 | 0.767 | 0.911 | 0.933 |
| `fixed-256` | 0.691 | 0.885 | 0.911 | 0.733 | 0.909 | 0.931 | 0.738 | 0.893 | 0.921 |
| `recursive-1000` | 0.686 | 0.878 | 0.908 | 0.731 | 0.899 | 0.927 | 0.746 | 0.910 | 0.931 |

### RAG: recall@5 per language, chunks of at most 256 tokens

| Method | en | de | es | ar | zh |
|---|---|---|---|---|---|
| `sat-12l@0.3` | 0.961 | 0.942 | 0.945 | 0.899 | 0.923 |
| `fine-chunker@0.2` | 0.955 | 0.928 | 0.933 | 0.897 | 0.916 |
| `fine-chunker@0.3` | 0.966 | 0.934 | 0.934 | 0.892 | 0.923 |
| `chunkpoint@0.8` | 0.966 | 0.951 | 0.950 | 0.910 | 0.937 |
| `gold` | 0.967 | 0.959 | 0.964 | 0.913 | 0.950 |
| `chonky` | 0.962 | 0.953 | 0.943 | 0.891 | 0.893 |
| `semantic` | 0.948 | 0.938 | 0.940 | 0.882 | 0.921 |
| `fixed-256` | 0.944 | 0.915 | 0.915 | 0.863 | 0.908 |
| `recursive-1000` | 0.934 | 0.914 | 0.909 | 0.850 | 0.887 |
<!-- /tables -->

## int8 on CPU

`onnx/model_int8.onnx` against the PyTorch model, 4 threads, threshold 0.8.

F1 on 30 test windows per language, window of 4,096 tokens, on a Kaggle CPU (AVX2, no VNNI):

| Backend | Break F1 | paragraph F1 | section F1 | ms per 1,000 tokens |
|---|---|---|---|---|
| PyTorch fp32 | 0.831 | 0.764 | 0.904 | 1425 |
| ONNX int8 | 0.830 | 0.764 | 0.906 | 1162 |

Time for one input of a fixed length, in ms per 1,000 tokens (best of 3):

| CPU | Length | PyTorch fp32 | ONNX int8 | Speedup |
|---|---|---|---|---|
| Kaggle, AVX2 | 1,024 | 1259 | 881 | 1.4x |
| Kaggle, AVX2 | 4,096 | 2494 | 1345 | 1.9x |
| Ryzen 5 230, AVX-512 VNNI | 1,024 | 671 | 414 | 1.6x |
| Ryzen 5 230, AVX-512 VNNI | 4,096 | 1300 | 383 | 3.4x |

The gain depends on the CPU and on text length. On the test windows, which have mixed
lengths, it is only 1.2x on the CPU without VNNI. The int8 file is 172 MB, the fp32 one 564 MB.
`kaggle/onnx/run.py` reruns the first table.

## Limits

- With chunks of at most 128 tokens, `sat-12l` and `fine-chunker` have a better recall@5
  than chunkpoint (0.929 and 0.927 against 0.919). chunkpoint is ahead at 256 and 512.
- The test split comes from the same sources as the training data. The out-of-domain
  sets are there to check that the gains are not only a match with our own data.
- The transcript set is made like one of the training augmentations (lowercase, no
  punctuation), on new texts.
- Wikinews pages may appear in FineWeb-2 crawls, so news is "new source" more than
  "never seen".
- The RAG test covers five languages, the ones XQuAD shares with chunkpoint.
