---
license: apache-2.0
language: [en, fr, de, es, it, pt, nl, ar, zh, ja]
base_model: jhu-clsp/mmBERT-small
pipeline_tag: token-classification
library_name: transformers
tags: [token-classification, chunking, rag, text-segmentation, text-splitting, multilingual, onnx]
---

# chunkpoint-small

Finds where a text can be cut: at the end of a paragraph, or at the end of a section or topic.
Made to split long documents into chunks for retrieval. It reads the words only, so it works on
text without line breaks or punctuation.

## Usage

```bash
pip install chunkpoint
```

```python
from chunkpoint import Splitter

splitter = Splitter("chunkpoint-small")
chunks = splitter.split(text, max_tokens=512, min_tokens=64)
```

The library handles long texts, size limits, Markdown and HTML. `backend="onnx"` runs the int8
model in `onnx/` on CPU. Code: [github.com/Touayouch/chunkpoint](https://github.com/Touayouch/chunkpoint).

With `transformers` alone, the model gives one label per token: `none`, `paragraph` (a paragraph
ends after this token) or `section`. Remove line breaks from the input first, and cut where
`1 - P(none)` is above 0.8, the threshold chosen on validation data.

The ONNX files need `input_ids` and `attention_mask` padded to a multiple of 64 tokens. The library
does this for you.

## Results

Break F1 with a tolerance of 3 tokens, mean over the 10 languages. Recall@5: retrieval on XQuAD
(en, de, es, ar, zh) with chunks of at most 256 tokens.

| Method | F1, test | F1, out of domain | Recall@5 | GPU ms / 1k tokens |
|---|---|---|---|---|
| **chunkpoint-small** | **0.825** | **0.736** | **0.943** | 38 |
| SaT-12l (wtpsplit) | 0.675 | 0.646 | 0.934 | 104 |
| fine-chunker | 0.478 | 0.431 | 0.926 | 386 |
| Chonky mmBERT-small | 0.443 | 0.437 | 0.928 | 97 |
| Semantic (Chonkie) | 0.319 | 0.277 | 0.926 | 13 |
| Fixed, 256 tokens | 0.040 | 0.040 | 0.909 | 6 |
| Recursive, 1,000 characters | 0.040 | 0.041 | 0.899 | 4 |

F1 of chunkpoint-small on the test split, per language:

| en | fr | de | es | it | pt | nl | ar | zh | ja |
|---|---|---|---|---|---|---|---|---|---|
| 0.802 | 0.862 | 0.806 | 0.833 | 0.822 | 0.822 | 0.787 | 0.859 | 0.831 | 0.823 |

| Out-of-domain set | news | transcript | legal | markdown |
|---|---|---|---|---|
| F1 | 0.779 | 0.679 | 0.821 | 0.666 |

The int8 ONNX model has the same accuracy: F1 0.830 against 0.831 on 300 test windows.

## Training

Fine-tuned from [mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) (MIT): one epoch on
sequences of 1,024 tokens, then 3,000 steps on sequences of up to 4,096 tokens, with a weighted
cross-entropy loss. Data: 300,000 windows, 30,000 per language, from Wikipedia (CC-BY-SA 3.0,
GFDL), FineWeb-2 and FineWeb-Edu (ODC-By 1.0). The dataset is not published, because some web
pages contain personal data; the scripts to rebuild it are in the repository. The labels come from the original line breaks and
headings. 30% of the windows are altered: no punctuation or case, PDF-like noise, or no headings.

## Limits

- The test split comes from the same sources as the training data. The out-of-domain sets are the
  fairer comparison.
- With chunks of at most 128 tokens, SaT-12l (0.929) and fine-chunker (0.927) have a better
  recall@5 than chunkpoint-small (0.919).
- Transcripts without punctuation and raw Markdown are the hardest inputs.
- Languages outside the list were not tested. Topic breaks were not annotated by people.
