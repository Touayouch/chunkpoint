# chunkpoint

Split long texts where a paragraph or a topic really ends, in 10 languages.

chunkpoint is a small token classification model (140M parameters) and a Python library that
turns a text into chunks for retrieval. It finds the breaks from the words alone, so it also
works on text without line breaks or punctuation: PDF extracts, web pages, speech transcripts.

- **Two levels**: paragraph breaks, and section or topic breaks.
- **10 languages**: English, French, German, Spanish, Italian, Portuguese, Dutch, Arabic,
  Chinese, Japanese.
- **Long context**: windows of 4,096 tokens, longer texts are read with overlapping windows.
- **CPU or GPU**: PyTorch, or an int8 ONNX model of 172 MB.

Model: [Hassan-touayouch/chunkpoint-small](https://huggingface.co/Hassan-touayouch/chunkpoint-small).
Demo in the browser: [huggingface.co/spaces/Hassan-touayouch/chunkpoint](https://huggingface.co/spaces/Hassan-touayouch/chunkpoint).

## Install

```bash
pip install chunkpoint
pip install "chunkpoint[onnx]"   # for the ONNX Runtime backend
```

## Usage

```python
from chunkpoint import Splitter

splitter = Splitter("chunkpoint-small")
text = (
    "The first lighthouses were fires lit on hills. Later, towers were built to raise the "
    "flame and make it visible from further away. Sourdough bread needs no yeast from a "
    "packet. Flour and water are left to ferment for several days, and the mixture is fed "
    "every morning."
)
chunks = splitter.split(text, max_tokens=512, min_tokens=0)
```

This gives two chunks, cut before "Sourdough bread". By default `min_tokens` is 64, which joins
short parts like these.

Options:

```python
# cut only at section or topic changes
sections = splitter.split(text, level="section")

# no size limits: one chunk per predicted break
parts = splitter.split(text, max_tokens=None, min_tokens=0)

# clean HTML or Markdown first
chunks = splitter.split("<p>First part.</p><p>Second part.</p>", clean="html")

# several texts at once
batches = splitter.split_batch([text, "Another text."])

# chunks with their position in the text and their size in tokens
for chunk in splitter.chunks(text, min_tokens=0):
    print(chunk.start, chunk.end, chunk.tokens, chunk.text)
```

`max_tokens` and `min_tokens` count model tokens. Parts longer than `max_tokens` are cut at
their most likely inner break; parts shorter than `min_tokens` are joined to a neighbour.

The ONNX backend runs the int8 model on CPU, with the same accuracy (F1 0.830, against 0.831
for PyTorch):

```python
splitter = Splitter("chunkpoint-small", backend="onnx")
```

It is 1.4x to 3.4x faster than PyTorch on inputs of 1,024 and 4,096 tokens. The gain is
largest on long texts and on CPUs with VNNI instructions, and only 1.2x on a mix of lengths
without them.

## LangChain and LlamaIndex

From version 1.1.0:

```bash
pip install "chunkpoint[langchain]"
pip install "chunkpoint[llama-index]"
```

```python
from langchain_core.documents import Document
from chunkpoint.langchain import ChunkpointTextSplitter

text_splitter = ChunkpointTextSplitter(max_tokens=512, add_start_index=True)
docs = text_splitter.split_documents([Document(page_content=text)])
```

```python
from llama_index.core import Document
from chunkpoint.llama_index import ChunkpointNodeParser

parser = ChunkpointNodeParser(max_tokens=512)
nodes = parser.get_nodes_from_documents([Document(text=text)])
```

Both take the options above (`min_tokens`, `level`, `clean`, `backend`) and keep the metadata and
the position of each chunk. The node parser also works in an `IngestionPipeline`.

## Benchmark

Break F1 (a predicted break counts when it is within 3 tokens of a real one), mean over
languages. *Out of domain* is the mean over news, transcripts without punctuation, legal texts
and Markdown. Recall@5 is the share of XQuAD questions whose answer is in the top 5 chunks, with
chunks of at most 256 tokens.

| Method | F1, test | F1, out of domain | Recall@5 | GPU ms / 1k tokens |
|---|---|---|---|---|
| **chunkpoint-small** | **0.825** | **0.736** | **0.943** | 38 |
| SaT-12l (wtpsplit) | 0.675 | 0.646 | 0.934 | 104 |
| fine-chunker | 0.478 | 0.431 | 0.926 | 386 |
| Chonky mmBERT-small | 0.443 | 0.437 | 0.928 | 97 |
| Semantic (Chonkie) | 0.319 | 0.277 | 0.926 | 13 |
| Fixed, 256 tokens | 0.040 | 0.040 | 0.909 | 6 |
| Recursive, 1,000 characters | 0.040 | 0.041 | 0.899 | 4 |

The test split comes from the same sources as the training data, so the out-of-domain column is
the fairer one. With chunks of at most 128 tokens, SaT-12l (0.929) and fine-chunker (0.927) have a
better recall@5 than chunkpoint (0.919). Method, per-language scores and scripts: [docs/benchmark.md](https://github.com/Touayouch/chunkpoint/blob/main/docs/benchmark.md).

## Limits

- Transcripts without punctuation (F1 0.679) and raw Markdown (0.666) are the hardest inputs.
  Pass `clean="markdown"` to remove the markup first.
- Breaks were learned from line breaks and headings of web pages and Wikipedia, not from human
  annotation of topics.
- Languages outside the list above were not tested.

## Training data

Wikipedia (CC-BY-SA 3.0, GFDL), FineWeb-2 and FineWeb-Edu (ODC-By 1.0), 300,000 training
windows. See [docs/dataset.md](https://github.com/Touayouch/chunkpoint/blob/main/docs/dataset.md). The dataset is not published because some web pages contain personal
data; the scripts in `data/` rebuild it. The model is fine-tuned from
[mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) (MIT).

## Contributing

Bug reports and pull requests are welcome. For a wrong or missing cut, open an issue with the
text, its language and the options you used.

```bash
git clone https://github.com/Touayouch/chunkpoint
cd chunkpoint
pip install -e ".[dev,eval,data]"
ruff check . && ruff format --check . && pytest
```

## Citation

```bibtex
@software{chunkpoint,
  author = {Touayouch, Hassan},
  title = {chunkpoint: multilingual semantic text chunking},
  year = {2026},
  url = {https://github.com/Touayouch/chunkpoint}
}
```

## License

Apache-2.0
