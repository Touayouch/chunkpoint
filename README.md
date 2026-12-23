# cutpoint

Multilingual semantic text chunking with a small token classification model.

cutpoint reads a text and predicts where it can be cut: at the end of a paragraph or at
the end of a section or topic. It works on long texts and on texts without line breaks or
punctuation, such as speech transcripts.

Work in progress: the model is not published yet.

## Install

```bash
pip install cutpoint
pip install "cutpoint[onnx]"   # for the ONNX Runtime backend
```

## Usage

```python
from cutpoint import Splitter

splitter = Splitter("cutpoint-small")
text = "The cat sat on the mat. It was warm. Dogs ran in the park. They were happy."
chunks = splitter.split(text, max_tokens=512, min_tokens=64)
```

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

The ONNX backend runs the int8 model on CPU:

```python
splitter = Splitter("cutpoint-small", backend="onnx")
```

## License

Apache-2.0
