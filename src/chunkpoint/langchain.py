"""chunkpoint as a LangChain text splitter."""

from copy import deepcopy

from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter

from .splitter import Splitter


class ChunkpointTextSplitter(TextSplitter):
    """Split texts and documents with a chunkpoint model.

    max_tokens, min_tokens, level and clean work as in Splitter.split. add_start_index
    stores the position of each chunk in metadata["start_index"]. Other arguments,
    like backend, device or threshold, go to Splitter.
    """

    def __init__(
        self,
        model="chunkpoint-small",
        max_tokens=512,
        min_tokens=64,
        level="paragraph",
        clean=None,
        add_start_index=False,
        **kwargs,
    ):
        if add_start_index and clean:
            raise ValueError("add_start_index needs clean=None: cleaning moves the positions")
        super().__init__(chunk_overlap=0, add_start_index=add_start_index)
        self.splitter = Splitter(model, **kwargs)
        self.options = {
            "max_tokens": max_tokens,
            "min_tokens": min_tokens,
            "level": level,
            "clean": clean,
        }

    def split_text(self, text):
        return self.splitter.split(text, **self.options)

    def create_documents(self, texts, metadatas=None):
        metadatas = metadatas or [{}] * len(texts)
        found = self.splitter.chunks_batch(texts, **self.options)
        docs = []
        for chunks, metadata in zip(found, metadatas, strict=True):
            for c in chunks:
                start = {"start_index": c.start} if self._add_start_index else {}
                docs.append(Document(page_content=c.text, metadata={**deepcopy(metadata), **start}))
        return docs
