"""chunkpoint as a LlamaIndex node parser."""

from typing import Any, Literal

from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.node_parser import NodeParser
from llama_index.core.node_parser.node_utils import build_nodes_from_splits
from llama_index.core.schema import MetadataMode

from .splitter import Splitter


class ChunkpointNodeParser(NodeParser):
    """Split documents into nodes with a chunkpoint model, loaded at the first use."""

    model: str = Field(default="chunkpoint-small", description="Name, repo id or directory.")
    backend: Literal["torch", "onnx"] = Field(default="torch", description="Model runtime.")
    device: str | None = Field(default=None, description="Device for the torch backend.")
    threshold: float | None = Field(default=None, description="Break probability for a cut.")
    max_tokens: int | None = Field(default=512, description="Longer parts are cut again.")
    min_tokens: int = Field(default=64, description="Shorter parts are joined to a neighbour.")
    level: Literal["paragraph", "section"] = Field(default="paragraph", description="Break level.")
    clean: Literal["markdown", "html"] | None = Field(default=None, description="Markup to remove.")

    _splitter: Any = PrivateAttr(default=None)

    @classmethod
    def class_name(cls):
        return "ChunkpointNodeParser"

    def _parse_nodes(self, nodes, show_progress=False, **kwargs):
        if getattr(self, "_splitter", None) is None:
            self._splitter = Splitter(
                self.model, backend=self.backend, device=self.device, threshold=self.threshold
            )
        texts = [node.get_content(metadata_mode=MetadataMode.NONE) for node in nodes]
        found = self._splitter.chunks_batch(
            texts, self.max_tokens, self.min_tokens, self.level, self.clean
        )
        out = []
        for node, chunks in zip(nodes, found, strict=True):
            parts = build_nodes_from_splits([c.text for c in chunks], node, id_func=self.id_func)
            if not self.clean:
                for part, c in zip(parts, chunks, strict=True):
                    part.start_char_idx, part.end_char_idx = c.start, c.end
            out += parts
        return out

    def _postprocess_parsed_nodes(self, nodes, parent_doc_map):
        # The base class searches for each text again and can find an earlier copy of it.
        spans = [(n.start_char_idx, n.end_char_idx) for n in nodes]
        nodes = super()._postprocess_parsed_nodes(nodes, parent_doc_map)
        if not self.clean:
            for node, (start, end) in zip(nodes, spans, strict=True):
                node.start_char_idx, node.end_char_idx = start, end
        return nodes
