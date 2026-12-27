import pickle

import pytest

from chunkpoint import Splitter

TEXT = "The cat sat. The cat sat. Dogs ran in the park. It was warm! " * 6
SIZES = {"max_tokens": 20, "min_tokens": 4}


@pytest.fixture
def expected(tiny_model):
    return Splitter(tiny_model).chunks(TEXT, **SIZES)


def test_langchain(tiny_model, expected):
    pytest.importorskip("langchain_text_splitters")
    from langchain_core.documents import Document

    from chunkpoint.langchain import ChunkpointTextSplitter

    splitter = ChunkpointTextSplitter(str(tiny_model), add_start_index=True, **SIZES)
    assert len(expected) > 2
    assert splitter.split_text(TEXT) == [c.text for c in expected]
    docs = [Document(page_content=TEXT, metadata={"page": {"n": 1}}), Document(page_content="Hi.")]
    out = splitter.split_documents(docs)
    assert [d.metadata.get("start_index") for d in out] == [*(c.start for c in expected), 0]
    assert [d.page_content for d in out] == [*(c.text for c in expected), "Hi."]
    out[0].metadata["page"]["n"] = 2
    assert out[1].metadata["page"]["n"] == docs[0].metadata["page"]["n"] == 1
    assert splitter.create_documents([""]) == []


def test_langchain_clean(tiny_model):
    pytest.importorskip("langchain_text_splitters")
    from chunkpoint.langchain import ChunkpointTextSplitter

    splitter = ChunkpointTextSplitter(str(tiny_model), clean="html", backend="torch")
    docs = splitter.create_documents(["<p>The cat sat.</p>"], [{"id": 1}])
    assert [(d.page_content, d.metadata) for d in docs] == [("The cat sat.", {"id": 1})]
    with pytest.raises(ValueError, match="add_start_index"):
        ChunkpointTextSplitter(str(tiny_model), clean="html", add_start_index=True)


def test_llama_index(tiny_model, expected):
    pytest.importorskip("llama_index.core")
    from llama_index.core.ingestion import IngestionPipeline
    from llama_index.core.schema import Document

    from chunkpoint.llama_index import ChunkpointNodeParser

    parser = ChunkpointNodeParser(model=str(tiny_model), **SIZES)
    docs = [Document(text=TEXT, metadata={"page": 1}), Document(text="Hi.")]
    nodes = parser.get_nodes_from_documents(docs)
    assert [n.text for n in nodes] == [*(c.text for c in expected), "Hi."]
    spans = [(n.start_char_idx, n.end_char_idx) for n in nodes]
    assert spans == [*((c.start, c.end) for c in expected), (0, 3)]
    assert nodes[0].metadata == {"page": 1} and nodes[0].ref_doc_id == docs[0].id_
    assert nodes[0].next_node.node_id == nodes[1].node_id and nodes[-1].prev_node is None

    again = pickle.loads(pickle.dumps(parser))
    assert [n.text for n in again(docs)] == [n.text for n in nodes]
    assert parser.to_dict()["max_tokens"] == 20
    assert len(IngestionPipeline(transformations=[parser]).run(documents=docs)) == len(nodes)


def test_llama_index_clean(tiny_model):
    pytest.importorskip("llama_index.core")
    from llama_index.core.schema import Document

    from chunkpoint.llama_index import ChunkpointNodeParser

    parser = ChunkpointNodeParser(model=str(tiny_model), clean="html")
    nodes = parser.get_nodes_from_documents([Document(text="<p>The <b>cat</b> sat.</p>")])
    assert [n.text for n in nodes] == ["The cat sat."]
    assert nodes[0].start_char_idx is None
