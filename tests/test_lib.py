import json

import numpy as np
import pytest

from chunkpoint import Chunk, Splitter
from chunkpoint.clean import clean, clean_html, clean_markdown
from chunkpoint.core import merge_windows, peaks, plan, window_starts
from chunkpoint.splitter import resolve, word_ends

CORPUS = [
    "The cat sat on the mat. It was warm! Dogs ran in the park.",
    "Le chat dort. Il fait beau aujourd'hui. Der Hund läuft schnell.",
    "猫が寝ている。今日は晴れです。これは文です。",
    "Numbers 123 and symbols #@%&* and emoji 🙂 here.",
]


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import (
        ModernBertConfig,
        ModernBertForTokenClassification,
        PreTrainedTokenizerFast,
    )

    path = tmp_path_factory.mktemp("tiny")
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tk.train_from_iterator(CORPUS * 20, trainer)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    tok.save_pretrained(path)
    config = ModernBertConfig(
        vocab_size=tk.get_vocab_size(),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=256,
        local_attention=16,
        num_labels=3,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
    )
    ModernBertForTokenClassification(config).save_pretrained(path)
    cfg = json.loads((path / "config.json").read_text())
    cfg["chunkpoint"] = {"threshold": 0.5, "window": 32}
    (path / "config.json").write_text(json.dumps(cfg))
    return path


class Fake:
    """Break after ".", section break after "!", nothing elsewhere."""

    def __init__(self, splitter):
        self.dot = splitter.encoder.token_to_id(".")
        self.bang = splitter.encoder.token_to_id("!")

    def __call__(self, batch, pad_id):
        out = []
        for ids in batch:
            p = np.tile([0.98, 0.01, 0.01], (len(ids), 1)).astype(np.float32)
            p[np.array(ids) == self.dot] = [0.05, 0.9, 0.05]
            p[np.array(ids) == self.bang] = [0.05, 0.15, 0.8]
            out.append(p)
        return out


@pytest.fixture
def fake(tiny_model):
    s = Splitter(str(tiny_model))
    s.run = Fake(s)
    return s


def test_window_starts():
    assert window_starts(5, 10, 5) == [0]
    assert window_starts(25, 10, 5) == [0, 5, 10, 15]
    assert window_starts(23, 10, 5) == [0, 5, 10, 13]


def test_merge_windows_keeps_strongest_break():
    a = np.array([[0.9, 0.05, 0.05], [0.2, 0.7, 0.1]], dtype=np.float32)
    b = np.array([[0.1, 0.1, 0.8], [0.9, 0.05, 0.05]], dtype=np.float32)
    p = merge_windows(3, [0, 1], [a, b])
    assert np.allclose(p[0], a[0])
    assert np.allclose(p[1], b[0])
    assert np.allclose(p[2], b[1])


def test_peaks():
    s = np.array([0.1, 0.9, 0.8, 0.1, 0.1, 0.1, 0.7, 0.2])
    assert peaks(s, 0.5) == [1, 6]
    assert peaks(s, 0.5, radius=0) == [1, 2, 6]
    assert peaks(s, 0.95) == []


def test_plan_plain_cuts():
    s = np.zeros(10)
    assert plan(s, [2, 5]) == [(0, 3), (3, 6), (6, 10)]
    assert plan(s, [9, -1, 20]) == [(0, 10)]
    assert plan(np.zeros(0), [1]) == []


def test_plan_splits_long_parts_at_best_point():
    s = np.zeros(20)
    s[11] = 0.4
    assert plan(s, [], max_tokens=15) == [(0, 12), (12, 20)]
    spans = plan(np.zeros(50), [], max_tokens=10)
    assert all(b - a <= 10 for a, b in spans)
    assert spans[0][0] == 0 and spans[-1][1] == 50


def test_plan_prefers_word_ends():
    s = np.zeros(10)
    s[4] = 0.3
    ok = np.zeros(10, dtype=bool)
    ok[6] = True
    assert plan(s, [], max_tokens=8, ok=ok) == [(0, 7), (7, 10)]


def test_plan_merges_small_parts_across_weak_boundary():
    s = np.zeros(20)
    s[[1, 9]] = [0.9, 0.6]
    assert plan(s, [1, 9], min_tokens=4) == [(0, 10), (10, 20)]
    s = np.zeros(20)
    s[[4, 6]] = [0.9, 0.5]
    assert plan(s, [4, 6], min_tokens=4) == [(0, 5), (5, 20)]
    s[[4, 6]] = [0.5, 0.9]
    assert plan(s, [4, 6], min_tokens=4) == [(0, 7), (7, 20)]


def test_plan_leaves_small_part_when_nothing_fits():
    s = np.zeros(12)
    assert plan(s, [4, 6], max_tokens=6, min_tokens=3) == [(0, 5), (5, 7), (7, 12)]
    assert plan(s, [], max_tokens=6, min_tokens=6) == [(0, 6), (6, 12)]


def test_plan_errors():
    with pytest.raises(ValueError):
        plan(np.zeros(3), [], max_tokens=0)
    with pytest.raises(ValueError):
        plan(np.zeros(3), [], max_tokens=2, min_tokens=5)


def test_clean_html():
    page = (
        "<html><head><title>t</title><style>p{}</style></head><body><h1>Title</h1>"
        "<p>Hello\n <b>world</b> &amp; co.</p><script>x=1</script><ul><li>a</li><li>b</li></ul>"
        "one<br>two</body></html>"
    )
    assert clean_html(page) == "Title\n\nHello world & co.\n\na\n\nb\n\none\ntwo"


def test_clean_markdown():
    md = (
        "---\ntitle: x\n---\n# Intro #\n\nSome **bold**, _it_, `code` and snake_case_name, "
        "a [link](http://x) and ![img](a.png).\n\n- one\n- two\n\n| a | b |\n|---|---|\n"
        "| 1 | 2 |\n\n```py\nx = 1\n```\n> quote\n<!-- note -->\n[ref]: http://x\n"
    )
    out = clean_markdown(md)
    assert out.startswith("Intro\n\nSome bold, it, code and snake_case_name, a link and img.")
    for gone in ("#", "**", "](", "```", "---", "<!--", "[ref]", "|"):
        assert gone not in out
    assert "one\ntwo" in out and "x = 1" in out and "quote" in out


def test_clean_dispatch():
    assert clean(" a ", None) == " a "
    assert clean("<p>a</p>", "html") == "a"
    assert clean("# a", "markdown") == "a"
    with pytest.raises(ValueError):
        clean("a", "pdf")


def test_word_ends():
    text = "ab cd.猫が"
    offsets = [(0, 1), (1, 2), (2, 5), (5, 6), (6, 7), (7, 8)]
    assert word_ends(text, offsets).tolist() == [False, True, True, True, True, True]


def test_split_at_breaks(fake):
    text = "The cat sat on the mat. It was warm! Dogs ran in the park."
    assert fake.split(text, min_tokens=0) == [
        "The cat sat on the mat.",
        "It was warm!",
        "Dogs ran in the park.",
    ]
    assert fake.split(text, min_tokens=0, level="section") == [
        "The cat sat on the mat. It was warm!",
        "Dogs ran in the park.",
    ]
    assert fake.split(text) == [text]


def test_chunks_spans_index_the_text(fake):
    text = "  Le chat dort.\n\nIl fait beau aujourd'hui.   Der Hund läuft schnell.  "
    chunks = fake.chunks(text, min_tokens=0)
    assert len(chunks) == 3
    for c in chunks:
        assert isinstance(c, Chunk)
        assert text[c.start : c.end] == c.text
        assert c.tokens > 0


def test_split_limits(fake):
    text = " ".join(["The cat sat on the mat."] * 12)
    for c in fake.chunks(text, max_tokens=20, min_tokens=10):
        assert 10 <= c.tokens <= 20
    assert fake.split(text, max_tokens=None, min_tokens=0) == ["The cat sat on the mat."] * 12


def test_edge_cases(fake):
    assert fake.split("") == []
    assert fake.split("   \n\n ") == []
    assert fake.split("Hi.") == ["Hi."]
    assert fake.split("One sentence without a break") == ["One sentence without a break"]
    text = "Emoji 🙂 here. 猫が寝ている。 Symbols #@%&* \u200b and tabs\there."
    assert "".join(fake.split(text, min_tokens=0)).replace(" ", "") == text.replace(" ", "")


def test_split_batch_matches_split(fake):
    texts = ["", "A b c. D e f.", " ".join(CORPUS)]
    assert fake.split_batch(texts, min_tokens=0) == [fake.split(t, min_tokens=0) for t in texts]


def test_clean_option(fake):
    assert fake.split("<p>Hello there.</p><p>Bye now.</p>", min_tokens=0, clean="html") == [
        "Hello there.",
        "Bye now.",
    ]


def test_bad_arguments(fake, tiny_model):
    with pytest.raises(ValueError):
        fake.split("a. b.", level="chapter")
    with pytest.raises(ValueError):
        Splitter(str(tiny_model), backend="tf")
    with pytest.raises(ValueError):
        Splitter(str(tiny_model), window=10, stride=9)


def test_torch_backend_long_text(tiny_model):
    s = Splitter(str(tiny_model), threshold=0.6, batch_size=3)
    assert s.window == 32 and s.stride == 16
    text = " ".join(CORPUS * 4)
    offsets, probs = s.predict([text])[0]
    assert len(offsets) > 3 * s.window
    assert probs.shape == (len(offsets), 3) and np.allclose(probs.sum(1), 1, atol=1e-4)
    chunks = s.split(text, max_tokens=40, min_tokens=5)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_onnx_backend_matches_torch(tiny_model):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from chunkpoint.backends import OnnxBackend, export_onnx

    out = export_onnx(tiny_model, quantize=True)
    assert (out / "model.onnx").exists() and (out / "model_int8.onnx").exists()
    torch_s = Splitter(str(tiny_model), window=100)
    int8 = Splitter(str(tiny_model), backend="onnx", window=100)
    texts = [" ".join(CORPUS * 2), CORPUS[2], CORPUS[0]]
    assert len(int8.split_batch(texts)) == len(texts)
    int8.run = OnnxBackend(tiny_model, file="model.onnx", threads=1)
    for (_, a), (_, b) in zip(torch_s.predict(texts), int8.predict(texts), strict=True):
        assert np.allclose(a, b, atol=1e-4)


def test_resolve(tiny_model, monkeypatch):
    assert resolve(str(tiny_model)) == tiny_model
    seen = {}

    def fake_download(repo, revision=None, allow_patterns=None):
        seen.update(repo=repo, patterns=allow_patterns)
        return str(tiny_model)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    assert resolve("chunkpoint-small", backend="onnx") == tiny_model
    assert (
        seen["repo"] == "Hassan-touayouch/chunkpoint-small"
        and "onnx/model_int8.onnx" in seen["patterns"]
    )


def test_readme_examples(tiny_model, monkeypatch):
    import re
    from pathlib import Path

    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from chunkpoint.backends import export_onnx

    if not (tiny_model / "onnx" / "model_int8.onnx").exists():
        export_onnx(tiny_model)
    monkeypatch.setattr("chunkpoint.splitter.resolve", lambda *a, **k: tiny_model)
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.S)
    assert blocks
    scope = {}
    for code in blocks:
        exec(code, scope)
    assert scope["chunks"] and scope["batches"]
