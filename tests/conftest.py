import json

import pytest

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
