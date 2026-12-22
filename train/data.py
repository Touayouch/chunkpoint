"""Turn dataset rows into token ids and labels."""

import random

from data.labels import IGNORE, token_labels


def crop(ids, labels, max_len, rng):
    """Take a random slice of at most `max_len` tokens from a sequence without specials."""
    if len(ids) <= max_len:
        return ids, labels
    start = rng.randint(0, len(ids) - max_len)
    return ids[start : start + max_len], labels[start : start + max_len]


class Collator:
    """Tokenizes rows, crops long ones at random and pads the batch."""

    def __init__(self, tokenizer, max_len, train=True, seed=0):
        self.tok = tokenizer
        self.max_len = max_len
        self.train = train
        self.rng = random.Random(seed)

    def encode(self, row):
        enc = self.tok(row["text"], add_special_tokens=False, return_offsets_mapping=True)
        labels = token_labels(enc["offset_mapping"], row["cut_pos"], row["cut_level"])
        rng = self.rng if self.train else random.Random(0)
        ids, labels = crop(enc["input_ids"], labels, self.max_len - 2, rng)
        ids = [self.tok.bos_token_id, *ids, self.tok.eos_token_id]
        return ids, [IGNORE, *labels, IGNORE]

    def __call__(self, rows):
        import torch

        pairs = [self.encode(r) for r in rows]
        width = max(len(ids) for ids, _ in pairs)
        pad = self.tok.pad_token_id
        ids = torch.full((len(pairs), width), pad, dtype=torch.long)
        labels = torch.full((len(pairs), width), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(pairs), width), dtype=torch.long)
        for i, (x, y) in enumerate(pairs):
            ids[i, : len(x)] = torch.tensor(x)
            labels[i, : len(y)] = torch.tensor(y)
            mask[i, : len(x)] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}
