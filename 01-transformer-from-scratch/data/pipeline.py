import random
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class Tokenizer:
    PAD, BOS, UNK, EOS = 0, 1, 2, 3
    pad_idx, bos_idx, unk_idx, eos_idx = PAD, BOS, UNK, EOS

    def __init__(self, tokens, max_length=128, special_tokens=None):
        names = ("pad", "bos", "unk", "eos")
        special = special_tokens or {}
        if any(special.get(f"{n}_idx", i) != i for i, n in enumerate(names)):
            raise ValueError("Special token indices must be PAD=0, BOS=1, UNK=2, EOS=3")
        reserved = [special.get(f"{n}_token", f"<{n}>") for n in names]
        if len(set(reserved)) != len(reserved) or max_length < 2:
            raise ValueError("Special tokens must be distinct and max_length must be >= 2")
        self.id_to_token = list(dict.fromkeys([*reserved, *tokens]))
        self.token_to_id = {t: i for i, t in enumerate(self.id_to_token)}
        self.max_length = max_length
        self.vocab_size = len(self.id_to_token)

    def __len__(self):
        return self.vocab_size

    @classmethod
    def from_vocab_file(cls, path, min_freq=1, max_length=128, special_tokens=None):
        tokens = []
        with Path(path).open(encoding="utf-8-sig") as source:
            for line in source:
                if line.strip():
                    token, freq = line.rstrip().rsplit(maxsplit=1)
                    if int(freq) >= min_freq:
                        tokens.append(token)
        return cls(tokens, max_length, special_tokens)

    def encode(self, tokens_list, add_bos, add_eos, padding_first=False):
        single = not tokens_list or isinstance(tokens_list[0], str)
        samples = [tokens_list] if single else tokens_list
        limit = self.max_length - int(add_bos) - int(add_eos)
        rows = [([self.BOS] if add_bos else []) + [self.token_to_id.get(t, self.UNK) for t in row[:limit]]
                + ([self.EOS] if add_eos else []) for row in samples]
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), self.PAD, dtype=torch.long)
        for i, row in enumerate(rows):
            start = width - len(row) if padding_first else 0
            ids[i, start:start + len(row)] = torch.tensor(row, dtype=torch.long)
        ids = ids[0] if single else ids
        return ids, ids.eq(self.PAD).float()

    def decode(self, ids_list, remove_special=True, join_bpe=True):
        words = []
        for value in ids_list:
            idx = int(value)
            if idx in (self.EOS, self.PAD):
                break
            if remove_special and idx in (self.BOS, self.UNK):
                continue
            words.append(self.id_to_token[idx] if 0 <= idx < len(self) else self.id_to_token[self.UNK])
        text = " ".join(words)
        return re.sub(r"@@(?: |$)", "", text) if join_bpe else text


class TranslationDataset(Dataset):
    def __init__(self, data_dir, mode, max_length=128):
        root = Path(data_dir)
        src, trg = [root / f"{mode}_{side}.bpe" for side in ("src", "trg")]
        signature = [max_length, src.stat().st_mtime_ns, src.stat().st_size,
                     trg.stat().st_mtime_ns, trg.stat().st_size]
        cache = root / f"{mode}_{max_length}.npz"
        if cache.is_file():
            with np.load(cache, allow_pickle=True) as saved:
                if saved["signature"].tolist() == signature:
                    self.pairs = saved["pairs"].tolist()
                    return
        self.pairs = []
        with src.open(encoding="utf-8-sig") as left, trg.open(encoding="utf-8-sig") as right:
            for a, b in zip(left, right, strict=True):
                x, y = a.split(), b.split()
                if x and y and max(len(x), len(y)) + 2 <= max_length:
                    self.pairs.append((x, y))
        pairs = np.empty((len(self.pairs), 2), dtype=object)
        for i, (x, y) in enumerate(self.pairs):
            pairs[i, 0], pairs[i, 1] = x, y
        np.savez_compressed(cache, signature=signature, pairs=pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        return self.pairs[index]

    def get_lengths(self, unit):
        if unit not in ("token", "char"):
            raise ValueError(f"Unsupported batch length unit: {unit}")
        measure = len if unit == "token" else lambda x: len(" ".join(x).replace("@@ ", "").removesuffix("@@"))
        return [(measure(x), measure(y)) for x, y in self.pairs]


@dataclass(frozen=True)
class SampleInfo:
    index: int
    src_len: int
    tgt_len: int


class TokenBatchCreator:
    def __init__(self, max_batch_capacity):
        if max_batch_capacity <= 0:
            raise ValueError("max_batch_capacity must be positive")
        self.capacity = max_batch_capacity

    def __call__(self, samples):
        batch, width = [], 0
        for sample in samples:
            size = max(sample.src_len, sample.tgt_len)
            if size > self.capacity:
                raise ValueError(f"Sample {sample.index} exceeds max_batch_capacity")
            if batch and max(width, size) * (len(batch) + 1) > self.capacity:
                yield batch
                batch, width = [], 0
            batch.append(sample.index)
            width = max(width, size)
        if batch:
            yield batch


class TransformerBatchSampler(Sampler):
    def __init__(self, dataset, batch_length_unit, max_batch_capacity, shuffle_batches,
                 add_bos_eos_to_encoder=True):
        extra = 2 if add_bos_eos_to_encoder else 0
        samples = [SampleInfo(i, x + extra, y + 1)
                   for i, (x, y) in enumerate(dataset.get_lengths(batch_length_unit))]
        samples.sort(key=lambda s: (s.src_len, s.tgt_len))
        self.batches = list(TokenBatchCreator(max_batch_capacity)(samples))
        self.shuffle = shuffle_batches

    def __iter__(self):
        batches = self.batches.copy()
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return len(self.batches)


def collate_fn(batch, tokenizer, add_bos_eos_to_encoder=True):
    src, trg = zip(*batch)
    enc, enc_mask = tokenizer.encode(src, add_bos_eos_to_encoder, add_bos_eos_to_encoder)
    dec, dec_mask = tokenizer.encode(trg, True, False)
    labels, _ = tokenizer.encode(trg, False, True)
    assert dec.shape == labels.shape
    return {"encoder_inputs": enc, "decoder_inputs": dec, "decoder_labels": labels,
            "encoder_inputs_mask": enc_mask, "decoder_inputs_mask": dec_mask,
            "decoder_labels_mask": labels.ne(tokenizer.pad_idx).float()}


def build_dataloader(config, mode="train", tokenizer=None):
    data, paths = config["data"], config["paths"]
    if tokenizer is None:
        tokenizer = Tokenizer.from_vocab_file(paths["vocab_file"], data["min_freq"],
                                              data["max_length"], data["special_tokens"])
    if config["model"]["vocab_size"] not in (None, len(tokenizer)):
        raise ValueError("Model vocab_size does not match tokenizer vocabulary size")
    config["model"]["vocab_size"] = len(tokenizer)
    dataset = TranslationDataset(paths["processed_dir"], mode, data["max_length"])
    dataset.tokenizer = tokenizer
    add = data["add_bos_eos_to_encoder"]
    sampler = TransformerBatchSampler(dataset, data["batch_length_unit"], data["max_batch_capacity"],
                                      mode == "train" and data["shuffle_batches"], add)
    collate = partial(collate_fn, tokenizer=tokenizer, add_bos_eos_to_encoder=add)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate, num_workers=data["num_workers"])
