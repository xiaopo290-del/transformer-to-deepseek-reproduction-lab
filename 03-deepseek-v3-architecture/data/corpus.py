import json
import re
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


class WordTokenizer:
    pattern = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\w\s]")
    specials = ['<pad>', '<bos>', '<eos>', '<unk>']
    pad_id, bos_id, eos_id, unk_id = range(4)

    def __init__(self, vocab=None):
        self.itos = list(self.specials if vocab is None else vocab)
        self.stoi = {word: i for i, word in enumerate(self.itos)}
        if self.itos[:4] != self.specials or len(self.stoi) != len(self.itos):
            raise ValueError('Invalid tokenizer vocabulary')

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, path, vocab_size):
        if vocab_size < 4:
            raise ValueError('vocab_size must be at least 4')
        with Path(path).open(encoding='utf-8') as lines:
            counts = Counter(w for line in lines for w in cls.pattern.findall(line))
        return cls(cls.specials + [w for w, _ in counts.most_common(vocab_size - 4)])

    def encode(self, text, add_bos=False, add_eos=False):
        ids = [self.stoi.get(w, self.unk_id) for w in self.pattern.findall(text)]
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def decode(self, ids):
        text = ' '.join(self.itos[int(i)] for i in ids if int(i) >= self.unk_id)
        return re.sub(r' +([,.;:!?%)\]])', r'\1', text)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.itos, ensure_ascii=False), encoding='utf-8')

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))


class PackedLanguageDataset(Dataset):
    def __init__(self, token_ids, seq_len):
        if seq_len < 1:
            raise ValueError('seq_len must be positive')
        ids = torch.as_tensor(token_ids, dtype=torch.long).reshape(-1)
        # Adjacent windows share one token, preserving every boundary target.
        self.blocks = (ids.unfold(0, seq_len + 1, seq_len) if ids.numel() > seq_len
                       else ids.new_empty((0, seq_len + 1)))

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        block = self.blocks[index]
        return block[:-1], block[1:]


def build_lm_dataloaders(config):
    paths, data = config['paths'], config['data']
    tokenizer = WordTokenizer.build(paths['train_text'], data['vocab_size'])

    def make_loader(split):
        with Path(paths[split + '_text']).open(encoding='utf-8') as lines:
            ids = [i for line in lines for i in tokenizer.encode(line, True, True)]
        dataset = PackedLanguageDataset(ids, data['seq_len'])
        if not len(dataset):
            raise ValueError(f'{split} corpus is too short for one packed sequence')
        return DataLoader(dataset, batch_size=data['batch_size'], shuffle=split == 'train',
                          generator=torch.Generator().manual_seed(config['seed']))

    return make_loader('train'), make_loader('val'), make_loader('test'), tokenizer
