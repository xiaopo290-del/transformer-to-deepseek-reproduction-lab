from functools import partial

import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer


class SST2Dataset(Dataset):
    def __init__(self, path, max_samples=None):
        table = pq.read_table(path, columns=['sentence', 'label'])
        if max_samples is not None:
            table = table.slice(0, max_samples)
        self.sentences = table['sentence'].to_pylist()
        self.labels = table['label'].to_pylist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.sentences[index], self.labels[index]


def collate_fn(batch, tokenizer, max_length):
    sentences, labels = zip(*batch)
    encoded = tokenizer(list(sentences), padding=True, truncation=True,
                        max_length=max_length, return_tensors='pt')
    inputs = {key: value.cpu() for key, value in encoded.items()}
    return inputs, torch.tensor(labels, dtype=torch.long, device='cpu')


def build_dataloaders(config, tokenizer=None, max_train_samples=None):
    paths, data = config['paths'], config['data']
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    train = SST2Dataset(paths['train_parquet'], max_train_samples)
    val = SST2Dataset(paths['val_parquet'])
    options = dict(batch_size=data['batch_size'], num_workers=data['num_workers'],
                   collate_fn=partial(collate_fn, tokenizer=tokenizer, max_length=data['max_length']))
    return DataLoader(train, shuffle=bool(len(train)), **options), DataLoader(val, **options), tokenizer
