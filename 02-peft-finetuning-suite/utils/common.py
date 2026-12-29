import random

import numpy as np
import torch
import yaml


def load_config(path):
    with open(path, encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str):
    device = torch.device(device_str)
    if device.type == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return device


def human_readable_count(n):
    for scale, suffix in ((10**9, 'B'), (10**6, 'M'), (10**3, 'K')):
        if abs(n) >= scale:
            return f'{n / scale:.2f}{suffix}'
    return str(n)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(total=total, trainable=trainable, ratio=trainable / total if total else 0.0,
                trainable_human=human_readable_count(trainable), total_human=human_readable_count(total))
