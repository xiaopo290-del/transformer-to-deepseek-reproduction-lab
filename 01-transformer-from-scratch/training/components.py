from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class MaskedLabelSmoothingLoss(nn.Module):
    def __init__(self, pad_idx=0, label_smoothing=0.1):
        super().__init__()
        self.pad_idx = pad_idx
        self.label_smoothing = label_smoothing

    def compute_with_count(self, logits, labels):
        count = labels.ne(self.pad_idx).sum()
        total = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1),
                                ignore_index=self.pad_idx, label_smoothing=self.label_smoothing, reduction="sum")
        return total / count.clamp_min(1), count

    def forward(self, logits, labels):
        return self.compute_with_count(logits, labels)[0]


class NoamDecayScheduler:
    def __init__(self, d_model, warmup_steps=4000):
        if d_model <= 0 or warmup_steps <= 0:
            raise ValueError("d_model and warmup_steps must be positive")
        self.d_model, self.warmup_steps = d_model, warmup_steps

    def get_lr(self, step):
        if step < 0:
            raise ValueError("step must be non-negative")
        s = step + 1
        return self.d_model ** -0.5 * min(s ** -0.5, s * self.warmup_steps ** -1.5)

    __call__ = get_lr


class EarlyStopCallback:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad_epochs = float("inf"), 0

    def __call__(self, val_loss):
        if val_loss < self.best - self.min_delta:
            self.best, self.bad_epochs = float(val_loss), 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


class SaveCheckpointsCallback:
    def __init__(self, checkpoint_dir):
        self.directory = Path(checkpoint_dir)
        self.directory.mkdir(parents=True, exist_ok=True)

    def __call__(self, name, model, optimizer=None, **state):
        path = self.directory / name
        state["model"] = model.state_dict()
        if optimizer is not None:
            state["optimizer"] = optimizer.state_dict()
        torch.save(state, path)
        return path


class TensorBoardLogger:
    def __init__(self, log_dir):
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=str(log_dir))

    def log(self, step, **metrics):
        for name, value in metrics.items():
            self.writer.add_scalar(name, value, step)

    def close(self):
        self.writer.close()
