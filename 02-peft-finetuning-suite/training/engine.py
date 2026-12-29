"""SST-2 training, evaluation and trainable-only checkpoints."""
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from models.peft_methods import build_peft_model
from utils.common import count_parameters


CRITERION = nn.BCEWithLogitsLoss()


def autocast_context(device, amp_dtype):
    if (device.type == 'cuda' and str(amp_dtype).lower() == 'bf16'
            and torch.cuda.is_bf16_supported()):
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return nullcontext()


def _forward(model, batch, device, amp_dtype):
    inputs, labels = batch
    inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
    labels = labels.to(device, dtype=torch.float32, non_blocking=True)
    with autocast_context(device, amp_dtype):
        logits = model(**inputs).float()
        loss = CRITERION(logits, labels)
    return logits, labels, loss


@torch.inference_mode()
def evaluate(model, dataloader, device, amp_dtype='bf16'):
    device = torch.device(device)
    model.eval()
    loss_sum = correct = tp = positives = total = 0
    for batch in dataloader:
        logits, labels, loss = _forward(model, batch, device, amp_dtype)
        pred, truth = logits.sigmoid() >= 0.5, labels.bool()
        total += labels.numel()
        loss_sum += loss * labels.numel()
        correct += (pred == truth).sum()
        tp += (pred & truth).sum()
        positives += pred.sum() + truth.sum()
    if not total:
        raise ValueError('Validation dataloader is empty')
    return {'loss': loss_sum.item() / total, 'accuracy': correct.item() / total,
            'f1': 2 * tp.item() / max(1, positives.item())}


def trainable_state_dict(model):
    return {name: p.detach().cpu() for name, p in model.named_parameters()
            if p.requires_grad}


def load_trainable_checkpoint(model, ckpt_path, device):
    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        missing, extra = sorted(expected - set(state)), sorted(set(state) - expected)
        raise ValueError(f'Checkpoint mismatch: missing={missing}, unexpected={extra}')
    model.load_state_dict(state, strict=False)
    return model.to(device)


def train_method(method, config, train_loader, val_loader, device, epochs=None, save_dir=None):
    cfg = config['training']
    device = torch.device(device)
    epochs = int(cfg['epochs'] if epochs is None else epochs)
    if epochs < 1 or not len(train_loader):
        raise ValueError('Training requires positive epochs and a nonempty dataloader')
    save_dir = Path(config['paths']['checkpoint_dir'] if save_dir is None else save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = save_dir / f'{method}_best.pt'
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model = build_peft_model(method, config).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    counts = count_parameters(model)
    lr = float(cfg['lr_by_method'][method])
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=float(cfg['weight_decay']))
    steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(steps * float(cfg['warmup_ratio'])),
        num_training_steps=steps)
    amp_dtype = cfg['amp_dtype']
    patience = int(cfg['patience'])
    history, best = [], None
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = seen = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            _, labels, loss = _forward(model, batch, device, amp_dtype)
            loss.backward()
            nn.utils.clip_grad_norm_(params, float(cfg['max_grad_norm']))
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach() * labels.numel()
            seen += labels.numel()
        val = evaluate(model, val_loader, device, amp_dtype)
        row = {'epoch': epoch, 'train_loss': loss_sum.item() / seen,
               'val_loss': val['loss'], 'val_accuracy': val['accuracy'], 'val_f1': val['f1']}
        history.append(row)
        print(f'[{method}] {epoch}/{epochs} train_loss={row["train_loss"]:.4f} '
              f'val_loss={val["loss"]:.4f} acc={val["accuracy"]:.2%} f1={val["f1"]:.4f}',
              flush=True)
        if best is None or row['val_accuracy'] > best['val_accuracy']:
            best = row
            torch.save(trainable_state_dict(model), checkpoint)
        elif epoch - best['epoch'] >= patience:
            break
    peak = 0.0
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / 1024**2
    elapsed = perf_counter() - start
    return {'method': method, **counts, 'lr': lr, 'best_epoch': best['epoch'],
            'best_val_loss': best['val_loss'], 'best_val_accuracy': best['val_accuracy'],
            'best_val_f1': best['val_f1'], 'train_time_sec': elapsed,
            'peak_vram_mb': peak, 'checkpoint_mb': checkpoint.stat().st_size / 1024**2,
            'checkpoint_path': str(checkpoint), 'history': history}
