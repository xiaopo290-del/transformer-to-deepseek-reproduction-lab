import argparse
import sys
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.pipeline import build_dataloader
from evaluation.decoder import greedy_decode
from models.transformer import TransformerModel
from training.components import MaskedLabelSmoothingLoss
from utils.common import get_device, load_config, set_seed


def copy_batch(config):
    model = config['model']
    model.update(vocab_size=64, d_model=128, num_heads=4,
                 num_encoder_layers=2, num_decoder_layers=2,
                 dim_feedforward=256, max_position_embeddings=32)
    data = config['data']
    data['max_length'] = model['max_position_embeddings']
    special = data['special_tokens']
    pad = special['pad_idx']
    bos = torch.tensor([special['bos_idx']], dtype=torch.long)
    eos = torch.tensor([special['eos_idx']], dtype=torch.long)
    lengths = torch.randint(6, 16, (32,)).tolist()
    sequences = [torch.randint(4, model['vocab_size'], (length,)) for length in lengths]
    source = sequences
    if data['add_bos_eos_to_encoder']:
        source = [torch.cat((bos, seq, eos)) for seq in sequences]

    def padded(rows):
        return pad_sequence(rows, batch_first=True, padding_value=pad)

    encoder = padded(source)
    return {
        'encoder_inputs': encoder,
        'encoder_inputs_mask': encoder.eq(pad).float(),
        'decoder_inputs': padded([torch.cat((bos, seq)) for seq in sequences]),
        'decoder_labels': padded([torch.cat((seq, eos)) for seq in sequences]),
    }


def real_batch(config):
    loader = build_dataloader(config, mode='train')
    batch = next(iter(loader))
    return {key: value[:32] for key, value in batch.items()}


def run_overfit(config, mode, steps):
    if steps < 1:
        raise ValueError('steps must be positive')
    if mode not in ('copy_task', 'real_subset'):
        raise ValueError(f'Unknown overfit mode: {mode}')
    set_seed(config['seed'])
    device = get_device(config['device'])
    config['model'].update(dropout=0.0, attn_dropout=0.0, ffn_inner_dropout=0.0)
    config['training']['label_smoothing'] = 0.0
    real = mode == 'real_subset'
    batch = real_batch(config) if real else copy_batch(config)
    model = TransformerModel(config).to(device)
    src, src_mask, dec, labels = [batch[key].to(device) for key in (
        'encoder_inputs', 'encoder_inputs_mask', 'decoder_inputs', 'decoder_labels')]
    special = config['data']['special_tokens']
    pad = special['pad_idx']
    criterion = MaskedLabelSmoothingLoss(pad_idx=pad, label_smoothing=0.0).to(device)
    opt = config['training']['optimizer']
    # Disable weight decay during fixed mini-batch overfit sanity checks.
    base_lr = 3e-4 if real else 1e-3
    warmup_steps = 30 if real else 0
    optimizer = torch.optim.Adam(model.parameters(), lr=base_lr,
                                 betas=tuple(map(float, opt['betas'])),
                                 eps=float(opt['eps']), weight_decay=0.0)
    model.train()
    for step in range(1, steps + 1):
        if warmup_steps:
            lr = base_lr * min(step / warmup_steps, 1.0)
            for group in optimizer.param_groups:
                group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(src, dec, src_mask).logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at step {step}')
        loss.backward()
        if real:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step == warmup_steps or step % max(1, steps // 10) == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f'step={step}/{steps} lr={lr:.6g} loss={loss.item():.6f}', flush=True)

    model.eval()
    with torch.inference_mode():
        final_loss = criterion(model(src, dec, src_mask).logits, labels).item()
        predicted, _ = greedy_decode(
            model, src, src_mask, special['bos_idx'], special['eos_idx'],
            pad, labels.size(1) + 1)
        aligned = torch.full_like(labels, pad)
        aligned[:, :predicted.size(1)] = predicted
        valid = labels.ne(pad)
        accuracy = ((aligned == labels) & valid).sum().item() / valid.sum().item()
    print(f'mode={mode} final_loss={final_loss:.6f} greedy_token_accuracy={accuracy:.2%}')
    if not (final_loss < 0.05 and accuracy > 0.95):
        raise AssertionError(f'Overfit failed: loss={final_loss:.6f}, accuracy={accuracy:.2%}')
    return final_loss, accuracy


def test_copy_task():
    run_overfit(load_config(str(ROOT / 'configs' / 'base.yaml')), 'copy_task', 200)


def main():
    parser = argparse.ArgumentParser(description='Stage 2 overfit verification')
    parser.add_argument('--mode', choices=('copy_task', 'real_subset'), default='copy_task')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--config', default='configs/base.yaml')
    args = parser.parse_args()
    run_overfit(load_config(args.config), args.mode, args.steps)


if __name__ == '__main__':
    main()
