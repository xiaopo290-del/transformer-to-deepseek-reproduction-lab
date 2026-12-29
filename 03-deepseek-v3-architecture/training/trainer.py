import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml


def load_config(path):
    with Path(path).open(encoding='utf-8') as f:
        config = yaml.safe_load(f)
    torch.manual_seed(config['seed'])
    device = torch.device(config['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        device = torch.device('cpu')
    return config, device


def _load_stats(counts):
    values = counts.float()
    return dict(cv=float(values.std(unbiased=False) / values.mean().clamp_min(1e-12)),
                min_count=int(counts.min()), max_count=int(counts.max()),
                active_experts=int((counts > 0).sum()))


def _epoch(model, loader, device, amp_dtype, optimizer=None, scheduler=None, gamma=0., clip=1.):
    training = optimizer is not None
    model.train(training)
    amp = device.type == 'cuda' and amp_dtype == 'bf16'
    loss_sum, tokens, counts = 0., 0, {}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss_sum = loss_sum + loss.detach() * y.numel()
        tokens += y.numel()
        for i, layer in enumerate(model.layers):
            hits = getattr(layer.ffn, 'last_expert_counts', None)
            if hits is not None:
                counts[i] = counts.get(i, 0) + hits.detach()
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            if gamma > 0:
                with torch.no_grad():
                    model.update_moe_biases(gamma)
            scheduler.step()
    if not tokens:
        raise ValueError('Empty language model loader')
    avg = float(loss_sum) / tokens
    if not math.isfinite(avg):
        raise FloatingPointError('Non-finite language model loss')
    loads = torch.stack(list(counts.values())).cpu()
    total = loads.sum(0)
    stats = {'layers': {i: _load_stats(c) for i, c in zip(counts, loads)},
             'global': _load_stats(total), 'expert_counts_sum': total.tolist()}
    return {'loss': avg, 'ppl': math.exp(avg), 'moe_stats': stats}


@torch.no_grad()
def evaluate_lm(model, loader, device, amp_dtype='bf16'):
    return _epoch(model, loader, torch.device(device), amp_dtype)


@torch.no_grad()
def cached_decode(model, prompt, steps, mode, temperature=0., eos_id=None):
    model.eval()
    model.set_attn_impl(mode)
    model.reset_kv_cache()
    ids, start, trace = prompt, 0, []
    if ids.is_cuda:
        torch.cuda.synchronize(ids.device)
    begin = time.perf_counter()
    for _ in range(steps):
        logits = model(ids[:, start:], start_pos=start, use_cache=True)[:, -1].float()
        trace.append(logits)
        start = ids.size(1)
        token = (logits.argmax(-1, keepdim=True) if temperature == 0 else
                 torch.multinomial((logits / temperature).softmax(-1), 1))
        ids = torch.cat((ids, token), dim=1)
        if eos_id is not None and token.item() == eos_id:
            break
    if ids.is_cuda:
        torch.cuda.synchronize(ids.device)
    elapsed = (time.perf_counter() - begin) * 1000
    return ids, torch.cat(trace, dim=0), elapsed


def compare_decode(model, prompt, steps, eos_id=None):
    for mode in ('naive', 'absorb'):
        cached_decode(model, prompt, min(2, steps), mode)
    a, la, ta = cached_decode(model, prompt, steps, 'naive', eos_id=eos_id)
    b, lb, tb = cached_decode(model, prompt, steps, 'absorb', eos_id=eos_id)
    n = min(len(la), len(lb))
    # Compare logits only while both implementations have identical input prefixes.
    mismatch = (la[:n].argmax(-1) != lb[:n].argmax(-1)).nonzero()
    if mismatch.numel():
        n = int(mismatch[0, 0]) + 1
    return a, dict(max_diff=float((la[:n] - lb[:n]).abs().max()), naive_ms=ta,
                   absorb_ms=tb, tokens_equal=torch.equal(a, b), compared_steps=n)


def _plot(history, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))
    epochs = [r['epoch'] for r in history]
    for split in ('train', 'val'):
        left.plot(epochs, [r[split + '_ppl'] for r in history], 'o-', label=split.title())
    left.set(title='Perplexity convergence', xlabel='Epoch', ylabel='Perplexity (PPL)')
    left.grid(alpha=0.25)
    left.legend()
    last = history[-1]
    counts = last['expert_counts_sum']
    experts = range(len(counts))
    right.bar(experts, counts, color='steelblue')
    right.axhline(sum(counts) / len(counts), color='tomato', ls='--', label='Ideal load')
    right.set(title=f"Final epoch expert load (CV = {last['moe_global_cv']:.4f})",
              xlabel='Expert ID', ylabel='Routed tokens', xticks=list(experts))
    right.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train_deepseek_v3(model, train_loader, val_loader, test_loader, config, device,
                      epochs=None, bias_gamma=None):
    cfg, paths = config['training'], config['paths']
    device = torch.device(device)
    model.to(device)
    epochs = int(cfg['epochs'] if epochs is None else epochs)
    gamma = float(cfg['bias_update_gamma'] if bias_gamma is None else bias_gamma)
    if epochs < 1 or gamma < 0:
        raise ValueError('epochs must be positive and bias_gamma nonnegative')
    out = Path(paths['output_dir'])
    best_path = Path(paths['checkpoint_dir']) / 'deepseek_v3_best.pt'
    for directory in (out, best_path.parent):
        directory.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg['lr']),
                                  weight_decay=float(cfg['weight_decay']))
    steps = epochs * len(train_loader)
    warmup = int(steps * float(cfg['warmup_ratio']))

    def scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    history, best, best_epoch = [], float('inf'), 0
    amp = cfg['amp_dtype']
    for epoch in range(1, epochs + 1):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        train = _epoch(model, train_loader, device, amp, optimizer, scheduler, gamma,
                       float(cfg['max_grad_norm']))
        val = evaluate_lm(model, val_loader, device, amp)
        stats = train['moe_stats']
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0.
        row = dict(epoch=epoch, train_loss=train['loss'], train_ppl=train['ppl'],
                   val_loss=val['loss'], val_ppl=val['ppl'], peak_vram_mb=peak,
                   moe_global_cv=stats['global']['cv'],
                   moe_active_experts=stats['global']['active_experts'],
                   expert_counts_sum=stats['expert_counts_sum'])
        history.append(row)
        print(json.dumps(row), flush=True)
        if val['ppl'] < best:
            best, best_epoch = val['ppl'], epoch
            torch.save(dict(model_state_dict=model.state_dict(), model_args=dict(config['model']),
                            val_ppl=best, epoch=epoch), best_path)
    del optimizer, scheduler
    checkpoint = torch.load(best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    test = evaluate_lm(model, test_loader, device, amp)
    sample = next(iter(test_loader))[0][:1].to(device)
    width = min(8, sample.size(1))
    _, benchmark = compare_decode(model, sample[:, :width], min(32, sample.size(1) - width + 1))
    model.reset_kv_cache()
    summary = dict(history=history, best_epoch=best_epoch, best_val_ppl=best,
                   bias_gamma=gamma, test_loss=test['loss'], test_ppl=test['ppl'],
                   peak_vram_mb=max(r['peak_vram_mb'] for r in history), decode_benchmark=benchmark)
    (out / 'train_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    _plot(history, out / 'deepseek_v3_training.png')
    print(json.dumps({k: v for k, v in summary.items() if k != 'history'}))
    return summary
