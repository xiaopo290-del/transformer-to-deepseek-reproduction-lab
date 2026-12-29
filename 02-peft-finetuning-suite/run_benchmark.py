"""Run the SST-2 PEFT benchmark and generate comparison reports."""
import argparse
import gc
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import RandomSampler

from data.sst2 import build_dataloaders
from models.peft_methods import ALL_METHODS
from training.engine import train_method
from utils.common import get_device, load_config, set_seed


def write_reports(results, output_dir):
    summary = json.dumps(results, ensure_ascii=False, indent=2)
    (output_dir / 'benchmark_summary.json').write_text(summary + '\n', encoding='utf-8')
    lines = [
        '# SST-2 PEFT Benchmark', '',
        '| Method | Trainable / Total | Ratio | Best Epoch | Val Loss | Val Accuracy | F1 | Time (s) | Peak VRAM (MB) | Checkpoint (MB) |',
        '|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in results:
        lines.append(
            f'| {r["method"]} | {r["trainable"]:,} / {r["total"]:,} | {r["ratio"]:.4%} '
            f'| {r["best_epoch"]} | {r["best_val_loss"]:.4f} | {r["best_val_accuracy"]:.2%} '
            f'| {r["best_val_f1"]:.4f} | {r["train_time_sec"]:.2f} '
            f'| {r["peak_vram_mb"]:.1f} | {r["checkpoint_mb"]:.4f} |')
    (output_dir / 'comparison_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def plot_comparison(results, output_dir):
    names = [r['method'] for r in results]
    ratios = [100 * r['ratio'] for r in results]
    scores = [100 * r['best_val_accuracy'] for r in results]
    colors = [plt.get_cmap('tab10')(ALL_METHODS.index(name)) for name in names]
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.8), constrained_layout=True)
    left.set_xscale('log')
    for name, x, y, color in zip(names, ratios, scores, colors):
        left.scatter(x, y, s=75, color=color, label=name, zorder=3)
    frontier = []
    for x, y in sorted(zip(ratios, scores), key=lambda p: (p[0], -p[1])):
        if not frontier or y > frontier[-1][1]:
            frontier.append((x, y))
    left.plot(*zip(*frontier), '--o', color='0.35', markerfacecolor='none',
              markersize=13, linewidth=1.3, label='Pareto frontier')
    left.set(title='Parameter Efficiency', xlabel='Trainable Ratio (%)',
             ylabel='Val Accuracy (%)')
    left.grid(True, which='both', alpha=0.2)
    left.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
    bars = right.bar(names, scores, color=colors, width=0.72)
    right.bar_label(bars, fmt='%.2f', padding=3, fontsize=9)
    right.set(title='SST-2 Validation Accuracy', ylabel='Val Accuracy (%)', ylim=(0, 106))
    right.tick_params(axis='x', labelrotation=35)
    right.set_axisbelow(True)
    right.grid(axis='y', alpha=0.2)
    fig.savefig(output_dir / 'peft_comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--methods', default=','.join(ALL_METHODS), help='Comma-separated methods')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--max_train_samples', type=int)
    args = parser.parse_args()
    methods = [m.strip() for m in args.methods.split(',')]
    if any(m not in ALL_METHODS for m in methods) or len(set(methods)) != len(methods):
        parser.error(f'Choose distinct methods from {", ".join(ALL_METHODS)}')
    if any(v is not None and v < 1 for v in (args.epochs, args.max_train_samples)):
        parser.error('Epochs and max_train_samples must be positive')
    config = load_config(args.config)
    device = get_device(config['device'])
    output_dir = Path(config['paths']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config['seed'])
    train_loader, val_loader, _ = build_dataloaders(
        config, max_train_samples=args.max_train_samples)
    print(f'Device={device} train={len(train_loader.dataset)} val={len(val_loader.dataset)}')
    results = []
    for index, method in enumerate(methods, 1):
        print(f'\n[{index}/{len(methods)}] {method}', flush=True)
        set_seed(config['seed'])
        # Isolate shuffled sample order from method-specific model initialization.
        if isinstance(train_loader.sampler, RandomSampler):
            train_loader.sampler.generator = torch.Generator().manual_seed(config['seed'])
        result = train_method(method, config, train_loader, val_loader, device,
                              epochs=args.epochs, save_dir=config['paths']['checkpoint_dir'])
        result.update(seed=config['seed'], train_samples=len(train_loader.dataset),
                      val_samples=len(val_loader.dataset))
        results.append(result)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        write_reports(results, output_dir)
    plot_comparison(results, output_dir)
    print(f'Benchmark reports saved to {output_dir}')


if __name__ == '__main__':
    main()
