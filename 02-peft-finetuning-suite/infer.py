"""Predict SST-2 sentiment from a trainable-only checkpoint."""
import argparse
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

from models.peft_methods import ALL_METHODS, LoRALayer, build_peft_model
from training.engine import autocast_context, load_trainable_checkpoint
from utils.common import get_device, load_config, set_seed


@torch.inference_mode()
def predict(model, tokenizer, texts, config, device):
    for text in texts:
        encoded = tokenizer(text, truncation=True, max_length=config['data']['max_length'],
                            return_tensors='pt', return_token_type_ids=True)
        inputs = {k: v.to(device) for k, v in encoded.items()}
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = perf_counter()
        with autocast_context(device, config['training']['amp_dtype']):
            logits = model(**inputs).float()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed_ms = (perf_counter() - start) * 1000
        probability = logits.sigmoid().item()
        sentiment = 'POSITIVE' if probability >= 0.5 else 'NEGATIVE'
        print(f'{text!r}\t{sentiment}\tP(positive)={probability:.6f}\t'
              f'logit={logits.item():.6f}\tforward={elapsed_ms:.3f} ms')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--method', choices=ALL_METHODS, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--texts', nargs='+', required=True)
    parser.add_argument('--merge_lora', action='store_true')
    args = parser.parse_args()
    if args.merge_lora and args.method != 'lora':
        parser.error('--merge_lora requires --method lora')
    config = load_config(args.config)
    set_seed(config['seed'])
    device = get_device(config['device'])
    checkpoint = args.checkpoint or Path(config['paths']['checkpoint_dir']) / f'{args.method}_best.pt'
    if not checkpoint.is_file():
        parser.error(f'Checkpoint not found: {checkpoint}')
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    model = build_peft_model(args.method, config)
    model = load_trainable_checkpoint(model, checkpoint, device).eval()
    if args.merge_lora:
        layers = [layer for layer in model.modules() if isinstance(layer, LoRALayer)]
        if not layers:
            raise RuntimeError('No LoRALayer found in the model')
        with torch.no_grad():
            for layer in layers:
                layer.merge_weights()
        print(f'Merged {len(layers)} LoRA layers')
    predict(model, tokenizer, args.texts, config, device)


if __name__ == '__main__':
    main()
