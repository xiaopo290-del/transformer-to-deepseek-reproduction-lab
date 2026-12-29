import argparse
from pathlib import Path

import torch

from data.corpus import WordTokenizer
from models.deepseek_v3 import DeepSeekV3Transformer, ModelArgs
from training.trainer import cached_decode, compare_decode, load_config


def main():
    parser = argparse.ArgumentParser(description='Generate text with cached DeepSeek-V3 MLA')
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--prompts', nargs='+', default=['The world', 'I think'])
    parser.add_argument('--max_new_tokens', type=int, default=32)
    parser.add_argument('--temperature', type=float, default=0.)
    parser.add_argument('--attn_impl', choices=['absorb', 'naive'], default='absorb')
    parser.add_argument('--verify_equivalence', action='store_true')
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature < 0:
        parser.error('max_new_tokens must be positive and temperature nonnegative')
    config, device = load_config(args.config)
    paths = config['paths']
    ckpt_path = args.checkpoint or Path(paths['checkpoint_dir']) / 'deepseek_v3_best.pt'
    tok_path = args.tokenizer or Path(paths['output_dir']) / 'tokenizer.json'
    tokenizer = WordTokenizer.load(tok_path)
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model_args = checkpoint['model_args']
    if model_args['vocab_size'] != len(tokenizer):
        raise ValueError('Checkpoint and tokenizer vocabulary sizes differ')
    model = DeepSeekV3Transformer(ModelArgs(**model_args))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()
    limit = model_args.get('max_seq_len', config['data']['seq_len'])
    for text in args.prompts:
        prompt = torch.tensor([tokenizer.encode(text, add_bos=True)], device=device)
        steps = min(args.max_new_tokens, limit - prompt.size(1) + 1)
        if steps < 1:
            parser.error(f'Prompt exceeds the cache capacity of {limit} tokens')
        print(f'Prompt: {text}')
        if args.verify_equivalence:
            ids, result = compare_decode(model, prompt, steps, tokenizer.eos_id)
            print(f"max_logit_diff={result['max_diff']:.8g} naive={result['naive_ms']:.3f} ms "
                  f"absorb={result['absorb_ms']:.3f} ms tokens_equal={result['tokens_equal']}")
            if not result['tokens_equal']:
                raise AssertionError('Naive and absorb greedy token IDs differ')
        if not args.verify_equivalence or args.temperature > 0:
            ids, _, _ = cached_decode(model, prompt, steps, args.attn_impl,
                                      args.temperature, tokenizer.eos_id)
        print(f'Output: {tokenizer.decode(ids[0].tolist())}\n')


if __name__ == '__main__':
    main()
