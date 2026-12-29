import argparse
import json
import re
from itertools import islice, zip_longest
from pathlib import Path

import torch
from sacremoses import MosesDetokenizer

from evaluation.decoder import (decode_batch, decode_text, encode_sources,
                                load_inference_model)
from evaluation.metrics import compute_bleu_metrics
from utils.common import get_device, load_config, set_seed


def aligned_rows(config, limit):
    paths = config['paths']
    processed = Path(paths['processed_dir'])
    raw_target = Path(paths['raw_data_dir']) / ('test.' + config['data']['tgt_lang'])
    with (processed / 'test_src.bpe').open(encoding='utf-8') as sources, \
            raw_target.open(encoding='utf-8') as raw, \
            (processed / 'test_trg.cut.txt').open(encoding='utf-8') as tokenized:
        rows = zip_longest(sources, raw, tokenized)
        for line, row in enumerate(islice(rows, limit), 1):
            if any(value is None for value in row):
                raise ValueError(f'Test files have different line counts at line {line}')
            src, ref, ref_tok = (value.strip() for value in row)
            if not src:
                raise ValueError(f'Empty source at test line {line}')
            yield src, ref.lower(), ref_tok.lower()


@torch.inference_mode()
def evaluate(config, checkpoint, device, strategy, batch_size, max_samples=None):
    model, tokenizer = load_inference_model(config, checkpoint, device)
    detokenizer = MosesDetokenizer(lang=config['data']['tgt_lang'])
    rows = iter(aligned_rows(config, max_samples))
    detok_hyps, detok_refs, tok_hyps, tok_refs, samples = [], [], [], [], []
    while True:
        batch = list(islice(rows, batch_size))
        if not batch:
            break
        source_tokens = [src.split() for src, _, _ in batch]
        ids, mask = encode_sources(tokenizer, source_tokens, config, device)
        generated, output = decode_batch(model, tokenizer, config, ids, mask, strategy)
        del output
        for prediction, (src, reference, reference_tok) in zip(generated.tolist(), batch):
            hyp_tok = decode_text(tokenizer, prediction).lower()
            hypothesis = detokenizer.detokenize(hyp_tok.split()).lower()
            detok_hyps.append(hypothesis)
            detok_refs.append(reference)
            tok_hyps.append(hyp_tok)
            tok_refs.append(reference_tok)
            if len(samples) < 10:
                samples.append({'src': re.sub(r'@@(?: |$)', '', src), 'ref': reference,
                                'hyp': hypothesis, 'ref_tok': reference_tok,
                                'hyp_tok': hyp_tok})
        print(f'\rDecoded {len(detok_hyps)} sentences', end='', flush=True)
    print()
    return {
        'decode_strategy': strategy,
        'num_samples': len(detok_hyps),
        'detok_lower': compute_bleu_metrics(detok_hyps, detok_refs),
        'tok_lower': compute_bleu_metrics(tok_hyps, tok_refs, is_tokenized=True),
        'samples': samples,
    }


def main():
    parser = argparse.ArgumentParser(description='Autoregressive test-set BLEU evaluation')
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--checkpoint')
    parser.add_argument('--output')
    parser.add_argument('--decode-strategy', choices=('greedy', 'beam'))
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--max-samples', type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    inference = config['inference']
    strategy = args.decode_strategy or inference['decode_strategy']
    batch_size = args.batch_size if args.batch_size is not None else inference['eval_batch_size']
    if batch_size < 1 or (args.max_samples is not None and args.max_samples < 1):
        parser.error('Batch size and sample limit must be positive')
    set_seed(config['seed'])
    device = get_device(config['device'])
    results = evaluate(config, args.checkpoint, device, strategy, batch_size, args.max_samples)
    output = (Path(args.output) if args.output else
              Path(config['paths']['checkpoint_dir']) / 'eval_results.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)
    output.write_text(payload, encoding='utf-8')
    print(payload)


if __name__ == '__main__':
    main()
