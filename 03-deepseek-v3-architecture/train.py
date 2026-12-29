import argparse
from pathlib import Path

from data.corpus import build_lm_dataloaders
from models.deepseek_v3 import DeepSeekV3Transformer, ModelArgs
from training.trainer import load_config, train_deepseek_v3


def main():
    parser = argparse.ArgumentParser(description='Train DeepSeek-V3 on an English corpus')
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--bias_gamma', type=float)
    args = parser.parse_args()
    config, device = load_config(args.config)
    train, val, test, tokenizer = build_lm_dataloaders(config)
    tokenizer.save(Path(config['paths']['output_dir']) / 'tokenizer.json')
    config['model']['vocab_size'] = len(tokenizer)
    model = DeepSeekV3Transformer(ModelArgs(**config['model']))
    active, total = model.count_active_and_total_params()
    print(f'Device={device} vocabulary={len(tokenizer)} active={active:,} total={total:,}')
    train_deepseek_v3(model, train, val, test, config, device,
                      epochs=args.epochs, bias_gamma=args.bias_gamma)


if __name__ == '__main__':
    main()
