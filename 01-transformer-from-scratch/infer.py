import argparse

from evaluation.decoder import Translator, load_inference_model
from utils.common import get_device, load_config, set_seed


def main():
    parser = argparse.ArgumentParser(description='Translate text and export attention maps')
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--checkpoint',
                        help='Checkpoint matching the model configuration, defaults to best.ckpt')
    parser.add_argument('--text', required=True)
    parser.add_argument('--decode-strategy', choices=('greedy', 'beam'))
    parser.add_argument('--save-attn', metavar='PNG')
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config['seed'])
    device = get_device(config['device'])
    model, tokenizer = load_inference_model(config, args.checkpoint, device)
    translator = Translator(model, tokenizer, config, device)
    result = translator.translate(args.text, decode_strategy=args.decode_strategy,
                                  return_details=bool(args.save_attn))
    if args.save_attn:
        translation, details = result
        path = translator.save_attention_heatmap(args.save_attn, **details)
        print(translation)
        print(f'Attention PNG saved to {path}')
    else:
        print(result)


if __name__ == '__main__':
    main()
