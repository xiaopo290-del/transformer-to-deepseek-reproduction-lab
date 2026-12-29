import argparse
import json
from pathlib import Path

from data.pipeline import build_dataloader
from models.transformer import TransformerModel
from training.trainer import Trainer
from utils.common import get_device, load_config, set_seed


def main():
    parser = argparse.ArgumentParser(description='Train the translation Transformer')
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--resume', nargs='?', const='', metavar='CHECKPOINT',
                        help='Resume a checkpoint with matching norm_first settings')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--run-preprocess', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    training = config['training']
    if args.resume is not None:
        training['resume_from'] = args.resume or str(
            Path(config['paths']['checkpoint_dir']) / 'last.ckpt')
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error('--epochs must be positive')
        training['epochs'] = args.epochs
    set_seed(config['seed'])
    device = get_device(config['device'])
    if args.run_preprocess:
        from data.preprocess import preprocess
        preprocess(config)
    train_loader = build_dataloader(config, mode='train')
    val_loader = build_dataloader(config, mode='val',
                                  tokenizer=train_loader.dataset.tokenizer)
    model = TransformerModel(config)
    print(json.dumps({
        'device': str(device),
        'norm_first': config['model']['norm_first'],
        'dropout': config['model']['dropout'],
        'weight_decay': training['optimizer']['weight_decay'],
        'warmup_steps': training['scheduler']['warmup_steps'],
        'resume_from': training.get('resume_from'),
    }), flush=True)
    trainer = Trainer(model, config, train_loader, val_loader, device)
    summary = trainer.train()
    print(json.dumps({key: value for key, value in summary.items() if key != 'history'},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
