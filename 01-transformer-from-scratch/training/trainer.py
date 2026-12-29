import json
import random
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from training.components import (
    EarlyStopCallback, MaskedLabelSmoothingLoss, NoamDecayScheduler,
    TensorBoardLogger,
)


class Trainer:
    def __init__(self, model, config, train_loader, val_loader, device):
        self.config = config
        self.cfg = config['training']
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.directory = Path(config['paths']['checkpoint_dir'])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.accum = int(self.cfg['grad_accum_steps'])
        self.strategy = self.cfg['eval_strategy']
        self.eval_every = int(self.cfg['eval_every_steps'] or 0)
        self.save_every = int(self.cfg['save_every_steps'] or 0)
        if self.accum < 1 or self.strategy not in ('epoch', 'steps'):
            raise ValueError('Invalid grad_accum_steps or eval_strategy')
        if self.strategy == 'steps' and self.eval_every < 1:
            raise ValueError('eval_every_steps must be positive')

        opt = self.cfg['optimizer']
        self.optimizer = Adam(
            self.model.parameters(), lr=float(opt['lr']),
            betas=tuple(map(float, opt['betas'])), eps=float(opt['eps']),
            weight_decay=float(opt['weight_decay']),
        )
        decay = NoamDecayScheduler(config['model']['d_model'],
                                   self.cfg['scheduler']['warmup_steps'])
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=decay)
        self.criterion = MaskedLabelSmoothingLoss(
            pad_idx=model.pad_idx, label_smoothing=self.cfg['label_smoothing']
        ).to(self.device)
        dtype = self.cfg['amp_dtype']
        self.amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16,
                          'fp32': None}[dtype]
        self.scaler = (torch.amp.GradScaler('cuda', enabled=self.device.type == 'cuda')
                       if dtype == 'fp16' else None)
        self.early_stop = EarlyStopCallback(**self.cfg['early_stopping'])
        self.start_epoch = 1
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.history = []
        self.partial = None
        self.elapsed = 0.0
        self.started = None
        if self.cfg.get('resume_from'):
            self._restore(self.cfg['resume_from'])
        self.logger = TensorBoardLogger(config['paths']['log_dir'])

    def _rng(self):
        name, keys, pos, gaussian, cached = np.random.get_state()
        rng = {'python': random.getstate(), 'torch': torch.get_rng_state(),
               'numpy': (name, keys.tolist(), pos, gaussian, cached)}
        if self.device.type == 'cuda':
            rng['cuda'] = torch.cuda.get_rng_state_all()
        for key, obj in [('loader', self.train_loader),
                         ('sampler', getattr(self.train_loader, 'sampler', None))]:
            generator = getattr(obj, 'generator', None)
            if isinstance(generator, torch.Generator):
                rng[key] = generator.get_state()
        return rng

    def _set_rng(self, rng):
        random.setstate(rng['python'])
        torch.set_rng_state(rng['torch'])
        np.random.set_state(rng['numpy'])
        if self.device.type == 'cuda' and 'cuda' in rng:
            torch.cuda.set_rng_state_all(rng['cuda'])
        for key, obj in [('loader', self.train_loader),
                         ('sampler', getattr(self.train_loader, 'sampler', None))]:
            generator = getattr(obj, 'generator', None)
            if key in rng and isinstance(generator, torch.Generator):
                generator.set_state(rng[key])

    def _elapsed(self):
        return self.elapsed + (time.perf_counter() - self.started
                               if self.started is not None else 0.0)

    def save_checkpoint(self, filename, epoch, global_step, best_val_loss):
        path = self.directory / filename
        state = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'epoch': epoch, 'global_step': global_step,
            'best_val_loss': best_val_loss, 'best_epoch': self.best_epoch,
            'config': self.config, 'history': self.history,
            'early_stop_state': vars(self.early_stop).copy(),
            'rng_state': self._rng(), 'partial_epoch': self.partial,
            'elapsed_sec': self._elapsed(),
        }
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save(state, temporary)
        temporary.replace(path)
        return path

    def _save(self, filename, epoch):
        # epoch tracks completed epochs; intra-epoch resume stores the batch cursor separately.
        completed = epoch - 1 if self.partial is not None else epoch
        self.save_checkpoint(filename, completed, self.global_step, self.best_val_loss)

    def _restore(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        saved_model = state.get('config', {}).get('model', {})
        if ('norm_first' in saved_model and
                saved_model['norm_first'] != self.config['model']['norm_first']):
            raise ValueError('Checkpoint norm_first differs from the current model. '
                             'Start a new run when switching between Post-LN and Pre-LN.')
        self.model.load_state_dict(state['model_state_dict'])
        self.optimizer.load_state_dict(state['optimizer_state_dict'])
        self.scheduler.load_state_dict(state['scheduler_state_dict'])
        if self.scaler is not None and state.get('scaler_state_dict'):
            self.scaler.load_state_dict(state['scaler_state_dict'])
        self.start_epoch = state['epoch'] + 1
        self.global_step = state['global_step']
        self.best_val_loss = state['best_val_loss']
        self.best_epoch = state.get('best_epoch', 0)
        self.history = state.get('history', [])
        self.partial = state.get('partial_epoch')
        self.elapsed = state.get('elapsed_sec', 0.0)
        vars(self.early_stop).update(state.get('early_stop_state', {}))
        if 'rng_state' in state:
            self._set_rng(state['rng_state'])

    def _loss(self, batch):
        def move(key):
            return batch[key].to(self.device, non_blocking=True)

        with torch.amp.autocast(self.device.type, dtype=self.amp_dtype,
                                enabled=self.amp_dtype is not None):
            output = self.model(move('encoder_inputs'), move('decoder_inputs'),
                                move('encoder_inputs_mask'))
            return self.criterion(output.logits, move('decoder_labels'))

    def _count(self, batch):
        return int(batch['decoder_labels'].ne(self.model.pad_idx).sum().item())

    def _update(self, group):
        counts = [self._count(batch) for batch in group]
        total = sum(counts)
        if not total:
            raise ValueError('Empty accumulation group')
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for batch, count in zip(group, counts):
            if not count:
                continue
            loss = self._loss(batch)
            loss_sum += loss.detach().item() * count
            weighted = loss * (count / total)
            if self.scaler is not None:
                self.scaler.scale(weighted).backward()
            else:
                weighted.backward()
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        clip = self.cfg['max_grad_norm']
        if clip is not None and float(clip) > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(clip))
        lr = self.optimizer.param_groups[0]['lr']
        if self.scaler is not None:
            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() < old_scale:
                return None
        else:
            self.optimizer.step()
        self.scheduler.step()
        self.global_step += 1
        self.logger.log(self.global_step, train_loss=loss_sum / total, lr=lr)
        return loss_sum, total

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        loss_sum, tokens = 0.0, 0
        try:
            for batch in self.val_loader:
                count = self._count(batch)
                if count:
                    loss_sum += self._loss(batch).item() * count
                    tokens += count
        finally:
            self.model.train()
        if not tokens:
            raise ValueError('Validation set contains no valid tokens')
        return loss_sum / tokens

    def _evaluate(self, epoch, progress):
        val_loss = self.validate()
        train_loss = progress['loss_sum'] / progress['tokens']
        if not np.isfinite(val_loss):
            raise FloatingPointError('Non-finite validation loss')
        record = {'epoch': epoch, 'global_step': self.global_step,
                  'train_loss': train_loss, 'val_loss': val_loss}
        self.history.append(record)
        self.logger.log(self.global_step, val_loss=val_loss, epoch_train_loss=train_loss)
        print(json.dumps(record), flush=True)
        stop = self.early_stop(val_loss)
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_epoch = epoch
            self._save('best.ckpt', epoch)
        return stop

    def _epoch_iterator(self):
        if self.partial is None:
            self.partial = {'batches': 0, 'tokens': 0, 'loss_sum': 0.0,
                            'start_rng': self._rng()}
            return iter(self.train_loader)
        current_rng = self._rng()
        self._set_rng(self.partial['start_rng'])
        iterator = iter(self.train_loader)
        for _ in range(self.partial['batches']):
            next(iterator)
        self._set_rng(current_rng)
        return iterator

    def train(self):
        self.started = time.perf_counter()
        epochs = int(self.cfg['epochs'])
        stop = False
        try:
            for epoch in range(self.start_epoch, epochs + 1):
                self.model.train()
                iterator = self._epoch_iterator()
                progress = self.partial
                batch_count = len(self.train_loader)
                while True:
                    group = list(islice(iterator, self.accum))
                    if not group:
                        break
                    result = self._update(group)
                    progress['batches'] += len(group)
                    if progress['batches'] == batch_count:
                        self.partial = None
                    if result is None:
                        continue
                    progress['loss_sum'] += result[0]
                    progress['tokens'] += result[1]
                    if self.strategy == 'steps' and self.global_step % self.eval_every == 0:
                        stop = self._evaluate(epoch, progress)
                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        self._save('last.ckpt', epoch)
                    if stop:
                        break
                if not progress['tokens']:
                    raise RuntimeError('No successful optimizer update in this epoch')
                if not stop:
                    self.partial = None
                    final_pending = (epoch == epochs and (not self.history or
                                     self.history[-1]['global_step'] != self.global_step))
                    if self.strategy == 'epoch' or final_pending:
                        stop = self._evaluate(epoch, progress)
                self._save('last.ckpt', epoch)
                if stop:
                    break
            summary = {'history': self.history, 'best_val_loss': self.best_val_loss,
                       'best_epoch': self.best_epoch, 'total_steps': self.global_step,
                       'elapsed_sec': self._elapsed(), 'early_stopped': bool(stop),
                       'norm_first': self.config['model']['norm_first'],
                       'dropout': self.config['model']['dropout'],
                       'weight_decay': self.optimizer.param_groups[0]['weight_decay'],
                       'warmup_steps': self.cfg['scheduler']['warmup_steps']}
            if not np.isfinite(self.best_val_loss):
                raise RuntimeError('No validation result available')
            (self.directory / 'training_summary.json').write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
                encoding='utf-8')
            return summary
        finally:
            self.logger.close()

    fit = train
