"""Record paired inputs and state at the start of each training segment."""
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from mmengine.hooks import Hook
from mmseg.registry import HOOKS


def digest(items):
    h = hashlib.sha256()
    for name, value in items:
        h.update(str((name, tuple(value.shape), str(value.dtype))).encode())
        h.update(value.detach().cpu().contiguous().numpy().data)
    return h.hexdigest()


def data_digest(batch):
    def tensors():
        pairs = batch.items() if 'source_data' in batch else [('source_data', batch)]
        for domain, pack in sorted(pairs):
            for pos, (image, sample) in enumerate(zip(pack['inputs'], pack['data_samples'])):
                labeled = 'gt_sem_seg' in sample
                if labeled != (domain == 'source_data'):
                    raise ValueError(f'Bad label boundary: {domain}')
                yield (domain, pos, sample.img_path), image
                if labeled:
                    yield ('mask', pos), sample.gt_sem_seg.data
    return digest(tensors())


@HOOKS.register_module()
class PairedOEMHook(Hook):
    priority = 'BELOW_NORMAL'

    def before_train(self, runner):
        model = runner.model
        self.start = runner.iter
        self.uda = hasattr(model, 'ema_model')
        self.dest = Path(runner.work_dir) / f'pair_{self.start}.json'
        # Retain the cumulative input digest on genuine interrupted-run resumes.
        previous = getattr(self, 'previous', {})
        self.stream = previous.get('stream_sha256', '')
        opt = runner.optim_wrapper.optimizer
        trainable = {id(p) for p in model.parameters() if p.requires_grad}
        members = {id(p) for g in opt.param_groups for p in g['params']}
        if trainable != members or runner.param_schedulers[0].end != 20000:
            raise RuntimeError('Optimizer or LR horizon mismatch')
        if self.uda and self.start and not any(k.startswith('ema_model.') for k in self.keys):
            raise RuntimeError('Missing EMA state on resume')
        if self.start and not opt.state:
            raise RuntimeError('Optimizer was not restored')
        def common():
            for k, p in model.named_parameters():
                if 'mosaic_mixers.' in k:
                    continue
                if p.requires_grad or (k.startswith('ema_model.') and (
                        'decode_head.' in k or any(t in k for t in model.backbone.save_key))):
                    yield k, p
        self.audit = dict(start=self.start, end=runner.max_iters, seed=runner.cfg.randomness.seed,
                          restored_from=runner.cfg.get('load_from'),
                          common_sha256=digest(common()),
                          mixer_sha256=digest((k, p) for k, p in model.named_parameters()
                                              if 'mosaic_mixers.' in k and 'mosaic_energy_gain' not in k),
                          optimizer_entries=len(opt.state), lr=opt.param_groups[0]['lr'],
                          scheduler_end=runner.param_schedulers[0].end, prefix=[], mix_steps=previous.get('mix_steps', 0),
                          step=self.start, stream_sha256='')
        self.save()

    def after_load_checkpoint(self, runner, checkpoint):
        self.keys = set(checkpoint['state_dict'])
        self.previous = checkpoint.get('paired_progress', {})

    def before_save_checkpoint(self, runner, checkpoint):
        checkpoint['paired_progress'] = {k: self.audit[k] for k in ('stream_sha256', 'mix_steps')}

    def save(self):
        tmp = self.dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.audit, indent=2, allow_nan=False) + '\n')
        tmp.replace(self.dest)

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        seed = (runner.cfg.randomness.seed + 9173 + 1000003 * batch_idx) % 2**32
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.batch = data_digest(data_batch)
        self.stream = hashlib.sha256((self.stream + self.batch).encode()).hexdigest()

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        loss = float(outputs['loss'])
        if not math.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at step {batch_idx + 1}')
        mix = any(k.startswith('mix_decode.loss') for k in outputs)
        if mix != (self.uda and batch_idx > runner.model.pseudo_label_start_iter):
            raise RuntimeError('Incorrect warmup or mixing schedule')
        if mix and hasattr(runner.model, 'evidence_mode') and 'removed_cls_weight' not in outputs:
            raise RuntimeError('Missing class weights')
        self.audit['mix_steps'] += int(mix)
        step = batch_idx + 1
        self.audit.update(step=step, stream_sha256=self.stream)
        if len(self.audit['prefix']) < 6:
            self.audit['prefix'].append(dict(step=step, batch_sha256=self.batch, loss=loss, mix=mix))
        if step <= self.start + 6 or step % 250 == 0 or step == runner.max_iters:
            self.save()
