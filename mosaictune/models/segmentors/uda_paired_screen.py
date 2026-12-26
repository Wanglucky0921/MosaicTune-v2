"""Shared-warmup U→R controls. Existing benchmarks are not modified."""
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from mmseg.registry import DATASETS, HOOKS, MODELS
from torch.utils.data import get_worker_info

from ...hooks.flair_runtime import FLAIRRuntimeHook
from .my_DANet import DACS_encoder_decoder
from .uda_padding_screen import MosaicPaddingScreenDACS


@DATASETS.register_module()
class MatchedUDASourceStream:
    """Stable source indices/augmentation with or without a target reader."""
    def __init__(self, source_dataset, paired_length, target_dataset=None, aug_seed=0):
        self.source_dataset = DATASETS.build(source_dataset)
        self.target_dataset = DATASETS.build(target_dataset) if target_dataset is not None else None
        self.paired_length = int(paired_length)
        self.aug_seed = int(aug_seed)
        self.target_calls = 0
        sizes = [len(self.source_dataset)]
        if self.target_dataset is not None:
            sizes.append(len(self.target_dataset))
            if self.target_dataset.data_prefix.get('seg_map_path'):
                raise ValueError('Paired target reader must not have annotation paths')
        if min(sizes) < 1 or max(sizes) > self.paired_length:
            raise ValueError('Invalid source/target dataset length for matched stream')

    def __len__(self):
        return self.paired_length

    def __getitem__(self, index):
        source = self.source_dataset[index % len(self.source_dataset)]
        if self.target_dataset is None:
            return {'source_data': source}
        # The target transforms must not consume the source worker's random
        # stream. Same worker/index sequence also matches source-only training.
        py, np_state, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
        worker = get_worker_info()
        worker_slot = worker.id + 1 if worker else 0
        self.target_calls += 1
        seed = (9319 + self.aug_seed * 1000003 + worker_slot * 104729 + self.target_calls * 65537) % 2**32
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            target = self.target_dataset[index % len(self.target_dataset)]
        finally:
            random.setstate(py)
            np.random.set_state(np_state)
            torch.set_rng_state(cpu)
        return {'source_data': source, 'target_data': target}


@MODELS.register_module()
class PairedMosaicDACS(MosaicPaddingScreenDACS):
    def __init__(self, exclude_target_padding=True, warmup_ema=False, **cfg):
        super().__init__(**cfg)
        self.exclude_target_padding = bool(exclude_target_padding)
        self.warmup_ema = bool(warmup_ema)
        if self.warmup_ema and not self.source_only:
            raise ValueError('The common warmup must read only source samples')
        if self.initialize_ema_from_student or self.continuation_iter_offset:
            raise ValueError('Paired arms need true resume; no teacher reset or iteration offset')

    def train_step(self, data, optim_wrapper, iter=None):
        if self.source_only or self.exclude_target_padding:
            logs = super().train_step(data, optim_wrapper, iter=iter)
            if self.warmup_ema:
                self.update_ema(iter)
            return logs
        return DACS_encoder_decoder.train_step(self, data, optim_wrapper, iter=iter)


def _tensor_digest(entries):
    digest = hashlib.sha256()
    for name, value in entries:
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _trainable_state_digest(model):
    # Include every trained weight and its EMA counterpart, including the head.
    # The omitted frozen weights are validated against the same DINO file.
    keys = model.backbone.save_key
    state = model.state_dict()
    return _tensor_digest((key, state[key]) for key in sorted(state)
                          if 'decode_head.' in key or any(mark in key for mark in keys))


def _batch_hashes(data):
    hashes = {}
    for domain, pack in data.items():
        tensors = [(f'input/{i}', value) for i, value in enumerate(pack['inputs'])]
        for i, sample in enumerate(pack['data_samples']):
            if domain == 'target_data' and 'gt_sem_seg' in sample:
                raise RuntimeError('Target training frame must not include GT')
            if 'gt_sem_seg' in sample:
                tensors.append((f'label/{i}', sample.gt_sem_seg.data))
        hashes[domain] = _tensor_digest(tensors)
    return hashes


@HOOKS.register_module()
class PairedMosaicRuntimeHook(FLAIRRuntimeHook):
    """Verify the actual restore and resumed input stream, not just configs."""
    def after_load_checkpoint(self, runner, checkpoint):
        super().after_load_checkpoint(runner, checkpoint)
        self.loaded_iter = checkpoint.get('meta', {}).get('iter')
        self.loaded_teacher = any(key.startswith('ema_model.') for key in checkpoint.get('state_dict', {}))

    def _write_audit(self):
        tmp = self.audit_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.audit, indent=2, allow_nan=False) + '\n')
        tmp.replace(self.audit_path)

    def before_train(self, runner):
        model = runner.model
        model.train()
        for p in model.ema_model.parameters():
            p.requires_grad_(False)
        model.save_ema_in_checkpoint = model.warmup_ema or not model.source_only
        ds = runner.train_dataloader.dataset
        optimizer = runner.optim_wrapper.optimizer
        actual = {id(p) for group in optimizer.param_groups for p in group['params']}
        assert actual == {id(p) for p in model.parameters() if p.requires_grad}
        for name, p in model.backbone.named_parameters():
            if p.requires_grad and not ('mosaic_' in name or 'norm' in name):
                raise RuntimeError(f'Unexpected trainable DINO core weight: {name}')
        assert (ds.target_dataset is None) == model.source_only
        if model.warmup_ema:
            assert runner.iter == 0 or getattr(self, 'loaded_teacher', False)
        elif runner.iter > 0 and not model.source_only:
            assert self.loaded_iter == runner.iter and self.loaded_teacher
            assert len(optimizer.state) > 0
        self.audit_path = Path(runner.work_dir, 'paired_audit.json')
        self.audit = dict(start_iter=runner.iter, end_iter=runner.max_iters,
                          loaded_from=runner.cfg.get('load_from'),
                          loaded_teacher=getattr(self, 'loaded_teacher', False),
                          model_and_ema_sha256=_trainable_state_digest(model),
                          saved_ema=model.save_ema_in_checkpoint, source_only=model.source_only,
                          target_count=0 if model.source_only else len(ds.target_dataset),
                          source_count=len(ds.source_dataset), paired_length=len(ds),
                          exclude_target_padding=model.exclude_target_padding,
                          restored_optimizer_entries=len(optimizer.state),
                          restored_lr=float(optimizer.param_groups[0]['lr']),
                          scheduler_end=runner.param_schedulers[0].end,
                          deterministic_step_seeds=True, prefix_batches=[], prefix_losses=[])
        assert self.audit['scheduler_end'] == 20000
        self._write_audit()
        runner.logger.info(f'Paired U2R audit: {self.audit}')

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        # New point sampling must not shift the next step's dropout/ClassMix RNG.
        seed = (int(runner.cfg.randomness.seed) + 9173 + 1000003 * batch_idx) % 2**32
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if len(self.audit['prefix_batches']) < 6:
            self.audit['prefix_batches'].append(dict(iter=batch_idx, seed=seed,
                                                       **_batch_hashes(data_batch)))
            self._write_audit()

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        super().after_train_iter(runner, batch_idx, data_batch, outputs)
        model = runner.model
        finite = torch.stack([torch.as_tensor(v) for v in outputs.values()]).isfinite().all()
        if not bool(finite):
            raise FloatingPointError(f'Non-finite loss at {batch_idx}')
        actual = any(key.startswith('mix_decode.loss') for key in outputs)
        expected = not model.source_only and batch_idx > model.pseudo_label_start_iter
        if actual != expected or ('target_pad_excluded_frac' in outputs) != (expected and model.exclude_target_padding):
            raise RuntimeError('Incorrect source/target/padding loss branch')
        if len(self.audit['prefix_losses']) < 6:
            report = dict(iter=batch_idx, loss=float(outputs['loss']))
            if 'target_pad_excluded_frac' in outputs:
                report['excluded_fraction'] = float(outputs['target_pad_excluded_frac'])
            self.audit['prefix_losses'].append(report)
            self._write_audit()

    def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        self.peak_allocated = max(self.peak_allocated, torch.cuda.max_memory_allocated())
        self.peak_reserved = max(self.peak_reserved, torch.cuda.max_memory_reserved())

    def after_test(self, runner):
        (Path(runner.work_dir) / 'gpu_memory.json').write_text(json.dumps(dict(
            max_allocated_gib=self.peak_allocated / 2**30, max_reserved_gib=self.peak_reserved / 2**30)) + '\n')
