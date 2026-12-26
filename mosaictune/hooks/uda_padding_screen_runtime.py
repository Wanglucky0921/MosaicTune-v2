"""Audit the U→R single-factor and source-only controls."""
import json
from pathlib import Path

from mmseg.registry import HOOKS

from .uda_benchmark_runtime import UDABenchmarkRuntimeHook


@HOOKS.register_module()
class UDAPaddingScreenRuntimeHook(UDABenchmarkRuntimeHook):
    def before_train(self, runner):
        model = runner.model
        work = Path(runner.work_dir)
        if not model.source_only:
            super().before_train(runner)
            audit = json.loads((work / 'uda_audit.json').read_text())
            audit['variant'] = 'a1_padding_only'
            audit['matching_and_mask_points_ignore_retained_target_padding'] = True
        else:
            model.train()
            model.save_ema_in_checkpoint = False
            ds = runner.train_dataloader.dataset
            assert not hasattr(ds, 'target_dataset') and set(ds[0]) == {'source_data'}
            assert all(not p.requires_grad for p in model.ema_model.parameters())
            optimizer_ids = {id(p) for group in runner.optim_wrapper.optimizer.param_groups for p in group['params']}
            assert {id(p) for p in model.parameters() if p.requires_grad} == optimizer_ids
            keys = ('norm.weight', 'norm.bias')
            for name, param in model.backbone.named_parameters():
                if param.requires_grad and not ('mosaic_' in name or name in keys or '.norm1.' in name or '.norm2.' in name):
                    raise RuntimeError(f'DINOv2 core unexpectedly trainable: {name}')
            audit = dict(variant='source_only', backbone_type=type(model.backbone).__name__,
                         source_count=len(ds.source_dataset), target_count=0,
                         source_index_stream_length=len(ds), target_labels_present=False,
                         target_dataset_built=False, teacher_forward=False,
                         frozen_core_check=True, max_iters=runner.max_iters,
                         total_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                         batch_size=runner.train_dataloader.batch_size, seed=runner.cfg.randomness.seed,
                         backbone_precision='bfloat16 autocast', decoder_precision='float32',
                         checkpoint_selection='fixed final iteration')
        dataset = runner.train_dataloader.dataset
        audit.update(paired_index_stream_length=len(dataset),
                     excludes_target_val_from_checkpoint_selection=True,
                     from_pretrained_dino_only=not bool(runner.cfg.get('load_from')))
        (work / 'screen_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
        runner.logger.info(f'UDA screen audit: {audit}')

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        super().after_train_iter(runner, batch_idx, data_batch, outputs)
        outputs = outputs or {}
        mixed = any(key.startswith('mix_decode.loss') for key in outputs)
        if runner.model.source_only:
            if mixed or 'target_pad_excluded_frac' in outputs:
                raise RuntimeError('Mixed/target supervision in source-only control')
        elif runner.iter > runner.model.pseudo_label_start_iter:
            if not mixed or 'target_pad_excluded_frac' not in outputs:
                raise RuntimeError('Padding-aware ClassMix did not run after warmup')
