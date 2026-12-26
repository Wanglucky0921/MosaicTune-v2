"""OEM protocol checks and crop-local metadata for sliding evaluation."""
import hashlib
import json
from pathlib import Path

import torch
from mmseg.models import EncoderDecoder
from mmseg.registry import HOOKS, MODELS

from ..models.segmentors.my_DANet import DACS_encoder_decoder
from .flair_runtime import FLAIRRuntimeHook


class _OpenEarthMapSliding:
    def slide_inference(self, inputs, batch_img_metas):
        # The parent sets img_shape for each crop. Mask2Former prefers
        # pad_shape when present, so the image-level value would resize every
        # tile to the *whole padded image* before stitching. Keep the original
        # metadata untouched for removing padding in postprocess_result.
        crop_metas = [dict(meta) for meta in batch_img_metas]
        for meta in crop_metas:
            meta.pop('pad_shape', None)
        return super().slide_inference(inputs, crop_metas)


@MODELS.register_module()
class OpenEarthMapEncoderDecoder(_OpenEarthMapSliding, EncoderDecoder):
    def train_step(self, data, optim_wrapper, iter=None):
        with optim_wrapper.optim_context(self):
            processed = self.data_preprocessor(data, True)
            losses = self._run_forward(processed, mode='loss')
        parsed, logs = self.parse_losses(losses)
        optim_wrapper.update_params(parsed, model=self.backbone)
        return logs


@MODELS.register_module()
class OpenEarthMapDACS(_OpenEarthMapSliding, DACS_encoder_decoder):
    """Stock DACS training with native-size OEM sliding inference."""


@HOOKS.register_module()
class OpenEarthMapRuntimeHook(FLAIRRuntimeHook):
    def __init__(self, expected_optimizer_steps=20000):
        self.expected_optimizer_steps = expected_optimizer_steps

    def before_train(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        model.train()
        dataset = runner.train_dataloader.dataset
        is_da = hasattr(dataset, 'target_dataset')
        source = dataset.source_dataset if is_da else dataset
        root = Path(source.data_root)
        protocol = json.loads((root / 'protocol.json').read_text())
        if not protocol.get('preparation_complete'):
            raise RuntimeError('OEM data preparation is incomplete')
        for name, expected in protocol['manifest_sha256'].items():
            actual = hashlib.sha256((root / f'{name}.jsonl').read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f'Frozen OEM manifest was changed: {name}')
        if Path(runner.cfg.val_dataloader.dataset.ann_file).name != 'source_val.jsonl':
            raise RuntimeError('Only source validation can select checkpoints')
        if is_da:
            if 'gt_sem_seg' in dataset.target_dataset[0]['data_samples']:
                raise RuntimeError('OEM target training samples contain labels')
            for parameter in model.ema_model.parameters():
                parameter.requires_grad_(False)
        members = {id(p) for g in runner.optim_wrapper.optimizer.param_groups for p in g['params']}
        missing = [name for name, p in model.named_parameters() if p.requires_grad and id(p) not in members]
        if missing:
            raise RuntimeError(f'Trainable parameters missing from optimizer: {missing[:5]}')
        core = [name for name, p in model.backbone.named_parameters() if p.requires_grad and (
            'attn.qkv.weight' in name or 'attn.proj.' in name or 'mlp.fc1.' in name
            or 'mlp.fc2.weight' in name or name.startswith('patch_embed.'))]
        if core:
            raise RuntimeError(f'Unexpected unfrozen DINO core: {core[:5]}')
        audit = dict(protocol=protocol['protocol'], paradigm='DA' if is_da else 'DG',
                     seed=runner.cfg.randomness.seed,
                     source_count=len(source), target_train_count=len(dataset.target_dataset) if is_da else 0,
                     target_training_labels_present=False, source_validation_only=True,
                     backbone_type=type(model.backbone).__name__,
                     backbone_trainable=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
                     total_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                     attention='fused SDPA', backbone_precision='BF16', decoder_precision='FP32',
                     expected_optimizer_steps=self.expected_optimizer_steps,
                     primary_checkpoint='fixed final iteration',
                     manifest_sha256=protocol['manifest_sha256'])
        Path(runner.work_dir, 'openearthmap_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
        runner.logger.info(f'OEM audit: {audit}')
