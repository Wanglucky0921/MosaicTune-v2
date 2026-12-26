"""Common precision, checkpoint fidelity and audit hooks for FLAIR comparisons."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import types
from mmengine.hooks import Hook
from mmseg.registry import HOOKS, MODELS
from mmseg.models import SegDataPreProcessor


@MODELS.register_module()
class FLAIRDataPreProcessor(SegDataPreProcessor):
    """Keep unlabeled target metadata valid without creating dummy labels."""
    def forward(self, data, training=False):
        output = super().forward(data, training=training)
        for sample in output.get('data_samples') or []:
            if sample.get('pad_shape') is None:
                sample.set_metainfo(dict(pad_shape=output['inputs'].shape[-2:]))
        return output


def install_sdpa(backbone):
    """Use PyTorch fused attention, retaining the original QKV/PEFT projections."""
    def forward(attention, inputs, attn_bias=None):
        if attn_bias is not None:
            raise ValueError('FLAIR uses fixed-size dense image batches')
        b, n, c = inputs.shape
        qkv = attention.qkv(inputs).reshape(b, n, 3, attention.num_heads, c // attention.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        value = F.scaled_dot_product_attention(q, k, v,
            dropout_p=attention.attn_drop.p if attention.training else 0., scale=attention.scale)
        value = value.transpose(1, 2).reshape(b, n, c)
        return attention.proj_drop(attention.proj(value))

    for block in backbone.blocks:
        block.attn.forward = types.MethodType(forward, block.attn)


def install_backbone_bf16(backbone):
    if getattr(backbone, '_flair_bf16_installed', False):
        return
    original = backbone.forward

    def forward(*args, **kwargs):
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            features = original(*args, **kwargs)
        # MMCV deformable attention remains FP32.
        if isinstance(features, (tuple, list)):
            return type(features)(feature.float() for feature in features)
        return features.float()

    backbone.forward = forward
    backbone._flair_bf16_installed = True


@HOOKS.register_module()
class FLAIRRuntimeHook(Hook):
    priority = 'NORMAL'

    def before_run(self, runner):
        self.peak_allocated = 0
        self.peak_reserved = 0
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        model.save_ema_in_checkpoint = True
        install_backbone_bf16(model.backbone)
        install_sdpa(model.backbone)
        if hasattr(model, 'ema_model'):
            install_backbone_bf16(model.ema_model.backbone)
            install_sdpa(model.ema_model.backbone)

    def before_train(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        model.train()
        for parameter in model.ema_model.parameters():
            parameter.requires_grad_(False)
        parameters = dict(model.named_parameters())
        members = {id(p) for group in runner.optim_wrapper.optimizer.param_groups for p in group['params']}
        missing = [name for name, p in parameters.items() if p.requires_grad and id(p) not in members]
        if missing:
            raise RuntimeError(f'Trainable parameters missing from optimizer: {missing[:10]}')
        core = []
        for name, p in model.backbone.named_parameters():
            if not p.requires_grad:
                continue
            if ('attn.qkv.weight' in name or 'attn.proj.' in name or
                'mlp.fc1.' in name or 'mlp.fc2.weight' in name or
                name.startswith('patch_embed.')):
                core.append(name)
        if core:
            raise RuntimeError(f'Unexpected unfrozen DINOv2 core: {core}')
        if any(p.requires_grad for p in model.ema_model.parameters()):
            raise RuntimeError('EMA teacher must be frozen')
        dataset = runner.train_dataloader.dataset
        target = dataset.target_dataset[0]
        if 'gt_sem_seg' in target['data_samples']:
            raise RuntimeError('FLAIR UDA target contains ground-truth labels')
        audit = dict(
            backbone_type=type(model.backbone).__name__, seed=runner.cfg.randomness.seed,
            batch_size=runner.train_dataloader.batch_size,
            backbone_trainable=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
            total_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            frozen_core_check=True, target_labels_present=False,
            source_count=len(dataset.source_dataset), target_count=len(dataset.target_dataset),
            backbone_precision='bfloat16 autocast', decoder_precision='float32',
            attention='torch scaled_dot_product_attention',
            save_ema_in_checkpoint=model.save_ema_in_checkpoint,
        )
        Path(runner.work_dir, 'flair_audit.json').write_text(json.dumps(audit, indent=2))
        runner.logger.info(f'FLAIR audit: {audit}')

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        # MMEngine's logger resets CUDA peak counters at logging intervals.
        self.peak_allocated = max(self.peak_allocated, torch.cuda.max_memory_allocated())
        self.peak_reserved = max(self.peak_reserved, torch.cuda.max_memory_reserved())

    def after_train(self, runner):
        stats = dict(max_allocated_gib=self.peak_allocated / 2**30,
                     max_reserved_gib=self.peak_reserved / 2**30)
        Path(runner.work_dir, 'gpu_memory.json').write_text(json.dumps(stats, indent=2))
        runner.logger.info(f'FLAIR GPU peak: {stats}')
