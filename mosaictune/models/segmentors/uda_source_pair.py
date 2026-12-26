"""U→R A3: source-GT pair loss without changing A1 target supervision."""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from mmseg.registry import HOOKS, MODELS
from mmseg.utils import add_prefix

from .uda_padding_screen import _TARGET_PADDING
from .uda_paired_screen import PairedMosaicDACS, PairedMosaicRuntimeHook


def source_pair_margin(cls_scores, mask_logits, bg_id, ag_id):
    """Mask2Former semantic score difference on the native mask grid."""
    cls = cls_scores.float().softmax(dim=-1)
    return torch.einsum('bq,bqhw->bhw', cls[..., ag_id] - cls[..., bg_id],
                        mask_logits.float().sigmoid())


def balanced_pair_loss(margin, labels, bg_id, ag_id):
    """Equal background/agriculture contributions, ignoring all other pixels.

    Disable the term for a batch missing either class so frequent background
    batches cannot impose a one-sided bias. Never infer a missing class.
    """
    if labels.shape[-2:] != margin.shape[-2:]:
        labels = F.interpolate(labels[:, None].float(), size=margin.shape[-2:],
                               mode='nearest-exact')[:, 0].long()
    bg = labels == bg_id
    ag = labels == ag_id
    n_bg, n_ag = bg.sum(), ag.sum()
    active = (n_bg > 0) & (n_ag > 0)
    bg_term = (F.softplus(margin) * bg).sum() / n_bg.clamp_min(1)
    ag_term = (F.softplus(-margin) * ag).sum() / n_ag.clamp_min(1)
    return .5 * active * (bg_term + ag_term), active, n_bg, n_ag


@MODELS.register_module()
class SourcePairMosaicDACS(PairedMosaicDACS):
    """Use only the pure source head call in the existing paired train step."""
    def __init__(self, source_pair_weight=.5, source_pair_classes=(0, 6), **cfg):
        super().__init__(**cfg)
        self.source_pair_weight = float(source_pair_weight)
        self.source_pair_classes = tuple(map(int, source_pair_classes))
        self._source_pair_pending = False
        if not math.isfinite(self.source_pair_weight) or self.source_pair_weight < 0:
            raise ValueError('source_pair_weight must be finite and nonnegative')
        if (len(set(self.source_pair_classes)) != 2 or len(self.source_pair_classes) != 2
                or any(not 0 <= c < self.decode_head.num_classes for c in self.source_pair_classes)):
            raise ValueError('source_pair_classes must be two distinct foreground-head class IDs')
        if not self.exclude_target_padding or self.source_only:
            raise ValueError('A3 requires the original A1 UDA path')

    def train_step(self, data, optim_wrapper, iter=None):
        # Keep the first resumed, source-only step identical to A1. In A1
        # the first head loss is pure source and its second is ClassMix.
        enabled = self.source_pair_weight > 0 and iter is not None and iter > self.pseudo_label_start_iter
        self._source_pair_pending = enabled
        try:
            logs = super().train_step(data, optim_wrapper, iter=iter)
            if ('decode.loss_source_pair' in logs) != enabled or 'mix_decode.loss_source_pair' in logs:
                raise RuntimeError('Source class-pair loss was not scoped to the source branch')
            return logs
        finally:
            self._source_pair_pending = False

    def _decode_head_forward_train(self, inputs, data_samples):
        if not self._source_pair_pending:
            return super()._decode_head_forward_train(inputs, data_samples)
        self._source_pair_pending = False
        if any(_TARGET_PADDING in sample or 'gt_sem_seg' not in sample for sample in data_samples):
            raise RuntimeError('The class-pair loss requires pure, labeled source data')
        head = self.decode_head
        # Exactly the stock head.loss calculation, reusing its final layer
        # outputs. There is no second backbone/decoder call or parameter.
        gt, metas = head._seg_data_to_instance_data(data_samples)
        classes, masks = head(inputs, data_samples)
        losses = head.loss_by_feat(classes, masks, gt, metas)
        bg, ag = self.source_pair_classes
        delta = source_pair_margin(classes[-1], masks[-1], bg, ag)
        labels = torch.stack([sample.gt_sem_seg.data[0] for sample in data_samples])
        pair, active, n_bg, n_ag = balanced_pair_loss(delta, labels, bg, ag)
        losses['loss_source_pair'] = self.source_pair_weight * pair
        losses['source_pair_active'] = active.float()
        losses['source_pair_bg_pixels'] = n_bg.float()
        losses['source_pair_ag_pixels'] = n_ag.float()
        return add_prefix(losses, 'decode')


@HOOKS.register_module()
class SourcePairRuntimeHook(PairedMosaicRuntimeHook):
    def before_train(self, runner):
        super().before_train(runner)
        self.pair_path = Path(runner.work_dir) / f'source_pair_from_{runner.iter}.json'
        self.pair_steps = 0
        self.pair_totals = None

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        super().after_train_iter(runner, batch_idx, data_batch=data_batch, outputs=outputs)
        if 'decode.loss_source_pair' not in outputs:
            return
        values = torch.stack([outputs['decode.' + k].detach().double() for k in
                              ('source_pair_active', 'source_pair_bg_pixels',
                               'source_pair_ag_pixels', 'loss_source_pair')])
        if self.pair_totals is None:
            self.pair_totals = torch.zeros_like(values)
        self.pair_steps += 1
        self.pair_totals.add_(values)
        if self.pair_steps <= 10 or (batch_idx + 1) % 500 == 0 or batch_idx + 1 == runner.max_iters:
            active, bg, ag, loss = self.pair_totals.tolist()
            report = dict(last_iteration=batch_idx + 1, eligible_batches=self.pair_steps,
                          both_classes_batches=int(active), source_bg_pixels=int(bg),
                          source_ag_pixels=int(ag), mean_weighted_loss_when_active=loss/max(active, 1))
            temporary = self.pair_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            temporary.replace(self.pair_path)
