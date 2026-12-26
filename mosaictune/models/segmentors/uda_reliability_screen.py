"""A2: bounded class-conditional pseudo-label rejection on top of paired A1."""
import json
from pathlib import Path

import torch
from mmengine.structures import PixelData
from mmseg.registry import HOOKS, MODELS

from .uda_padding_screen import _TARGET_PADDING, retained_target_padding
from .uda_paired_screen import PairedMosaicDACS, PairedMosaicRuntimeHook


def reject_low_margin(pseudo, margin, retained, num_classes, fraction, bins, min_pixels):
    """Reject bottom margin bins per predicted class; never split a tie bin.

    Histogram mass comes only from real target pixels retained by ClassMix.
    Complete-bin rejection bounds the discarded fraction even when scores tie.
    The class percentile is relative confidence, not calibrated correctness.
    """
    bucket = (margin * bins).long().clamp_(0, bins - 1)
    key = pseudo * bins + bucket
    weights = retained.reshape(-1).to(torch.int32)
    hist = torch.zeros(num_classes * bins, device=key.device, dtype=torch.int32)
    hist.scatter_add_(0, key.reshape(-1), weights)
    cdf = hist.view(num_classes, bins).cumsum(dim=1, dtype=torch.int32)
    counts = cdf[:, -1].contiguous()
    budget = (counts.float() * fraction).floor().to(torch.int32)
    budget = torch.where(counts >= min_pixels, budget, 0)
    drop_bins = cdf <= budget[:, None]
    return retained & drop_bins[pseudo, bucket], counts


def keep_point_support(pad_invalid, rejected):
    """Fall back to A1 per tile if the new mask leaves no full bilinear cell."""
    valid = ~(pad_invalid | rejected)
    cells = valid[:, :-1, :-1] & valid[:, :-1, 1:] & valid[:, 1:, :-1] & valid[:, 1:, 1:]
    has_cell = cells.flatten(1).any(dim=1)
    return rejected & has_cell[:, None, None]


@MODELS.register_module()
class ReliabilityScreenMosaicDACS(PairedMosaicDACS):
    def __init__(self, max_pseudo_reject=.2, pseudo_filter_ramp_iters=2000,
                 pseudo_margin_bins=64, pseudo_min_class_pixels=512, **cfg):
        super().__init__(**cfg)
        if self.source_only or not self.exclude_target_padding:
            raise ValueError('A2 must retain the A1 padding mask and unlabeled-target training')
        self.max_pseudo_reject = float(max_pseudo_reject)
        self.pseudo_filter_ramp_iters = int(pseudo_filter_ramp_iters)
        self.pseudo_margin_bins = int(pseudo_margin_bins)
        self.pseudo_min_class_pixels = int(pseudo_min_class_pixels)
        if (not 0 <= self.max_pseudo_reject < 1 or self.pseudo_filter_ramp_iters < 1
                or self.pseudo_margin_bins < 2 or self.pseudo_min_class_pixels < 1):
            raise ValueError('Invalid reliability-screen bounds')
        self.last_reliability = None

    def train_step(self, data, optim_wrapper, iter=None):
        effective_iter = 0 if iter is None else int(iter)
        self.last_reliability = None
        if effective_iter <= self.pseudo_label_start_iter or self.max_pseudo_reject == 0:
            return super().train_step(data, optim_wrapper, iter=iter)

        # Same forward order, hard pseudo-labels, ClassMix, weights and EMA as A1.
        source = self.data_preprocessor(data['source_data'], True)
        target = self.data_preprocessor(data['target_data'], True)
        losses = self.loss(**source)
        with torch.no_grad():
            metas = [sample.metainfo for sample in target['data_samples']]
            probability = self.ema_model.encode_decode(target['inputs'], metas).softmax(dim=1)
            top, pseudo = probability.max(dim=1)
            margin = top - probability.topk(2, dim=1).values[:, 1]
            num_classes = probability.size(1)
            del probability
        masks = self.generate_class_mask(src_ann=source['data_samples'])
        mixed = self.mix_src_tgt(src_img=source['inputs'], src_ann=source['data_samples'],
                                 tgt_img=target['inputs'], tgt_pseudo_ann=pseudo, mask=masks)
        pad_invalid = torch.stack([retained_target_padding(mask, meta['padding_size'])
                                   for mask, meta in zip(masks, metas)])
        retained = ~torch.stack(masks).bool() & ~pad_invalid
        fraction = self.max_pseudo_reject * min(
            1., (effective_iter - self.pseudo_label_start_iter) / self.pseudo_filter_ramp_iters)
        rejected, proposed = reject_low_margin(pseudo, margin, retained, num_classes, fraction,
                                              self.pseudo_margin_bins, self.pseudo_min_class_pixels)
        rejected = keep_point_support(pad_invalid, rejected)
        invalid = pad_invalid | rejected
        # This validity mask removes labels and point footprints from matching,
        # BCE and Dice. It is not a background label or a change to input pixels.
        for sample, mask, active in zip(mixed['data_samples'], invalid, invalid.flatten(1).any(1).tolist()):
            if active:
                sample.set_field(PixelData(data=mask[None]), _TARGET_PADDING)
        dropped = torch.zeros_like(proposed)
        dropped.scatter_add_(0, pseudo.reshape(-1), rejected.reshape(-1).to(torch.int32))
        self.last_reliability = (proposed, dropped)

        mixed_losses = self.loss(**mixed)
        losses.update({f'mix_{key}': .5 * value for key, value in mixed_losses.items()})
        loss, logs = self.parse_losses(losses)
        optim_wrapper.update_params(loss, model=self.backbone)
        self.update_ema(effective_iter)
        logs['target_pad_excluded_frac'] = pad_invalid.sum() / pseudo.numel()
        logs['target_low_margin_rejected_frac'] = dropped.sum() / proposed.sum().clamp_min(1)
        return logs


@HOOKS.register_module()
class ReliabilityScreenRuntimeHook(PairedMosaicRuntimeHook):
    def before_train(self, runner):
        super().before_train(runner)
        self.reliability_path = Path(runner.work_dir) / f'reliability_from_{runner.iter}.json'
        self.screened_batches = 0
        self.totals = None

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        super().after_train_iter(runner, batch_idx, data_batch=data_batch, outputs=outputs)
        counts = runner.model.last_reliability
        if counts is None:
            return
        current = torch.stack(counts).to(torch.int64)
        if self.totals is None:
            self.totals = torch.zeros_like(current)
        self.totals.add_(current)
        self.screened_batches += 1
        if self.screened_batches <= 6 or (batch_idx + 1) % 500 == 0 or batch_idx + 1 == runner.max_iters:
            proposed, rejected = self.totals.tolist()
            if any(r > p * runner.model.max_pseudo_reject + 1 for p, r in zip(proposed, rejected)):
                raise RuntimeError('Class rejection exceeded its bound')
            record = dict(last_iteration=batch_idx + 1, batches=self.screened_batches,
                          proposed=proposed, rejected=rejected,
                          rejected_fraction=sum(rejected) / max(1, sum(proposed)))
            temp = self.reliability_path.with_suffix('.tmp')
            temp.write_text(json.dumps(record, indent=2) + '\n')
            temp.replace(self.reliability_path)
