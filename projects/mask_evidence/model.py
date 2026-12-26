"""Only the classification cost after matching is weighted. Matching is unchanged."""
import torch
from mmseg.registry import MODELS

from mosaictune.hooks.openearthmap_runtime import OpenEarthMapDACS
from mosaictune.models.segmentors.uda_padding_screen import TargetPadMaskedMask2FormerHead
from mosaictune.models.segmentors.uda_paired_screen import PairedMosaicDACS
from .evidence import class_weights, evidence, valid_pixels

_FIELD = 'uda_class_evidence'


@MODELS.register_module()
class EvidenceHead(TargetPadMaskedMask2FormerHead):
    """Use the existing A1 validity-aware sampler (stock path when no padding)."""

    def _seg_data_to_instance_data(self, batch_data_samples):
        gt, metas = super()._seg_data_to_instance_data(batch_data_samples)
        for sample, meta in zip(batch_data_samples, metas):
            if _FIELD in sample:
                meta[_FIELD] = sample.get(_FIELD)
        return gt, metas

    def _get_targets_single(self, cls_score, mask_pred, gt_instances, img_meta):
        output = super()._get_targets_single(cls_score, mask_pred, gt_instances, img_meta)
        if _FIELD not in img_meta:
            return output
        labels, weights, *other = output
        # Built-in label weights have integer dtype. Preserve fractional evidence.
        return labels, weights.float() * img_meta[_FIELD][labels], *other


class _MixedClassification:
    def __init__(self, evidence_mode='query', **cfg):
        super().__init__(**cfg)
        if evidence_mode not in ('query', 'uniform') or not isinstance(self.decode_head, EvidenceHead):
            raise ValueError('Expected EvidenceHead and either query or uniform weighting')
        self.evidence_mode = evidence_mode
        # Keep the original EMA predict(), argmax and the exact same RNG sequence.
        self.ema_model.decode_head.register_forward_hook(self._record_teacher)

    def _record_teacher(self, module, args, output):
        scores, masks = output
        padding = [sample.padding_size for sample in args[1]]
        self._teacher_result = (scores[-1].detach(), masks[-1].detach(), padding)

    def train_step(self, data, optim_wrapper, iter=None):
        if any('gt_sem_seg' in sample for sample in data['target_data']['data_samples']):
            raise ValueError('UDA target images must have no labels')
        self._teacher_result = None
        self._evidence_log = {}
        try:
            logs = super().train_step(data, optim_wrapper, iter=iter)
            logs.update(self._evidence_log)
            return logs
        finally:
            self._teacher_result = None

    def mix_src_tgt(self, src_img, src_ann, tgt_img, tgt_pseudo_ann, mask):
        # Read clean source classes before the base mix overwrites gt_sem_seg.
        cls, pred, padding = self._teacher_result
        if isinstance(self, OpenEarthMapDACS) and any(any(p) for p in padding):
            raise ValueError('OEM preprocessing must avoid target padding')
        pasted = torch.stack(mask).bool()
        valid = valid_pixels(tgt_pseudo_ann, padding)
        src = torch.cat([s.gt_sem_seg.data for s in src_ann])
        support, count, has_src = evidence(cls, pred, tgt_pseudo_ann, src, pasted, valid)
        weights = class_weights(support, count, has_src, self.evidence_mode)
        mixed = super().mix_src_tgt(src_img, src_ann, tgt_img, tgt_pseudo_ann, mask)
        for sample, w in zip(mixed['data_samples'], weights):
            sample.set_field(w, _FIELD)
        self._evidence_log = dict(
            pseudo_only_masks=((count > 0) & ~has_src).sum().float(),
            removed_cls_weight=(1. - weights).sum())
        return mixed


@MODELS.register_module()
class EvidencePairedDACS(_MixedClassification, PairedMosaicDACS):
    """Inherit the A1 warmup, continuation audit, target padding and EMA."""


@MODELS.register_module()
class EvidenceOEMDACS(_MixedClassification, OpenEarthMapDACS):
    """Keep OEM's crop-local sliding evaluation and original DACS schedule."""
