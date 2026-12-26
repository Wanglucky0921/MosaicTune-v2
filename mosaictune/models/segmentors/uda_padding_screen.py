"""Isolated UDA screen: change only supervision of retained target padding.

Source supervision and unmasked mixed batches take the stock Mask2Former
loss path. The teacher, image augmentation, ClassMix image and PEFT forward
are unchanged. Only the new screening configs import this module.
"""
import torch
from mmcv.ops import point_sample
from mmdet.models.utils import get_uncertain_point_coords_with_randomness
from mmengine.structures import InstanceData, PixelData
from mmseg.models.decode_heads.mask2former_head import Mask2FormerHead
from mmseg.registry import DATASETS, MODELS
from mmseg.structures import SegDataSample

from .my_DANet import DACS_encoder_decoder


_VALID_POINTS = '_dacs_valid_points'
_TARGET_PADDING = 'dacs_retained_target_padding'


def retained_target_padding(source_mask, padding):
    """The source can overwrite target padding, in which case it stays valid."""
    left, right, top, bottom = map(int, padding)
    height, width = source_mask.shape
    if min(left, right, top, bottom) < 0 or left + right >= width or top + bottom >= height:
        raise ValueError(f'Invalid padding {padding} for {(height, width)}')
    target_valid = torch.zeros_like(source_mask, dtype=torch.bool)
    target_valid[top:height-bottom, left:width-right] = True
    return ~source_mask.bool() & ~target_valid


class ValidPoints:
    """Uniform continuous points whose GT bilinear footprint is entirely valid.

    Pixel-center intervals define cells of width/height 1 (or 1/2 on an
    outer edge). Pick an eligible cell proportionally to its area, then draw
    a uniform point in it. The same cell table is reused at all decoder
    depths and for both matching and mask supervision.
    """
    def __init__(self, valid):
        self.height, self.width = valid.shape
        device = valid.device
        row = torch.arange(-1, self.height + 1, device=device).clamp(0, self.height - 1)
        col = torch.arange(-1, self.width + 1, device=device).clamp(0, self.width - 1)
        edges = valid[row[:, None], col[None, :]]
        eligible = edges[:-1, :-1] & edges[:-1, 1:] & edges[1:, :-1] & edges[1:, 1:]
        cells = eligible.nonzero(as_tuple=False)
        if not len(cells):
            raise ValueError('Mixed image has no valid bilinear supervision cell')
        self.y, self.x = cells.unbind(1)
        self.dx = 2 - ((self.x == 0) | (self.x == self.width)).long()
        self.dy = 2 - ((self.y == 0) | (self.y == self.height)).long()
        self.cdf = (self.dx * self.dy).cumsum(0)
        self.area_ticks = int(self.cdf[-1])

    def sample(self, rows, count):
        device = self.cdf.device
        tickets = torch.randint(self.area_ticks, (rows, count), device=device)
        indices = torch.searchsorted(self.cdf, tickets, right=True)
        # Avoid roundoff putting a point on the far side of a cell boundary.
        jitter = torch.rand((rows, count, 2), device=device).clamp_(1e-4, 1. - 1e-4)
        x = ((self.x[indices] - .5).clamp_min(0.) + .5 * self.dx[indices] * jitter[..., 0]) / self.width
        y = ((self.y[indices] - .5).clamp_min(0.) + .5 * self.dy[indices] * jitter[..., 1]) / self.height
        return torch.stack((x, y), dim=-1)


@MODELS.register_module()
class TargetPadMaskedMask2FormerHead(Mask2FormerHead):
    """Mask2Former with validity-aware matching and BCE/Dice point sampling."""

    def _seg_data_to_instance_data(self, batch_data_samples):
        clean, samplers = [], []
        for sample in batch_data_samples:
            ignore = sample.get(_TARGET_PADDING)
            if ignore is None:
                clean.append(sample)
                samplers.append(None)
                continue
            invalid = ignore.data
            labels = sample.gt_sem_seg.data
            if invalid.shape != labels.shape or invalid.dtype != torch.bool:
                raise ValueError('The target-padding mask must match the mixed label map')
            sanitized = SegDataSample(metainfo=sample.metainfo)
            sanitized.gt_sem_seg = PixelData(data=labels.masked_fill(invalid, self.ignore_index))
            clean.append(sanitized)
            samplers.append(ValidPoints(~invalid.squeeze(0)))
        gt, metas = super()._seg_data_to_instance_data(clean)
        for meta, valid in zip(metas, samplers):
            if valid is not None:
                meta[_VALID_POINTS] = valid
        return gt, metas

    def _get_targets_single(self, cls_score, mask_pred, gt_instances, img_meta):
        valid = img_meta.get(_VALID_POINTS)
        if valid is None:
            return super()._get_targets_single(cls_score, mask_pred, gt_instances, img_meta)

        gt_labels, gt_masks = gt_instances.labels, gt_instances.masks
        with torch.no_grad():
            coords = valid.sample(1, self.num_points)
            predicted = point_sample(mask_pred.unsqueeze(1), coords.expand(len(cls_score), -1, -1)).squeeze(1)
            targets = (point_sample(gt_masks[:, None].float(), coords.expand(len(gt_labels), -1, -1)).squeeze(1)
                       if len(gt_labels) else mask_pred.new_empty((0, self.num_points)))
            sampled_prediction = InstanceData(scores=cls_score, masks=predicted)
            sampled_truth = InstanceData(labels=gt_labels, masks=targets)
            assignment = self.assigner.assign(pred_instances=sampled_prediction,
                                              gt_instances=sampled_truth, img_meta=img_meta)
            prediction = InstanceData(scores=cls_score, masks=mask_pred)
            samples = self.sampler.sample(assignment, prediction, gt_instances)
        pos, neg = samples.pos_inds, samples.neg_inds
        labels = gt_labels.new_full((self.num_queries,), self.num_classes, dtype=torch.long)
        labels[pos] = gt_labels[samples.pos_assigned_gt_inds]
        weights = mask_pred.new_zeros((self.num_queries,))
        weights[pos] = 1.
        return (labels, gt_labels.new_ones((self.num_queries,)),
                gt_masks[samples.pos_assigned_gt_inds], weights, pos, neg, samples)

    @torch.no_grad()
    def _mask_loss_coords(self, predictions, valid):
        if valid is None:
            return get_uncertain_point_coords_with_randomness(
                predictions[:, None], None, self.num_points,
                self.oversample_ratio, self.importance_sample_ratio)
        matched = len(predictions)
        candidates = valid.sample(matched, int(self.num_points * self.oversample_ratio))
        uncertainty = -point_sample(predictions[:, None], candidates).squeeze(1).abs()
        important = int(self.num_points * self.importance_sample_ratio)
        indices = uncertainty.topk(important, dim=1).indices
        selected = candidates.gather(1, indices[..., None].expand(-1, -1, 2))
        random_points = valid.sample(matched, self.num_points - important)
        return torch.cat((selected, random_points), dim=1)

    def _loss_by_feat_single(self, cls_scores, mask_preds, batch_gt_instances, batch_img_metas):
        if not any(_VALID_POINTS in meta for meta in batch_img_metas):
            return super()._loss_by_feat_single(cls_scores, mask_preds, batch_gt_instances, batch_img_metas)
        labels, label_weights, targets, mask_weights, avg_factor = self.get_targets(
            list(cls_scores.unbind()), list(mask_preds.unbind()), batch_gt_instances, batch_img_metas)
        labels = torch.stack(labels).flatten()
        loss_cls = self.loss_cls(
            cls_scores.flatten(0, 1), labels, torch.stack(label_weights).flatten(),
            avg_factor=cls_scores.new_tensor(self.class_weight)[labels].sum())

        pred_points, target_points = [], []
        for predictions, truth, weights, meta in zip(mask_preds, targets, mask_weights, batch_img_metas):
            if len(truth) == 0:
                continue
            matched = predictions[weights > 0]
            coords = self._mask_loss_coords(matched, meta.get(_VALID_POINTS))
            target_points.append(point_sample(truth[:, None].float(), coords).squeeze(1))
            pred_points.append(point_sample(matched[:, None], coords).squeeze(1))
        if not pred_points:
            zero = mask_preds.flatten()[:0].sum()
            return loss_cls, zero, zero
        prediction, target = torch.cat(pred_points), torch.cat(target_points)
        # This experiment uses a single GPU. Keep stock reductions for both
        # losses, including the auxiliary decoder layers.
        from mmdet.utils import reduce_mean
        n_masks = reduce_mean(cls_scores.new_tensor([avg_factor])).clamp_min_(1.)
        loss_mask = self.loss_mask(prediction.flatten(), target.flatten(),
                                   avg_factor=n_masks * self.num_points)
        loss_dice = self.loss_dice(prediction, target, avg_factor=n_masks)
        return loss_cls, loss_mask, loss_dice


@DATASETS.register_module()
class DACSIndexedSourceOnlyDataset:
    """Use the UDA index stream and source modulo without opening target images."""
    def __init__(self, source_dataset, paired_length):
        self.source_dataset = DATASETS.build(source_dataset)
        self.paired_length = int(paired_length)
        if not 0 < len(self.source_dataset) <= self.paired_length:
            raise ValueError('Invalid virtual UDA index length')

    def __len__(self):
        return self.paired_length

    def __getitem__(self, idx):
        return {'source_data': self.source_dataset[idx % len(self.source_dataset)]}


@MODELS.register_module()
class MosaicPaddingScreenDACS(DACS_encoder_decoder):
    def __init__(self, source_only=False, **cfg):
        super().__init__(**cfg)
        self.source_only = bool(source_only)
        if not self.source_only and not isinstance(self.decode_head, TargetPadMaskedMask2FormerHead):
            raise TypeError('The padding ablation requires a padding-aware mask loss')

    def train_step(self, data, optim_wrapper, iter=None):
        if self.source_only:
            if set(data) != {'source_data'}:
                raise RuntimeError('The source-only control must not load target data')
            source = self.data_preprocessor(data['source_data'], True)
            loss, logs = self.parse_losses(self.loss(**source))
            optim_wrapper.update_params(loss, model=self.backbone)
            return logs

        local_iter = 0 if iter is None else int(iter)
        effective_iter = self.continuation_iter_offset + local_iter
        # Exact stock path during warmup. For resume/continuation keep the
        # original opt-in teacher initialization semantics.
        if effective_iter <= self.pseudo_label_start_iter:
            return super().train_step(data, optim_wrapper, iter=iter)
        if self.initialize_ema_from_student and not self._ema_initialized_from_student:
            self._initialize_continuation_teacher()

        source = self.data_preprocessor(data['source_data'], True)
        target = self.data_preprocessor(data['target_data'], True)
        losses = self.loss(**source)
        with torch.no_grad():
            metas = [sample.metainfo for sample in target['data_samples']]
            logits = self.ema_model.encode_decode(target['inputs'], metas)
            _, pseudo = torch.max(logits.softmax(dim=1), dim=1)
        masks = self.generate_class_mask(src_ann=source['data_samples'])
        mixed = self.mix_src_tgt(src_img=source['inputs'], src_ann=source['data_samples'],
                                 tgt_img=target['inputs'], tgt_pseudo_ann=pseudo, mask=masks)
        excluded = []
        for sample, source_mask, target_meta in zip(mixed['data_samples'], masks, metas):
            padding = target_meta['padding_size']
            if any(padding):
                invalid = retained_target_padding(source_mask, padding)
                num_invalid = invalid.sum()
                if bool(num_invalid):
                    sample.set_field(PixelData(data=invalid[None]), _TARGET_PADDING)
                    excluded.append(num_invalid)
        mixed_losses = self.loss(**mixed)
        losses.update({f'mix_{key}': .5 * value for key, value in mixed_losses.items()})
        loss, logs = self.parse_losses(losses)
        optim_wrapper.update_params(loss, model=self.backbone)
        self.update_ema(effective_iter)
        logs['target_pad_excluded_frac'] = (torch.stack(excluded).sum() / pseudo.numel()
                                            if excluded else loss.detach().new_zeros(()))
        return logs
