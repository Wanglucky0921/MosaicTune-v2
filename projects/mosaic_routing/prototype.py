"""Classify high-purity source patches with class means from other regions."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from mmseg.registry import MODELS

from mosaictune.hooks.openearthmap_runtime import OpenEarthMapEncoderDecoder


class RegionMemory(nn.Module):
    """One unit vector per region and class, updated after scoring the batch."""

    def __init__(self, regions, classes, channels, momentum=.9, temperature=.1, purity=.75):
        super().__init__()
        if not (regions >= 2 and classes >= 2 and 0 <= momentum < 1
                and temperature > 0 and .5 < purity <= 1):
            raise ValueError('Invalid source memory settings')
        self.momentum = momentum
        self.temperature = temperature
        self.purity = purity
        self.register_buffer('centers', torch.zeros(regions, classes, channels))
        self.register_buffer('seen', torch.zeros(regions, classes, dtype=torch.long))
        self.register_buffer('steps', torch.zeros((), dtype=torch.long))

    def references(self, regions, exclude_self):
        other = torch.arange(len(self.centers), device=regions.device)[None, :] != regions[:, None]
        available = (self.seen > 0)[None, :, :]
        foreign = other[:, :, None] & available
        # Both controls need all classes supported outside the query region.
        ready = foreign.any(dim=1).all(dim=1)
        weights = foreign if exclude_self else available.expand(len(regions), -1, -1)
        refs = torch.einsum('brk,rkc->bkc', weights.float(), self.centers)
        return F.normalize(refs, dim=-1), ready

    @torch.no_grad()
    def update(self, vectors, masks, regions):
        # Aggregate duplicate regions once so batch order cannot change the EMA.
        assignment = F.one_hot(regions, num_classes=len(self.centers)).T.float()
        sums = torch.bmm(masks, vectors)
        observations = torch.einsum('rb,bkc->rkc', assignment, sums)
        present = (assignment @ masks.sum(-1)) > 0
        previous = torch.where((self.seen > 0).unsqueeze(-1), self.momentum, 0.)
        new = previous * self.centers + (1-previous) * F.normalize(observations, dim=-1)
        self.centers.copy_(torch.where(present.unsqueeze(-1), F.normalize(new, dim=-1), self.centers))
        self.seen.add_(present.long())
        self.steps.add_(1)

    def forward(self, features, gt, regions, exclude_self):
        if not self.training:
            raise RuntimeError('Region memory is only used in source training')
        b, c, h, w = features.shape
        if c != self.centers.shape[-1] or gt.shape != (b, 16*h, 16*w):
            raise ValueError('Expected features on the native 16-pixel patch grid')
        vectors = F.normalize(features.float().flatten(2).transpose(1, 2), dim=-1)
        classes = torch.arange(self.centers.shape[1], device=gt.device)
        # Void pixels count against purity and never generate a target.
        fractions = F.avg_pool2d((gt[:, None] == classes[None, :, None, None]).float(), 16)
        masks = (fractions >= self.purity).float().flatten(2)
        refs, ready = self.references(regions, exclude_self)
        logits = torch.bmm(refs, vectors.transpose(1, 2)) / self.temperature
        n = masks.sum(-1)
        valid = (n > 0) & ready[:, None]
        ce = -(masks * F.log_softmax(logits, dim=1)).sum(-1) / n.clamp_min(1)
        loss = (ce * valid).sum() / valid.sum().clamp_min(1)
        self.update(vectors.detach(), masks, regions)
        return loss, valid.float().sum(), masks.sum() / (b*h*w)


@MODELS.register_module()
class RegionSupervisedOEM(OpenEarthMapEncoderDecoder):
    """Adds no prediction-time branch or trainable parameter."""

    def __init__(self, exclude_self, source_manifest, prototype_weight=.5, **cfg):
        super().__init__(**cfg)
        path = Path(source_manifest).resolve()
        if path.name != 'source_train.jsonl':
            raise ValueError('Only the frozen source training manifest is allowed')
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        ids = {r: i for i, r in enumerate(sorted({row['region'] for row in rows}))}
        self.region_for_path = {str((path.parent/row['image']).resolve()): ids[row['region']] for row in rows}
        inventory = json.loads((path.parent / 'protocol.json').read_text())['per_region']['source_train']
        if set(ids) != set(inventory) or len(self.region_for_path) != sum(inventory.values()):
            raise ValueError('Unexpected OEM source inventory')
        self.exclude_self = exclude_self
        self.prototype_weight = prototype_weight
        self.region_memory = RegionMemory(len(ids), self.decode_head.num_classes, self.backbone.embed_dim)
        # The PEFT runner filters state_dict. Preserve non-parameter memory on resume.
        self.backbone.save_key.append('region_memory.')

    def _decode_head_forward_train(self, inputs, data_samples):
        losses = super()._decode_head_forward_train(inputs, data_samples)
        regions = torch.tensor([self.region_for_path[s.img_path] for s in data_samples],
                               device=inputs[2].device, dtype=torch.long)
        gt = torch.cat([s.gt_sem_seg.data for s in data_samples])
        # DINO block 16, prior to the decoder, still on the 32 x 32 grid.
        ce, pairs, coverage = self.region_memory(inputs[2], gt, regions, self.exclude_self)
        losses.update(loss_region=self.prototype_weight*ce,
                      region_pairs=pairs, region_purity_coverage=coverage)
        return losses
