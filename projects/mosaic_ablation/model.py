"""Single changes to MosaicTune-v2. Only the DG configs import this module."""
from functools import partial

import torch
from torch import nn
from mmseg.registry import MODELS

from mosaictune.models.backbones.mosaictune_dino_v2 import (
    _MosaicTuneBackboneBase, SelectiveMomentRestoreMixer)


class Passthrough(nn.Module):
    def forward(self, feature, layer_index):
        return feature


class SameScale(SelectiveMomentRestoreMixer):
    def _build_bands(self, semantic, stable):
        # Keep the independent DWConv branches and all routing parameters.
        return [semantic, stable, stable, stable]


class RawBands(SelectiveMomentRestoreMixer):
    def _build_bands(self, semantic, stable):
        # Only the pyramid input changes. The router still receives normalized Z.
        return super()._build_bands(semantic, semantic)


class ContentOnly(SelectiveMomentRestoreMixer):
    def __init__(self, **cfg):
        super().__init__(**cfg)
        # The inherited forward reads this gain. Remove the 24 dead trainable
        # scalars and set the energy logits themselves to exactly zero.
        gain = torch.zeros_like(self.mosaic_energy_gain)
        del self.mosaic_energy_gain
        self.register_buffer('mosaic_energy_gain', gain, persistent=False)

    @staticmethod
    def _relative_energy(branch):
        return torch.zeros_like(branch[:, :1], dtype=torch.float32)


def make_mixer(variant, **cfg):
    if variant == 'plain':
        # Consume the very same initialization draws before constructing the
        # next stage and decoder. No mixer parameters survive in this arm.
        SelectiveMomentRestoreMixer(**cfg)
        return Passthrough()
    cls = dict(full=SelectiveMomentRestoreMixer, same_scale=SameScale,
               raw_bands=RawBands, no_energy=ContentOnly)[variant]
    return cls(**cfg)


@MODELS.register_module()
class MosaicAblationDino(_MosaicTuneBackboneBase):
    def __init__(self, variant, restore_reduction=4, **cfg):
        super().__init__(mixer_factory=partial(make_mixer, variant, restore_reduction=restore_reduction),
                         **cfg)
        self.variant = variant
