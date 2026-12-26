"""Ablate the image-conditioned MLP, retain a learned channel scale at each layer."""
from functools import partial

from mmseg.models.builder import BACKBONES

from mosaictune.models.backbones.mosaictune_dino_v2 import (
    _MosaicTuneBackboneBase, SelectiveMomentRestoreMixer)


class ChannelScaleMixer(SelectiveMomentRestoreMixer):
    def __init__(self, **kwargs):
        # Keep initialization RNG consumption identical for all later layers.
        super().__init__(**kwargs)
        del self.mosaic_restore_down, self.mosaic_restore_up

    def _restore_gate(self, feature, layer_index):
        return self.mosaic_restore_logit[layer_index].sigmoid()[None, :, None, None]


@BACKBONES.register_module()
class MosaicChannelScaleDinoVisionTransformer(_MosaicTuneBackboneBase):
    def __init__(self, restore_reduction=4, **kwargs):
        super().__init__(mixer_factory=partial(ChannelScaleMixer, restore_reduction=restore_reduction),
                         **kwargs)
