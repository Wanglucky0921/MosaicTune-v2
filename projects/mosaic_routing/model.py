"""Replace only the denominator of the four relative-energy scores."""
from functools import partial

from torch.nn import functional as F
from mmseg.registry import MODELS

from mosaictune.models.backbones.mosaictune_dino_v2 import (
    SelectiveMomentRestoreMixer, _MosaicTuneBackboneBase,
)


def local_energy(branch):
    # Use the existing largest pooling footprint. Do not count padded zeros.
    energy = branch.float().square().mean(dim=1, keepdim=True).add(1e-6).sqrt()
    reference = F.avg_pool2d(energy, 7, stride=1, padding=3, count_include_pad=False)
    return (energy / reference.clamp_min(1e-4)).clamp(0.05, 20.0).log()


class LocalEnergyMixer(SelectiveMomentRestoreMixer):
    _relative_energy = staticmethod(local_energy)


@MODELS.register_module()
class LocalEnergyDino(_MosaicTuneBackboneBase):
    def __init__(self, restore_reduction=4, variant=None, **cfg):
        if variant is not None:
            raise ValueError('LocalEnergyDino only supports local energy')
        super().__init__(
            mixer_factory=partial(LocalEnergyMixer, restore_reduction=restore_reduction),
            **cfg)
