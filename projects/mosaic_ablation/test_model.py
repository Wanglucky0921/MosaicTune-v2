"""Local invariants for the five paired DG arms, no datasets or GPU required."""
import unittest

import torch
from torch.nn import functional as F

from .model import make_mixer, SelectiveMomentRestoreMixer


class TestAblations(unittest.TestCase):
    def mixer(self, variant):
        torch.manual_seed(81)
        return make_mixer(variant, rank=96, num_layers=6, restore_reduction=4)

    def test_plain_and_full_initialization(self):
        x = torch.randn(2, 96, 8, 8)
        full = self.mixer('full')
        self.assertIs(type(full), SelectiveMomentRestoreMixer)
        draw = torch.rand(32)
        for variant in ('plain', 'same_scale', 'raw_bands', 'no_energy'):
            candidate = self.mixer(variant)
            torch.testing.assert_close(draw, torch.rand(32))
            for k, v in candidate.state_dict().items():
                torch.testing.assert_close(v, full.state_dict()[k], rtol=0, atol=0)
            if variant == 'plain':
                self.assertEqual(len(candidate.state_dict()), 0)
                self.assertIs(candidate(x, 3), x)

    def test_bands(self):
        x = torch.randn(2, 96, 8, 8) * 3 + 5
        original = self.mixer('full')
        z = original._moment_standardize(x)
        same = self.mixer('same_scale')
        raw = self.mixer('raw_bands')
        expected = [x, z, z, z]
        for a, b in zip(same._build_bands(x, z), expected):
            torch.testing.assert_close(a, b)
        for a, b in zip(raw._build_bands(x, z), original._build_bands(x, x)):
            torch.testing.assert_close(a, b)
        for m, in_bands in [(original, z), (raw, x)]:
            a, b, c, d = m._build_bands(x, z)
            torch.testing.assert_close(b + c + d, in_bands)
            torch.testing.assert_close(a, x)

    def test_no_energy_keeps_content(self):
        m = self.mixer('no_energy')
        self.assertNotIn('mosaic_energy_gain', dict(m.named_parameters()))
        x = torch.randn(2, 96, 8, 8)
        self.assertEqual(int(m._relative_energy(x).count_nonzero()), 0)
        with torch.no_grad():
            m.mosaic_router.weight.normal_(std=.03)
            m.mosaic_route_bias.normal_(std=.2)
        z = m._moment_standardize(x)
        g = m._restore_gate(x, 4)
        scores = m.mosaic_router(g*x+(1-g)*z) + m.mosaic_route_bias[4][None, :, None, None]
        w = (1 - 4*m.routing_floor) * F.softmax(scores, 1) + m.routing_floor
        # DWConv starts at zero and channel mixing at identity.
        expected = sum(w[:, i:i+1]*band for i, band in enumerate(m._build_bands(x, z))) + g*x
        actual = m(x, 4)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        self.assertGreater(float(m.mosaic_router.weight.grad.norm()), 0)


if __name__ == '__main__':
    unittest.main()
