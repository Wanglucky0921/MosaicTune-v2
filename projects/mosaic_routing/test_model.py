"""Deterministic checks on CPU, no external data."""
import unittest

import torch
from torch.nn import functional as F

from .model import SelectiveMomentRestoreMixer, LocalEnergyMixer, local_energy
from .prototype import RegionMemory


class TestReferences(unittest.TestCase):
    def test_locality_and_stability(self):
        torch.manual_seed(7)
        x = torch.randn(2, 32, 16, 16, requires_grad=True)
        changed = x.detach().clone()
        changed[:, :, :3, :3] *= 50
        y = local_energy(x)
        torch.testing.assert_close(y[..., 10:, 10:], local_energy(changed)[..., 10:, 10:])
        self.assertFalse(torch.allclose(SelectiveMomentRestoreMixer._relative_energy(x)[...,10:,10:],
                                        SelectiveMomentRestoreMixer._relative_energy(changed)[...,10:,10:]))
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for v in (0., 1., -2.):
            constant = local_energy(torch.full((1, 3, 4, 5), v, dtype=torch.bfloat16))
            torch.testing.assert_close(constant, torch.zeros_like(constant), atol=1e-5, rtol=0.)

    def test_unchanged_initialization(self):
        torch.manual_seed(1)
        a = SelectiveMomentRestoreMixer(96, 6)
        torch.manual_seed(1)
        b = LocalEnergyMixer(96, 6)
        torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0., rtol=0.)

    def test_leave_one_out(self):
        m = RegionMemory(3, 2, 3)
        m.centers.copy_(torch.eye(3).view(3,1,3).expand(-1,2,-1))
        m.seen.fill_(1)
        ids = torch.tensor([0, 1])
        ref, ready = m.references(ids, True)
        self.assertTrue(ready.all())
        torch.testing.assert_close(ref[0,0], F.normalize(torch.tensor([0., 1., 1.]), dim=0))
        m.centers[0] *= -1
        other, _ = m.references(ids, True)
        torch.testing.assert_close(ref[0], other[0])
        self.assertFalse(torch.allclose(ref[1], other[1]))
        included, _ = m.references(ids, False)
        self.assertFalse(torch.allclose(other[0], included[0]))

    def test_before_update_void_and_resume(self):
        m = RegionMemory(3, 2, 3)
        self.assertEqual(len(list(m.parameters())), 0)
        f = torch.randn(2, 3, 1, 2, requires_grad=True)
        gt = torch.zeros(2, 16, 32, dtype=torch.long)
        gt[:, :, 16:] = 1
        ids = torch.tensor([0, 1])
        ce, count, cov = m(f, gt, ids, True)
        self.assertEqual((ce.item(), count.item(), cov.item()), (0., 0., 1.))
        self.assertFalse(m.centers.requires_grad)
        restored = RegionMemory(3, 2, 3)
        restored.load_state_dict(m.state_dict())
        gt[0, :5, :16] = 255
        gt[1, :, 16:] = 255
        loss, n, cov = m(f, gt, ids, True)
        self.assertEqual((n.item(), cov.item()), (2., .5))
        torch.testing.assert_close(loss, restored(f, gt, ids, True)[0])
        loss.backward()
        self.assertGreater(f.grad.norm().item(), 0.)
        self.assertTrue(torch.isfinite(f.grad).all())
        self.assertEqual(f.grad[0, :, :, 0].count_nonzero().item(), 0)
        previous = m.centers.clone()
        ce, n, _ = m(f, torch.full_like(gt, 255), ids, True)
        self.assertEqual(ce.item(), 0.)
        torch.testing.assert_close(previous, m.centers)
        with self.assertRaises(RuntimeError):
            m.eval()(f, gt, ids, True)

    def test_duplicate_regions(self):
        x = RegionMemory(2, 2, 4)
        y = RegionMemory(2, 2, 4)
        ids = torch.tensor([1,1])
        gt = torch.zeros(2,16,16, dtype=torch.long)
        f = torch.randn(2,4,1,1)
        x(f, gt, ids, True)
        y(f.flip(0), gt, ids, True)
        torch.testing.assert_close(x.state_dict(), y.state_dict())
        self.assertEqual(x.seen.sum().item(), 1)


if __name__ == '__main__':
    unittest.main()
