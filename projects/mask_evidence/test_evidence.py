"""Run with python -m unittest projects.mask_evidence.test_evidence from repo root."""
import unittest

import torch
from mmengine.config import Config
from mmengine.structures import PixelData
from mmseg.registry import MODELS
from mmseg.structures import SegDataSample
from mmseg.utils import register_all_modules

import mosaictune  # noqa: F401
from .evidence import class_weights, evidence, valid_pixels
from .model import _FIELD
from mosaictune.models.segmentors.uda_padding_screen import _TARGET_PADDING


class TestEvidence(unittest.TestCase):
    def test_visibility_and_uniform_control(self):
        pseudo = torch.tensor([[[0, 1, 1], [1, 2, 2]]])
        source = torch.tensor([[[0, 2, 255], [0, 1, 1]]])
        pasted = torch.tensor([[[True, False, True], [False, False, False]]])
        cls = torch.tensor([[[0., 0., 0., 0.], [0., 0., 0., 0.]]], requires_grad=True)
        masks = torch.zeros((1, 2, 2, 3))
        masks[0, 0, 1, 1] = torch.log(torch.tensor(3.))
        valid = valid_pixels(pseudo, [(0, 1, 0, 0)])
        w, count, src = evidence(cls, masks, pseudo, source, pasted, valid)
        self.assertFalse(w.requires_grad)
        self.assertEqual(count.tolist(), [[0, 2, 1]])
        self.assertEqual(src.tolist(), [[True, False, False]])
        query = class_weights(w, count, src, 'query')
        uniform = class_weights(w, count, src, 'uniform')
        torch.testing.assert_close(query, torch.tensor([[1., .125, .1875, 1.]]))
        torch.testing.assert_close(uniform, torch.tensor([[1., .15625, .15625, 1.]]))
        self.assertEqual(query.sum(), uniform.sum())
        self.assertTrue((class_weights(w, count, ~src, 'uniform') == 1).all())
        self.assertTrue((class_weights(w, count, torch.ones_like(src), 'query') == 1).all())
        with self.assertRaises(ValueError):
            valid_pixels(pseudo, [(1, 2, 0, 0)])

    def test_channel_scale_initialization(self):
        from .static_gate import ChannelScaleMixer, SelectiveMomentRestoreMixer
        x = torch.randn(2, 96, 8, 8)
        torch.manual_seed(71)
        dynamic = SelectiveMomentRestoreMixer(rank=96, num_layers=6)
        draw = torch.rand(3)
        torch.manual_seed(71)
        static = ChannelScaleMixer(rank=96, num_layers=6)
        torch.testing.assert_close(draw, torch.rand(3))
        torch.testing.assert_close(dynamic(x, 2), static(x, 2))
        removed = set(dynamic.state_dict()) - set(static.state_dict())
        self.assertEqual(sum(dynamic.state_dict()[key].numel() for key in removed), 7032)
        static(x, 2).sum().backward()
        self.assertGreater(float(static.mosaic_restore_logit.grad[2].abs().sum()), 0.)

    def test_matching_and_loss_gradients(self):
        register_all_modules()
        torch.manual_seed(39)
        for cfg_name in ('urban', 'oem'):
            cfg = Config.fromfile(f'projects/mask_evidence/{cfg_name}.py')
            head = MODELS.build(cfg.model.decode_head)
            n = head.num_classes
            sample = SegDataSample(metainfo=dict(img_shape=(32, 32)))
            y = torch.zeros((1, 32, 32), dtype=torch.long)
            y[:, :, 16:] = 1
            sample.gt_sem_seg = PixelData(data=y)
            if cfg_name == 'urban':
                padding = torch.zeros_like(y, dtype=torch.bool)
                padding[:, -5:, :] = True
                sample.set_field(PixelData(data=padding), _TARGET_PADDING)
            logits = torch.randn(1, head.num_queries, n + 1, requires_grad=True)
            masks = torch.randn(1, head.num_queries, 16, 16, requires_grad=True)

            def evaluate(w):
                if w is not None:
                    sample.set_field(w, _FIELD)
                gt, meta = head._seg_data_to_instance_data([sample])
                torch.manual_seed(531)
                losses = head._loss_by_feat_single(logits, masks, gt, meta)
                return losses, torch.autograd.grad(sum(losses), (logits, masks))

            base, (old_cls, old_mask) = evaluate(None)
            weights = torch.ones(n+1)
            weights[1] = .25
            changed, (new_cls, new_mask) = evaluate(weights)
            self.assertTrue(changed[0] < base[0])
            for before, after in zip(base[1:], changed[1:]):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
            torch.testing.assert_close(old_mask, new_mask, rtol=0, atol=0)
            diff = (old_cls != new_cls).any(-1)
            self.assertEqual(int(diff.sum()), 1)
            torch.testing.assert_close(new_cls[diff], old_cls[diff] * .25)


if __name__ == '__main__':
    unittest.main()
