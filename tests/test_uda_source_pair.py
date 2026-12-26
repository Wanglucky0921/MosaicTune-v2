"""A3 checks: equal-class gradients, ignored pixels, and source-only scope."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from mmengine.structures import PixelData
from mmseg.structures import SegDataSample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mosaictune.models.segmentors.uda_paired_screen import PairedMosaicDACS  # noqa: E402
from mosaictune.models.segmentors.uda_source_pair import (  # noqa: E402
    SourcePairMosaicDACS, balanced_pair_loss, source_pair_margin)


class SourcePairChecks(unittest.TestCase):
    def test_margin_matches_two_channels_of_the_semantic_map(self):
        torch.manual_seed(7)
        classes = torch.randn(2, 11, 8)
        masks = torch.randn(2, 11, 8, 12)
        whole = torch.einsum('bqc,bqhw->bchw', classes.softmax(-1)[..., :-1], masks.sigmoid())
        torch.testing.assert_close(source_pair_margin(classes, masks, 0, 6), whole[:, 6]-whole[:, 0])

    def test_even_class_weight_and_correct_signed_gradients(self):
        margin = torch.zeros(1, 2, 4, requires_grad=True)
        gt = torch.tensor([[[0, 0, 0, 0], [0, 6, 3, 255]]])
        loss, active, bg, ag = balanced_pair_loss(margin, gt, 0, 6)
        self.assertEqual((bool(active), int(bg), int(ag)), (True, 5, 1))
        loss.backward()
        torch.testing.assert_close(margin.grad[gt == 0].sum(), torch.tensor(.25))
        torch.testing.assert_close(margin.grad[gt == 6].sum(), torch.tensor(-.25))
        self.assertFalse(bool(margin.grad[(gt != 0) & (gt != 6)].any()))

    def test_one_sided_or_empty_supervision_is_a_noop(self):
        for label in (0, 6, 255):
            margin = torch.randn(2, 2, 3, requires_grad=True)
            gt = torch.full((2, 8, 12), label)
            loss, active, _, _ = balanced_pair_loss(margin, gt, 0, 6)
            loss.backward()
            self.assertFalse(bool(active))
            self.assertEqual(float(loss), 0.)
            self.assertFalse(bool(margin.grad.any()))

    def test_source_branch_reuses_head_once_and_does_not_touch_mix(self):
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.native_head_calls = 0

            def _seg_data_to_instance_data(self, samples):
                return samples, None

            def forward(self, x, samples):
                self.native_head_calls += 1
                return [torch.zeros(1, 2, 8)], [torch.zeros(1, 2, 2, 2)]

            def loss_by_feat(self, cl, ms, gt, metas):
                return dict(loss_cls=torch.tensor(4.))

            def loss(self, x, samples, cfg):
                return dict(loss_cls=torch.tensor(7.))

        def paired_step(m, data, wrapper, iter=None):
            out = m._decode_head_forward_train(None, data['source'])
            out.update({'mix_' + key: .5*value for key, value in
                        m._decode_head_forward_train(None, data['mixed']).items()})
            return out

        model = SourcePairMosaicDACS.__new__(SourcePairMosaicDACS)
        torch.nn.Module.__init__(model)
        model.decode_head = Head()
        model.train_cfg = None
        model.source_pair_classes = (0, 6)
        model.source_pair_weight = 2.
        model.pseudo_label_start_iter = 4000
        sample = SegDataSample()
        sample.gt_sem_seg = PixelData(data=torch.tensor([[[0, 6], [0, 255]]]))
        data = dict(source=[sample], mixed=[sample])
        with patch.object(PairedMosaicDACS, 'train_step', paired_step):
            plain = model.train_step(data, None, iter=4000)
            anchored = model.train_step(data, None, iter=4001)
        self.assertNotIn('decode.loss_source_pair', plain)
        self.assertNotIn('mix_decode.loss_source_pair', anchored)
        self.assertGreater(float(anchored['decode.loss_source_pair']), 0.)
        self.assertEqual(float(anchored['mix_decode.loss_cls']), float(plain['mix_decode.loss_cls']))
        self.assertEqual(model.decode_head.native_head_calls, 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
