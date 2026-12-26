"""CPU tests for scope, geometry, matching, loss and gradient isolation."""
import copy
from pathlib import Path
import sys
import unittest

import torch
from mmcv.ops import point_sample
from mmengine.config import Config
from mmengine.structures import PixelData
from mmseg.registry import MODELS
from mmseg.structures import SegDataSample
from mmseg.utils import register_all_modules

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mosaictune.models.segmentors.uda_padding_screen import (  # noqa: E402
    _TARGET_PADDING, ValidPoints, retained_target_padding)


class PaddingScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        register_all_modules(init_default_scope=True)
        cfg = Config.fromfile(ROOT / 'configs/DA/dinov2/mosaictune_v2_screen/u2r_padding_only.py')
        config = cfg.model.decode_head
        config.num_queries = 8
        config.train_cfg.num_points = 256
        stock_cfg = copy.deepcopy(config)
        stock_cfg.type = 'Mask2FormerHead'
        cls.stock = MODELS.build(stock_cfg)
        cls.masked = MODELS.build(config)

    @staticmethod
    def sample(labels, invalid=None):
        sample = SegDataSample(metainfo=dict(img_shape=tuple(labels.shape)))
        sample.gt_sem_seg = PixelData(data=labels[None])
        if invalid is not None:
            sample.set_field(PixelData(data=invalid[None]), _TARGET_PADDING)
        return sample

    def test_classmix_keeps_source_truth_over_target_padding(self):
        src = torch.zeros(12, 16, dtype=torch.bool)
        src[6:, 10:] = True
        mask = retained_target_padding(src, (2, 3, 1, 4))
        expected = torch.ones_like(src)
        expected[1:8, 2:13] = False
        expected[src] = False
        self.assertTrue(torch.equal(mask, expected))
        self.assertFalse(retained_target_padding(src, (0, 0, 0, 0)).any())

    def test_bilinear_points_do_not_read_padding(self):
        invalid = torch.zeros(12, 16, dtype=torch.bool)
        invalid[8:] = True
        invalid[3:7, 6:11] = True
        coordinates = ValidPoints(~invalid).sample(3, 16000)
        values = point_sample(invalid[None, None].float().expand(3, -1, -1, -1), coordinates)
        self.assertEqual(float(values.max()), 0.)

    def test_unmasked_loss_is_exactly_stock(self):
        y = torch.zeros(12, 16, dtype=torch.long)
        y[2:7, 1:8] = 2
        samples = [self.sample(y), self.sample(y.roll(2, 1))]
        scores = [torch.randn(2, 8, 8), torch.randn(2, 8, 8)]
        predictions = [torch.randn(2, 8, 12, 16), torch.randn(2, 8, 12, 16)]
        losses = []
        for head in (self.stock, self.masked):
            gt, metas = head._seg_data_to_instance_data(samples)
            torch.manual_seed(412)
            losses.append(head.loss_by_feat(scores, predictions, gt, metas))
        self.assertEqual(losses[0].keys(), losses[1].keys())
        for key in losses[0]:
            torch.testing.assert_close(losses[0][key], losses[1][key], rtol=0., atol=0.)

    def test_masked_logits_and_labels_do_not_change_matching_or_losses(self):
        invalid = torch.zeros(12, 16, dtype=torch.bool)
        invalid[8:] = True
        invalid[:6, 13:] = True
        y = torch.zeros(12, 16, dtype=torch.long)
        y[2:6, 1:8] = 2
        scores = [torch.randn(2, 8, 8), torch.randn(2, 8, 8)]
        base = [torch.randn(2, 8, 12, 16), torch.randn(2, 8, 12, 16)]
        runs = []
        for invalid_class in (4, 6):
            samples = [self.sample(y.masked_fill(invalid, invalid_class), invalid), self.sample(y)]
            gt, metas = self.masked._seg_data_to_instance_data(samples)
            self.assertEqual(gt[0].labels.tolist(), [0, 2])
            predictions = [item.clone() for item in base]
            for item in predictions:
                item[0, :, invalid] += 100 * (invalid_class - 5)
                item.requires_grad_()
            torch.manual_seed(615)
            assignments = self.masked._get_targets_single(scores[0][0], predictions[0][0], gt[0], metas[0])
            torch.manual_seed(437)
            losses = self.masked.loss_by_feat(scores, predictions, gt, metas)
            sum(losses.values()).backward()
            for item in predictions:
                self.assertEqual(item.grad[0, :, invalid].count_nonzero().item(), 0)
                self.assertGreater(item.grad[0, :, ~invalid].count_nonzero().item(), 0)
            runs.append((assignments[0], assignments[4], losses))
        for i in (0, 1):
            torch.testing.assert_close(runs[0][i], runs[1][i], rtol=0., atol=0.)
        for key in runs[0][2]:
            torch.testing.assert_close(runs[0][2][key], runs[1][2][key], rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
