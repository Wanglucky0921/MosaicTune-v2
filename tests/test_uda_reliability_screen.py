"""CPU checks for the isolated, class-conditional U→R A2 screening arm."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from mmseg.evaluation.metrics.iou_metric import IoUMetric

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mosaictune.hooks.uda_confusion_metric import UDAConfusionMetric  # noqa: E402
from mosaictune.models.segmentors.uda_reliability_screen import (  # noqa: E402
    keep_point_support, reject_low_margin)


class ReliabilityChecks(unittest.TestCase):
    def test_class_conditional_cap_even_with_different_confidence_scales(self):
        pseudo = torch.tensor([[[0] * 10 + [1] * 10 + [2] * 3]])
        margin = torch.tensor([[[.01, .02] + [.35] * 8 + [.55, .56] + [.90] * 8 + [.01] * 3]])
        rejected, counts = reject_low_margin(pseudo, margin, torch.ones_like(pseudo).bool(),
                                             3, .2, 64, 4)
        self.assertEqual(counts.tolist(), [10, 10, 3])
        self.assertEqual(rejected.nonzero()[:, -1].tolist(), [0, 1, 10, 11])

    def test_no_split_of_tied_bin_no_use_of_padding_or_source(self):
        pseudo = torch.zeros((1, 2, 5), dtype=torch.long)
        margin = torch.tensor([[[.01, .01, .01, .9, .9], [.9, .9, .9, .0, .0]]])
        retained = torch.tensor([[[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]], dtype=torch.bool)
        rejected, counts = reject_low_margin(pseudo, margin, retained, 2, .25, 64, 1)
        self.assertEqual(counts.tolist(), [8, 0])
        self.assertFalse(rejected.any().item())
        rejected, _ = reject_low_margin(pseudo, margin, retained, 2, .5, 64, 1)
        self.assertEqual(rejected.sum().item(), 3)
        self.assertFalse((rejected & ~retained).any().item())

    def test_fallback_only_where_no_bilinear_cells_survive(self):
        pad_invalid = torch.zeros((2, 4, 4), dtype=torch.bool)
        pad_invalid[:, 3] = True
        reject = ~pad_invalid.clone()
        reject[1, :2, :2] = False
        actual = keep_point_support(pad_invalid, reject)
        self.assertFalse(actual[0].any().item())
        torch.testing.assert_close(actual[1], reject[1])
        self.assertTrue((~(pad_invalid | actual))[1, :2, :2].all().item())

    def test_confusion_matches_stock_metric_and_excludes_ignore(self):
        sample = {'pred_sem_seg': {'data': torch.tensor([[[0, 1, 0], [1, 1, 0]]])},
                  'gt_sem_seg': {'data': torch.tensor([[[0, 0, 255], [1, 1, 1]]])}}
        truth = [[1, 1], [1, 2]]
        with tempfile.TemporaryDirectory() as work:
            metric = UDAConfusionMetric(report_path=str(Path(work) / 'metrics.json'))
            stock = IoUMetric()
            for evaluator in (metric, stock):
                evaluator.dataset_meta = {'classes': ('background', 'agricultural')}
                evaluator.process({}, [sample])
            self.assertEqual(metric.compute_metrics(metric.results), stock.compute_metrics(stock.results))
            self.assertEqual(json.loads((Path(work) / 'confusion.json').read_text())['counts'], truth)


if __name__ == '__main__':
    unittest.main(verbosity=2)
