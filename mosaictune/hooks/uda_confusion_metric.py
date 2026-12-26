"""U→R terminal evaluation: retain the confusion counts without saving masks."""
import json
from pathlib import Path

import torch
from mmseg.registry import METRICS

from .uda_benchmark_runtime import UDABenchmarkIoUMetric


@METRICS.register_module()
class UDAConfusionMetric(UDABenchmarkIoUMetric):
    def process(self, data_batch, data_samples):
        if self.format_only or self.output_dir is not None:
            raise ValueError('Confusion reporting requires labeled evaluation, without PNG export')
        n = len(self.dataset_meta['classes'])
        for sample in data_samples:
            pred = sample['pred_sem_seg']['data'].long().reshape(-1)
            label = sample['gt_sem_seg']['data'].to(device=pred.device, dtype=torch.long).reshape(-1)
            valid = label != self.ignore_index
            pairs = label[valid] * n + pred[valid]
            self.results.append(torch.bincount(pairs, minlength=n*n).reshape(n, n).cpu())

    def compute_metrics(self, results):
        areas = []
        for matrix in results:
            right = matrix.diag()
            predicted, actual = matrix.sum(0), matrix.sum(1)
            areas.append((right, predicted + actual - right, predicted, actual))
        metrics = super().compute_metrics(areas)
        if self.report_path:
            matrix = torch.stack(results).sum(0)
            path = Path(self.report_path).with_name('confusion.json')
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(classes=list(self.dataset_meta['classes']),
                orientation='rows=ground truth, columns=prediction; ignored pixels excluded',
                evaluated_samples=len(results), counts=matrix.tolist()), indent=2) + '\n')
            temporary.replace(path)
        return metrics
