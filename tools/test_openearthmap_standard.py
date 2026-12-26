"""OpenEarthMap evaluation via tools/test.py, with additional regional counts."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import test as test_cli  # noqa: E402
from mmseg.registry import METRICS  # noqa: E402
from mosaictune.hooks.uda_confusion_metric import UDAConfusionMetric  # noqa: E402


@METRICS.register_module()
class OpenEarthMapRegionMetric(UDAConfusionMetric):
    """Carry the region with its matrix through MMEngine collection and trimming."""

    def process(self, data_batch, data_samples):
        for index, sample in enumerate(data_samples):
            image = sample.get('img_path') or data_batch['data_samples'][index].get('img_path')
            path = Path(image)
            if path.parent.parent.name != 'images' or path.suffix != '.png':
                raise ValueError(f'Expected images/<region>/<tile>.png, got {path}')
            super().process(data_batch, [sample])
            self.results[-1] = (path.parent.name, self.results[-1])

    def _region_report(self, matrix, size):
        right = matrix.diag()
        predicted, actual = matrix.sum(0), matrix.sum(1)
        values = self.total_area_to_metrics(
            right, predicted + actual - right, predicted, actual,
            self.metrics, self.nan_to_num, self.beta)
        metrics = {key if key == 'aAcc' else 'm' + key:
                   float(np.round(np.nanmean(arr) * 100, 2)) if np.isfinite(arr).any() else None
                   for key, arr in values.items()}
        per_class = {}
        for i, name in enumerate(self.dataset_meta['classes']):
            row = {key: float(arr[i] * 100) if np.isfinite(arr[i]) else None
                   for key, arr in values.items() if key != 'aAcc'}
            row['gt_pixels'] = int(actual[i])
            per_class[name] = row
        return dict(evaluated_samples=size, counts=matrix.tolist(),
                    metrics=metrics, per_class=per_class)

    def compute_metrics(self, results):
        matrices = [matrix for _, matrix in results]
        # Keep the global UDAConfusionMetric -> UDABenchmarkIoUMetric path intact.
        summary = super().compute_metrics(matrices)
        if self.report_path:
            groups = defaultdict(list)
            for region, matrix in results:
                groups[region].append(matrix)
            regions = {region: self._region_report(torch.stack(group).sum(0), len(group))
                       for region, group in sorted(groups.items())}
            path = Path(self.report_path).with_name('regions.json')
            total = json.loads(path.with_name('confusion.json').read_text())
            if (sum(r['evaluated_samples'] for r in regions.values()) != total['evaluated_samples']
                    or sum(torch.tensor(r['counts']) for r in regions.values()).tolist() != total['counts']):
                raise RuntimeError('Regional counts do not match the global confusion matrix')
            payload = dict(classes=total['classes'], orientation=total['orientation'],
                           evaluated_samples=total['evaluated_samples'], regions=regions)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
            temporary.replace(path)
        return summary


if __name__ == '__main__':
    # Reuse the original CLI, including all caller-supplied config overrides.
    args = test_cli.parse_args()
    args.cfg_options = {'test_evaluator.type': 'OpenEarthMapRegionMetric',
                        'test_evaluator.report_path': str(Path(args.work_dir) / 'metrics.json'),
                        **(args.cfg_options or {})}
    test_cli.main(args)
