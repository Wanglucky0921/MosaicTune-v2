"""Generic UDA benchmark audits and accumulator-based JSON metric reports.

Reuse the tested FLAIR runtime's BF16 backbone, fused attention, frozen-teacher
audit and EMA-preserving checkpoints; no changes to MosaicTune or DACS losses.
"""
import json
from pathlib import Path

import numpy as np
import torch
from mmseg.evaluation.metrics.iou_metric import IoUMetric
from mmseg.registry import HOOKS, METRICS

from .flair_runtime import FLAIRRuntimeHook


@HOOKS.register_module()
class UDABenchmarkRuntimeHook(FLAIRRuntimeHook):
    def before_train(self, runner):
        super().before_train(runner)
        audit = json.loads(Path(runner.work_dir, 'flair_audit.json').read_text())
        audit.update(protocol='Mosaic-UDA-fixed20k-v1',
                     target_validation_for_selection=False,
                     checkpoint_selection='fixed final iteration',
                     max_iters=runner.max_iters,
                     pseudo_label_start_iter=runner.model.pseudo_label_start_iter)
        Path(runner.work_dir, 'uda_audit.json').write_text(
            json.dumps(audit, indent=2) + '\n')

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        super().after_train_iter(runner, batch_idx, data_batch, outputs)
        for name, value in (outputs or {}).items():
            if not bool(torch.isfinite(torch.as_tensor(value)).all()):
                raise FloatingPointError(f'Non-finite {name} at iteration {runner.iter}')
        if runner.iter > runner.model.pseudo_label_start_iter:
            if not any(name.startswith('mix_') for name in (outputs or {})):
                raise RuntimeError('DACS mixed-target loss is missing after warmup')


@METRICS.register_module()
class UDABenchmarkIoUMetric(IoUMetric):
    """Same official IoUMetric calculation, plus per-class/micro accumulators."""
    def __init__(self, report_path=None, **kwargs):
        self.report_path = report_path
        super().__init__(**kwargs)

    def compute_metrics(self, results):
        summary = super().compute_metrics(results)
        if self.report_path:
            totals = [sum(values) for values in zip(*results)]
            arrays = self.total_area_to_metrics(
                *totals, metrics=self.metrics, nan_to_num=self.nan_to_num,
                beta=self.beta)
            per_class = {}
            for i, name in enumerate(self.dataset_meta['classes']):
                per_class[name] = {
                    key: float(value[i] * 100) if np.isfinite(value[i]) else None
                    for key, value in arrays.items() if key != 'aAcc'}
                per_class[name]['gt_pixels'] = int(totals[3][i])
            path = Path(self.report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(metrics={k: float(v) for k, v in summary.items()},
                           per_class=per_class, evaluated_samples=len(results))
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
            temporary.replace(path)
        return summary
