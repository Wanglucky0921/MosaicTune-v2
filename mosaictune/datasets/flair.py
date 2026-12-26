"""FLAIR1 manifest dataset with explicit RGB and 13-class label semantics."""
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from mmcv.transforms import BaseTransform
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS, TRANSFORMS, METRICS
from mmseg.evaluation.metrics import IoUMetric


@DATASETS.register_module()
class FLAIRManifestDataset(BaseSegDataset):
    METAINFO = dict(
        classes=('building', 'pervious_surface', 'impervious_surface', 'bare_soil',
                 'water', 'coniferous', 'deciduous', 'brushwood', 'vineyard',
                 'herbaceous_vegetation', 'agricultural_land', 'plowed_land', 'other'),
        palette=[(219, 14, 154), (147, 142, 123), (248, 12, 0), (169, 113, 1),
                 (21, 83, 174), (25, 74, 38), (70, 228, 131), (243, 166, 13),
                 (102, 0, 130), (85, 255, 0), (255, 243, 13), (228, 223, 124), (0, 0, 0)],
    )

    def __init__(self, unlabeled=False, **kwargs):
        self.unlabeled = unlabeled
        super().__init__(img_suffix='.tif', seg_map_suffix='.tif', reduce_zero_label=False, **kwargs)

    def load_data_list(self):
        items = []
        for line in Path(self.ann_file).read_text().splitlines():
            row = json.loads(line)
            item = dict(img_path=str(Path(self.data_root) / row['image']),
                        label_map=None, reduce_zero_label=False, seg_fields=[],
                        flair_domain=row['domain'], flair_zone=row['zone'])
            if self.unlabeled:
                if 'mask' in row:
                    raise ValueError('Unlabeled FLAIR manifest must not contain mask paths')
            else:
                item['seg_map_path'] = str(Path(self.data_root) / row['mask'])
            items.append(item)
        return items


@TRANSFORMS.register_module()
class LoadFLAIRRGB(BaseTransform):
    def transform(self, results):
        raw = tifffile.imread(results['img_path'])
        if raw.shape != (512, 512, 5) or raw.dtype != np.uint8:
            raise ValueError(f'Unexpected FLAIR image {results["img_path"]}: {raw.shape}/{raw.dtype}')
        # MMSeg photometric transforms expect BGR. Preprocessor restores RGB.
        results['img'] = np.ascontiguousarray(raw[..., [2, 1, 0]])
        results['img_shape'] = results['ori_shape'] = raw.shape[:2]
        return results


@TRANSFORMS.register_module()
class LoadFLAIRAnnotations(BaseTransform):
    def transform(self, results):
        raw = cv2.imread(results['seg_map_path'], cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape != (512, 512):
            raise ValueError(f'Invalid FLAIR mask: {results["seg_map_path"]}')
        valid = (raw >= 1) & (raw <= 19)
        if not np.all(valid | (raw == 0) | (raw == 255)):
            raise ValueError(f'Unexpected label ids: {np.unique(raw)}')
        labels = np.full(raw.shape, 255, dtype=np.uint8)
        labels[valid] = np.minimum(raw[valid], 13) - 1
        results['gt_seg_map'] = labels
        results['seg_fields'].append('gt_seg_map')
        return results


@METRICS.register_module()
class FLAIRIoUMetric(IoUMetric):
    """Save class metrics directly from accumulators, never parse log tables."""
    def __init__(self, report_path=None, **kwargs):
        self.report_path = report_path
        super().__init__(**kwargs)

    def compute_metrics(self, results):
        summary = super().compute_metrics(results)
        totals = [sum(values) for values in zip(*results)]
        arrays = self.total_area_to_metrics(*totals, metrics=self.metrics,
                                           nan_to_num=self.nan_to_num, beta=self.beta)
        summary['mIoU12'] = float(np.round(np.nanmean(arrays['IoU'][:12]) * 100, 2))
        if self.report_path:
            per_class = {}
            for i, name in enumerate(self.dataset_meta['classes']):
                per_class[name] = {k: (float(v[i] * 100) if np.isfinite(v[i]) else None)
                                   for k, v in arrays.items() if k != 'aAcc'}
                per_class[name]['gt_pixels'] = int(totals[3][i])
            path = Path(self.report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(metrics={k: float(v) for k, v in summary.items()},
                                            per_class=per_class), indent=2) + '\n')
        return summary
