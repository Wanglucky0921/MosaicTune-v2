"""Eight-class OEM manifests; raw labels are remapped once by the preparer.

Processed labels are 0..7, with raw unlabeled=0 / 255 represented as 255.
Never apply reduce_zero_label a second time to these processed PNG masks.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from mmseg.datasets import BaseSegDataset
from mmseg.models import SegDataPreProcessor
from mmseg.registry import DATASETS, MODELS, TRANSFORMS


@DATASETS.register_module()
class OpenEarthMapGeoDataset(BaseSegDataset):
    METAINFO = dict(
        classes=('bareland', 'rangeland', 'developed_space', 'road', 'tree',
                 'water', 'agricultural_land', 'building'),
        palette=[(128, 0, 0), (0, 255, 36), (148, 148, 148), (255, 255, 255),
                 (34, 97, 38), (0, 69, 255), (75, 181, 73), (222, 31, 7)],
    )

    def __init__(self, unlabeled=False, **kwargs):
        self.unlabeled = unlabeled
        if kwargs.pop('reduce_zero_label', False):
            raise ValueError('OEM processed masks already use class ids 0..7')
        super().__init__(img_suffix='.png', seg_map_suffix='.png',
                         reduce_zero_label=False, **kwargs)

    def load_data_list(self):
        root = Path(self.data_root).resolve()
        items, seen = [], set()
        for line in Path(self.ann_file).read_text().splitlines():
            row = json.loads(line)
            if row['id'] in seen:
                raise ValueError(f'Duplicate OEM manifest id: {row["id"]}')
            seen.add(row['id'])
            item = dict(label_map=None, reduce_zero_label=False, seg_fields=[],
                        oem_region=row['region'], oem_id=row['id'])
            keys = [('image', 'img_path')]
            if self.unlabeled:
                if 'mask' in row:
                    raise ValueError('Unlabeled OEM manifest contains a mask path')
            else:
                keys.append(('mask', 'seg_map_path'))
            for source_key, target_key in keys:
                path = (root / row[source_key]).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f'Invalid OEM manifest path: {path}')
                item[target_key] = str(path)
            items.append(item)
        if not items:
            raise ValueError(f'Empty OEM manifest: {self.ann_file}')
        return items


@TRANSFORMS.register_module()
class LoadOpenEarthMapAnnotations(BaseTransform):
    """Read processed ids without any implicit zero-label reduction."""
    def transform(self, results):
        labels = cv2.imread(results['seg_map_path'], cv2.IMREAD_UNCHANGED)
        if labels is None or labels.ndim != 2 or labels.dtype != np.uint8:
            raise ValueError(f'Invalid processed OEM mask: {results["seg_map_path"]}')
        if not np.all((labels < 8) | (labels == 255)):
            raise ValueError(f'Invalid processed OEM ids: {np.unique(labels)}')
        results['gt_seg_map'] = labels
        results.setdefault('seg_fields', []).append('gt_seg_map')
        return results


@TRANSFORMS.register_module()
class EnsureOpenEarthMapMinSize(BaseTransform):
    """Minimally upscale short tiles for TRAINING only; never distort aspect.

    Some official OEM tiles (e.g. Rio) have a side below 512. Padding an
    unlabeled target would make DACS train on artificial pseudo-label regions.
    All methods therefore share this same, explicitly documented exception.
    """
    def __init__(self, min_size=512):
        self.min_size = min_size

    def transform(self, results):
        height, width = results['img'].shape[:2]
        if min(height, width) >= self.min_size:
            return results
        ratio = self.min_size / min(height, width)
        new_width, new_height = math.ceil(width * ratio), math.ceil(height * ratio)
        results['img'] = cv2.resize(results['img'], (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        for key in results.get('seg_fields', []):
            results[key] = cv2.resize(results[key], (new_width, new_height), interpolation=cv2.INTER_NEAREST)
        results['img_shape'] = (new_height, new_width)
        results['scale_factor'] = (new_width / width, new_height / height)
        return results


@MODELS.register_module()
class OpenEarthMapDataPreProcessor(SegDataPreProcessor):
    """Add padding metadata for unlabeled DACS inputs, without dummy labels."""
    def forward(self, data, training=False):
        output = super().forward(data, training=training)
        for sample in output.get('data_samples') or []:
            if sample.get('pad_shape') is None:
                sample.set_metainfo(dict(pad_shape=output['inputs'].shape[-2:]))
        return output
