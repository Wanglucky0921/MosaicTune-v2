"""CPU checks. No external weights, datasets or training runs are needed."""
from pathlib import Path
import unittest

import torch
from mmengine.config import Config
from mmseg.registry import DATASETS, HOOKS, METRICS, MODELS
from mmseg.utils import register_all_modules

import mosaictune


ROOT = Path(__file__).resolve().parents[1]


def configs():
    yield from sorted((ROOT / 'configs/DG').rglob('*.py'))
    yield from sorted((ROOT / 'configs/DA').rglob('*.py'))
    for path in sorted((ROOT / 'projects').glob('*/*.py')):
        if '_base_ =' in path.read_text():
            yield path


class TestStandalone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_all_modules()

    def test_entry_points(self):
        for path in configs():
            with self.subTest(config=path.relative_to(ROOT)):
                cfg = Config.fromfile(path)
                self.assertIsNotNone(MODELS.get(cfg.model.type))
                self.assertIsNotNone(MODELS.get(cfg.model.backbone.type))
                self.assertIsNotNone(MODELS.get(cfg.model.decode_head.type))
                self.assertIsNotNone(DATASETS.get(cfg.train_dataloader.dataset.type))
                self.assertIsNotNone(METRICS.get(cfg.test_evaluator.type))
                for hook in cfg.get('custom_hooks', []):
                    self.assertIsNotNone(HOOKS.get(hook.type))
                self.assertEqual(cfg.optim_wrapper.type, 'MosaicTuneOptimWrapper')
                self.assertEqual(cfg.model.backbone.mosaic_rank, 96)
                self.assertEqual(cfg.model.backbone.init_cfg.checkpoint,
                                 'checkpoints/dinov2_converted.pth')
                self.assertFalse({'adapter_dim', 'earth_dim', 'cutoff_ratio'} &
                                 set(cfg.model.backbone))

    def test_unlabeled_target(self):
        for path in configs():
            # Historical DA intentionally preserves the original target pipeline.
            if path.parent == ROOT / 'configs/DA/dinov2/mosaictune_v2':
                continue
            cfg = Config.fromfile(path)
            tgt = cfg.train_dataloader.dataset.get('target_dataset')
            if tgt is None:
                continue
            with self.subTest(config=path.relative_to(ROOT)):
                self.assertNotIn('seg_map_path', tgt.get('data_prefix', {}))
                self.assertFalse(any('Annotations' in op.type for op in tgt.pipeline))
                for op in tgt.pipeline:
                    if op.type == 'RandomCrop':
                        self.assertEqual(op.get('cat_max_ratio', 1.), 1.)

    def test_paired_variants(self):
        folder = ROOT / 'projects/mosaic_ablation'
        warm, plain, query, uniform = [Config.fromfile(folder / name)
                                      for name in ('uda_warm.py', 'uda.py',
                                                   'uda_query.py', 'uda_uniform.py')]
        self.assertEqual(warm.train_cfg.max_iters, 4000)
        self.assertEqual(warm.param_scheduler[0].end, 20000)
        self.assertEqual(plain.model.type, 'OpenEarthMapDACS')
        for cfg, mode in [(query, 'query'), (uniform, 'uniform')]:
            self.assertEqual(cfg.model.backbone, plain.model.backbone)
            self.assertEqual(cfg.model.evidence_mode, mode)
            self.assertEqual(cfg.model.decode_head.type, 'EvidenceHead')
            self.assertEqual(cfg.train_cfg.max_iters, 20000)

    def test_backbone(self):
        torch.manual_seed(0)
        model = mosaictune.MosaicTuneV2DinoVisionTransformer(
            img_size=64, patch_size=8, embed_dim=64, depth=4, num_heads=4,
            block_chunks=0, out_indices=(0, 1, 2, 3), mosaic_rank=16,
            mosaic_stage_boundaries=(1, 2, 3, 4), tune_layer_norm=True)
        model.eval()
        self.assertFalse(model.blocks[0].attn.qkv.weight.requires_grad)
        self.assertTrue(model.mosaic_adapters[0].mosaic_down.weight.requires_grad)
        with torch.inference_mode():
            features = model(torch.randn(1, 3, 64, 64))
        self.assertEqual([tuple(t.shape) for t in features],
                         [(1, 64, n, n) for n in (32, 16, 8, 4)])
        self.assertTrue(all(torch.isfinite(t).all() for t in features))


if __name__ == '__main__':
    unittest.main()
