"""MosaicTune-v2 r2u: strict unlabeled-target UDA, fixed 20k endpoint."""
_base_ = ["../mosaictune_v2/r2u.py"]

custom_imports = dict(
    imports=["mosaictune.hooks.uda_benchmark_runtime"],
    allow_failed_imports=False)
model = dict(data_preprocessor=dict(type='FLAIRDataPreProcessor'))
# Same resize/photometric augmentation as the original configs, but no target
# annotations and no annotation-dependent crop acceptance.
target_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="RandomResize", scale=(512, 512),
         ratio_range=(0.5, 2.0), keep_ratio=True),
    dict(type="RandomCrop", crop_size=(512, 512), cat_max_ratio=1.0),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
train_dataloader = dict(
    batch_size=2, num_workers=6, persistent_workers=True, pin_memory=True,
    dataset=dict(target_dataset=dict(
        _delete_=True, type="LoveDADataset", data_root="data",
        data_prefix=dict(img_path="loveda_uda/urban/train/img_dir"),
        pipeline=target_pipeline)))
# Monitor source validation only. The inherited test loader remains target-val.
val_dataloader = dict(
    batch_size=4, num_workers=4,
    dataset=dict(data_prefix=dict(
        img_path="loveda_uda/rural/val/img_dir",
        seg_map_path="loveda_uda/rural/val/ann_dir")))
test_dataloader = dict(batch_size=4, num_workers=4)
test_evaluator = dict(type="UDABenchmarkIoUMetric", iou_metrics=["mIoU"])
train_cfg = dict(max_iters=20000, val_interval=4000)
default_hooks = dict(
    checkpoint=dict(interval=2000, max_keep_ckpts=2, save_best=None),
    visualization=dict(draw=False))
custom_hooks = [dict(type="UDABenchmarkRuntimeHook")]
randomness = dict(seed=0)
exp_name = "MosaicTuneV2_UDA_r2u_fixed20k"
