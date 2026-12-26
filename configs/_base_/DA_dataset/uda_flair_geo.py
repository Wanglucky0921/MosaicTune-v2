"""Official 40 -> 10 domains, custom zone-disjoint inductive FLAIR1 DA."""
custom_imports = dict(imports=['mosaictune.datasets.flair',
                              'mosaictune.hooks.flair_runtime'], allow_failed_imports=False)
data_root = 'data/flair1'
source_pipeline = [
    dict(type='LoadFLAIRRGB'), dict(type='LoadFLAIRAnnotations'),
    dict(type='RandomResize', scale=(512, 512), ratio_range=(1.0, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5), dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]
target_pipeline = [
    dict(type='LoadFLAIRRGB'),
    dict(type='RandomResize', scale=(512, 512), ratio_range=(1.0, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=(512, 512)),
    dict(type='RandomFlip', prob=0.5), dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]
eval_pipeline = [dict(type='LoadFLAIRRGB'), dict(type='LoadFLAIRAnnotations'),
                 dict(type='PackSegInputs')]
train_dataloader = dict(
    batch_size=4, num_workers=6, persistent_workers=True, pin_memory=True, prefetch_factor=2,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(type='UDA_dataset',
        source_dataset=dict(type='FLAIRManifestDataset', data_root=data_root,
                            ann_file='uda_geo_v1/source_train.jsonl', pipeline=source_pipeline),
        target_dataset=dict(type='FLAIRManifestDataset', data_root=data_root, unlabeled=True,
                            ann_file='uda_geo_v1/target_train.jsonl', pipeline=target_pipeline)))
val_dataloader = dict(
    batch_size=8, num_workers=4, persistent_workers=True, pin_memory=True, prefetch_factor=2,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='FLAIRManifestDataset', data_root=data_root,
                 ann_file='uda_geo_v1/source_val.jsonl', pipeline=eval_pipeline, test_mode=True))
test_dataloader = dict(
    batch_size=8, num_workers=4, persistent_workers=True, pin_memory=True, prefetch_factor=2,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='FLAIRManifestDataset', data_root=data_root,
                 ann_file='uda_geo_v1/target_test.jsonl', pipeline=eval_pipeline, test_mode=True))
val_evaluator = dict(type='FLAIRIoUMetric', iou_metrics=['mIoU', 'mFscore'])
test_evaluator = dict(type='FLAIRIoUMetric', iou_metrics=['mIoU', 'mFscore'])
