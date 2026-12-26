"""OEM-Geo-v1: labeled official Train/Val, split by region, native resolution."""
custom_imports = dict(imports=['mosaictune.datasets.openearthmap',
                              'mosaictune.hooks.openearthmap_runtime',
                              'mosaictune.hooks.uda_benchmark_runtime'],
                      allow_failed_imports=False)
data_root = 'dataset/OpenEarthMap/processed/geo_v1'
train_pipeline = [
    dict(type='LoadImageFromFile'), dict(type='LoadOpenEarthMapAnnotations'),
    dict(type='EnsureOpenEarthMapMinSize'),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5), dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]
eval_pipeline = [dict(type='LoadImageFromFile'),
                 dict(type='LoadOpenEarthMapAnnotations'), dict(type='PackSegInputs')]
train_dataloader = dict(
    batch_size=2, num_workers=4, persistent_workers=True, pin_memory=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(type='OpenEarthMapGeoDataset', data_root=data_root,
                 ann_file='source_train.jsonl', pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True, pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='OpenEarthMapGeoDataset', data_root=data_root,
                 ann_file='source_val.jsonl', pipeline=eval_pipeline, test_mode=True))
test_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True, pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='OpenEarthMapGeoDataset', data_root=data_root,
                 ann_file='target_test.jsonl', pipeline=eval_pipeline, test_mode=True))
val_evaluator = dict(type='UDABenchmarkIoUMetric', iou_metrics=['mIoU', 'mFscore'])
test_evaluator = dict(type='UDABenchmarkIoUMetric', iou_metrics=['mIoU', 'mFscore'])
