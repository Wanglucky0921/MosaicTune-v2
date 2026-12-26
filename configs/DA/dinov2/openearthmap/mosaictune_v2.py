"""OEM-Geo-v1 inductive UDA; same target-test tiles as DG."""
_base_ = ['../../../DG/dinov2/openearthmap/mosaictune_v2.py']
data_root = 'dataset/OpenEarthMap/processed/geo_v1'
source_pipeline = [
    dict(type='LoadImageFromFile'), dict(type='LoadOpenEarthMapAnnotations'),
    dict(type='EnsureOpenEarthMapMinSize'),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5), dict(type='PhotoMetricDistortion'), dict(type='PackSegInputs')]
target_pipeline = [
    dict(type='LoadImageFromFile'), dict(type='EnsureOpenEarthMapMinSize'),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=1.0),
    dict(type='RandomFlip', prob=0.5), dict(type='PhotoMetricDistortion'), dict(type='PackSegInputs')]
train_dataloader = dict(dataset=dict(
    _delete_=True, type='UDA_dataset',
    source_dataset=dict(type='OpenEarthMapGeoDataset', data_root=data_root,
                        ann_file='source_train.jsonl', pipeline=source_pipeline),
    target_dataset=dict(type='OpenEarthMapGeoDataset', data_root=data_root,
                        ann_file='target_train.jsonl', unlabeled=True, pipeline=target_pipeline)))
model = dict(type='OpenEarthMapDACS', pseudo_label_start_iter=4000)
exp_name = 'OEM_Geo_v1_DA_MosaicTuneV2'
