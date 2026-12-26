_base_ = [
    '../../../_base_/mosaictune_v2.py',
    '../../../_base_/DG_dataset/openearthmap_geo.py',
    '../../../_base_/schedules/geo.py',
]

model = dict(
    type='OpenEarthMapEncoderDecoder',
    data_preprocessor=dict(type='OpenEarthMapDataPreProcessor', test_cfg=dict(size_divisor=512)),
    decode_head=dict(num_classes=8, loss_cls=dict(class_weight=[1.] * 8 + [0.1])),
)
custom_hooks = [dict(type='OpenEarthMapRuntimeHook', expected_optimizer_steps=20000)]
exp_name = 'OEM_Geo_v1_DG_MosaicTuneV2'
