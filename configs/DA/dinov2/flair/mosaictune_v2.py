_base_ = [
    '../../../_base_/mosaictune_v2.py',
    '../../../_base_/DA_dataset/uda_flair_geo.py',
    '../../../_base_/schedules/geo.py',
]

model = dict(
    type='DACS_encoder_decoder', pseudo_label_start_iter=4000,
    data_preprocessor=dict(type='FLAIRDataPreProcessor'),
    decode_head=dict(num_classes=13, loss_cls=dict(class_weight=[1.] * 13 + [0.1])),
    test_cfg=dict(mode='whole'),
)
custom_hooks = [dict(type='FLAIRRuntimeHook')]
default_hooks = dict(checkpoint=dict(save_best='mIoU'))
exp_name = 'FLAIR1_UDA_Geo_v1_MosaicTuneV2'
