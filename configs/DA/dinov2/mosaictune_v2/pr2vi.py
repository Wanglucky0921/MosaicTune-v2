"""Historical DA protocol. Use mosaictune_v2_uda for image-only target training."""
_base_ = [
    '../../../_base_/mosaictune_v2.py',
    '../../../_base_/DA_dataset/uda_pr2vi.py',
    '../../../_base_/schedules/da.py',
]

model = dict(
    type='DACS_encoder_decoder',
    decode_head=dict(num_classes=6, loss_cls=dict(class_weight=[1.] * 6 + [0.1])),
)
exp_name = 'MosaicTuneV2_DA'
