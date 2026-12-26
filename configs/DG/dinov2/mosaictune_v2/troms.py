"""MosaicTune-v2 DG：TroMs。"""
_base_ = [
    '../../../_base_/mosaictune_v2.py',
    '../../../_base_/DG_dataset/dg_troms_1024x1024.py',
    '../../../_base_/schedules/dg.py',
]

model = dict(decode_head=dict(num_classes=5, loss_cls=dict(class_weight=[1.] * 5 + [0.1])))
exp_name = 'MosaicTuneV2_DG'
