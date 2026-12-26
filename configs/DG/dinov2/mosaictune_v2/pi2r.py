"""MosaicTune-v2 DG：Potsdam IRRG -> RescueNet。"""
_base_ = [
    '../../../_base_/mosaictune_v2.py',
    '../../../_base_/DG_dataset/dg_potsdamIRRG2rescue_512x512.py',
    '../../../_base_/schedules/dg.py',
]

model = dict(decode_head=dict(num_classes=5, loss_cls=dict(class_weight=[1.] * 5 + [0.1])))
exp_name = 'MosaicTuneV2_DG'
train_cfg = dict(val_interval=3000)
default_hooks = dict(checkpoint=dict(interval=3000))
