"""Shared 4k Urban-only warmup; save both EMA and the 20k scheduler state."""
_base_ = ['./u2r_source.py']
model = dict(warmup_ema=True)
train_cfg = dict(max_iters=4000)
default_hooks = dict(checkpoint=dict(interval=4000))
exp_name = 'MosaicTune_U2R_SharedWarmup'
