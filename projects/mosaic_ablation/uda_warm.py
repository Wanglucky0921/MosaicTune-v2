"""Store the shared student, EMA, optimizer and data-stream state at step 4k."""
_base_ = ['./uda.py']
train_cfg = dict(max_iters=4000)
default_hooks = dict(checkpoint=dict(interval=1000))
custom_hooks = [dict(type='OpenEarthMapRuntimeHook', expected_optimizer_steps=4000),
                dict(type='PairedOEMHook')]
exp_name = 'OEM_UDA_MosaicWarmup'
