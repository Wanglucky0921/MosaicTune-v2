_base_ = ['../../configs/DG/dinov2/openearthmap/mosaictune_v2.py']
custom_imports = dict(imports=['projects.mask_evidence.static_gate',
                              'mosaictune.datasets.openearthmap',
                              'mosaictune.hooks.openearthmap_runtime',
                              'mosaictune.hooks.uda_benchmark_runtime'],
                      allow_failed_imports=False)
model = dict(backbone=dict(type='MosaicChannelScaleDinoVisionTransformer'))
env_cfg = dict(cudnn_benchmark=False)
default_hooks = dict(logger=dict(interval=25))
exp_name = 'OEM_MosaicTune_DG_channel_scale'
