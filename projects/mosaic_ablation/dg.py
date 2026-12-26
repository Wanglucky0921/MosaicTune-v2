_base_ = ['../../configs/DG/dinov2/openearthmap/mosaictune_v2.py']
custom_imports = dict(imports=['mosaictune.datasets.openearthmap',
                              'mosaictune.hooks.openearthmap_runtime',
                              'mosaictune.hooks.uda_benchmark_runtime',
                              'projects.mosaic_ablation.model', 'projects.mosaic_ablation.runtime'],
                      allow_failed_imports=False)
model = dict(backbone=dict(type='MosaicAblationDino', variant='full'))
env_cfg = dict(cudnn_benchmark=False)
default_hooks = dict(logger=dict(interval=25))
custom_hooks = [dict(type='OpenEarthMapRuntimeHook', expected_optimizer_steps=20000),
                dict(type='PairedOEMHook')]
exp_name = 'OEM_DG_MosaicAblation'
