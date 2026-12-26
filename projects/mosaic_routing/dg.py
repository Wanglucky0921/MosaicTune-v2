_base_ = ['../mosaic_ablation/dg.py']
custom_imports = dict(imports=['mosaictune.datasets.openearthmap',
                              'mosaictune.hooks.openearthmap_runtime',
                              'mosaictune.hooks.uda_benchmark_runtime',
                              'projects.mosaic_routing.model', 'projects.mosaic_ablation.runtime'],
                      allow_failed_imports=False)
model = dict(backbone=dict(type='LocalEnergyDino', variant=None))
exp_name = 'OEM_DG_LocalEnergy'
