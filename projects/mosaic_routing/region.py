_base_ = ['../mosaic_ablation/dg.py']
custom_imports = dict(imports=['mosaictune.datasets.openearthmap',
                              'mosaictune.hooks.openearthmap_runtime',
                              'mosaictune.hooks.uda_benchmark_runtime',
                              'projects.mosaic_ablation.model', 'projects.mosaic_ablation.runtime',
                              'projects.mosaic_routing.prototype'], allow_failed_imports=False)
model = dict(type='RegionSupervisedOEM', exclude_self=True, prototype_weight=0.5,
             source_manifest='dataset/OpenEarthMap/processed/geo_v1/source_train.jsonl')
exp_name = 'OEM_DG_RegionSupervision'
