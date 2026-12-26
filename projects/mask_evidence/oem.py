_base_ = ['../../configs/DA/dinov2/openearthmap/mosaictune_v2.py']
custom_imports = dict(imports=['projects.mask_evidence.model',
                              'mosaictune.datasets.openearthmap',
                              'mosaictune.hooks.uda_benchmark_runtime'],
                      allow_failed_imports=False)
model = dict(type='EvidenceOEMDACS', evidence_mode='query',
             decode_head=dict(type='EvidenceHead'))
env_cfg = dict(cudnn_benchmark=False)
default_hooks = dict(logger=dict(interval=25))
exp_name = 'OEM_MosaicTune_evidence'
