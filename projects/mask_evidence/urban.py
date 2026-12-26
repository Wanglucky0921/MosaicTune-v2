_base_ = ['../../configs/DA/dinov2/mosaictune_v2_paired/u2r_a1.py']
custom_imports = dict(imports=['projects.mask_evidence.model',
                              'mosaictune.hooks.uda_confusion_metric'],
                      allow_failed_imports=False)
model = dict(type='EvidencePairedDACS', evidence_mode='query',
             decode_head=dict(type='EvidenceHead'))
test_evaluator = dict(type='UDAConfusionMetric')
exp_name = 'U2R_MosaicTune_A1_evidence'
