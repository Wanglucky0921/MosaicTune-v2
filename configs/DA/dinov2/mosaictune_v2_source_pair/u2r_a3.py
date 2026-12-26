"""A3: only a source background/agriculture class-pair objective atop A1."""
_base_ = ['../mosaictune_v2_paired/u2r_a1.py']
custom_imports = dict(imports=[
    'mosaictune.models.segmentors.uda_source_pair',
    'mosaictune.hooks.uda_confusion_metric',
], allow_failed_imports=False)
model = dict(type='SourcePairMosaicDACS', source_pair_weight=.5, source_pair_classes=(0, 6))
custom_hooks = [dict(type='SourcePairRuntimeHook')]
test_evaluator = dict(type='UDAConfusionMetric')
exp_name = 'MosaicTune_U2R_Paired_A3_SourcePair'
