"""A2 full run: class-relative valid-target confidence screening, same A1 warmup."""
_base_ = ['../mosaictune_v2_paired/u2r_a1.py']
custom_imports = dict(imports=[
    'mosaictune.models.segmentors.uda_reliability_screen',
    'mosaictune.hooks.uda_confusion_metric',
], allow_failed_imports=False)
model = dict(type='ReliabilityScreenMosaicDACS', max_pseudo_reject=.20,
             pseudo_filter_ramp_iters=2000, pseudo_margin_bins=256, pseudo_min_class_pixels=512)
custom_hooks = [dict(type='ReliabilityScreenRuntimeHook')]
test_evaluator = dict(type='UDAConfusionMetric')
exp_name = 'MosaicTune_U2R_Paired_A2_RelativeReliability'
