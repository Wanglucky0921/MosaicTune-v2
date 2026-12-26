"""Paired arm A1: mask target padding; resume shared 4k Urban warmup."""
_base_ = ['../mosaictune_v2_screen/u2r_padding_only.py']
custom_imports = dict(imports=[
    'mosaictune.models.segmentors.uda_paired_screen',
    'mosaictune.hooks.uda_benchmark_runtime',
], allow_failed_imports=False)
model = dict(type='PairedMosaicDACS', exclude_target_padding=True, pseudo_label_start_iter=4000)
train_dataloader = dict(dataset=dict(type='MatchedUDASourceStream', paired_length=5464))
custom_hooks = [dict(type='PairedMosaicRuntimeHook')]
env_cfg = dict(cudnn_benchmark=False)
exp_name = 'MosaicTune_U2R_Paired_A1'
