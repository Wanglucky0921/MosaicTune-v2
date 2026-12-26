"""U→R A1: exclude only retained target padding from mixed supervision."""
_base_ = ['../mosaictune_v2_uda/u2r.py']

custom_imports = dict(imports=[
    'mosaictune.models.segmentors.uda_padding_screen',
    'mosaictune.hooks.uda_padding_screen_runtime',
], allow_failed_imports=False)
model = dict(type='MosaicPaddingScreenDACS',
             decode_head=dict(type='TargetPadMaskedMask2FormerHead'))
custom_hooks = [dict(type='UDAPaddingScreenRuntimeHook')]
exp_name = 'MosaicTuneV2_UDA_u2r_A1_padding_only'
