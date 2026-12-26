"""U→R source baseline: Urban labels only, paired virtual index stream."""
_base_ = ['../mosaictune_v2_uda/u2r.py']

custom_imports = dict(imports=[
    'mosaictune.models.segmentors.uda_padding_screen',
    'mosaictune.hooks.uda_padding_screen_runtime',
], allow_failed_imports=False)
model = dict(type='MosaicPaddingScreenDACS', source_only=True,
             pseudo_label_start_iter=20000)
train_dataloader = dict(dataset=dict(
    _delete_=True, type='DACSIndexedSourceOnlyDataset',
    source_dataset={{_base_.train_dataloader.dataset.source_dataset}},
    paired_length=5464))
custom_hooks = [dict(type='UDAPaddingScreenRuntimeHook')]
exp_name = 'MosaicTuneV2_UDA_u2r_source_only'
