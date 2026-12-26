"""Source-only continuation: exact source random stream, no target dataset."""
_base_ = ['./u2r_a1.py']
model = dict(source_only=True, exclude_target_padding=False)
train_dataloader = dict(dataset=dict(
    _delete_=True, type='MatchedUDASourceStream', paired_length=5464,
    source_dataset={{_base_.train_dataloader.dataset.source_dataset}}))
exp_name = 'MosaicTune_U2R_Paired_SourceOnly'
