"""Batch-mean weight control with the same eligibility mask as query weighting."""
_base_ = ['./uda_query.py']
model = dict(evidence_mode='uniform')
exp_name = 'OEM_UDA_MosaicUniform'
