"""Query-based weighting for classes supervised only by target pseudo-labels."""
_base_ = ['./uda.py']
model = dict(type='EvidenceOEMDACS', evidence_mode='query',
             decode_head=dict(type='EvidenceHead'))
exp_name = 'OEM_UDA_MosaicQuery'
