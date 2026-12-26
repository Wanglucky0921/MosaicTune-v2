"""Paired control: unchanged target supervision; resume the same 4k."""
_base_ = ['./u2r_a1.py']
model = dict(exclude_target_padding=False)
exp_name = 'MosaicTune_U2R_Paired_A0'
