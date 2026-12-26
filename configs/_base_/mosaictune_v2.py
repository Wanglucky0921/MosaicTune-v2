"""DINOv2-L, MosaicTune-v2 and Mask2Former. Task files supply the datasets and schedule."""
_base_ = ['./default_runtime.py', './models/dinov2_mask2former.py']

runner_type = 'custom_runner'
randomness = dict(seed=0)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

model = dict(
    backbone=dict(
        type="MosaicTuneV2DinoVisionTransformer",
        mosaic_rank=96,
        mosaic_stage_boundaries=(6, 12, 18, 24),
        mosaic_dropout=0.10,
        routing_floor=0.05,
        energy_temperature=1.0,
        max_residual_ratio=0.30,
        tune_layer_norm=True,
        restore_reduction=4,
    )
)

no_decay = dict(lr_mult=1.0, decay_mult=0.0)
optim_wrapper = dict(
    type="MosaicTuneOptimWrapper",
    constructor="PEFTOptimWrapperConstructor",
    optimizer=dict(
        type="AdamW", lr=1e-4, weight_decay=0.05, eps=1e-8,
        betas=(0.9, 0.999),
    ),
    paramwise_cfg=dict(
        custom_keys={
            "norm1": dict(lr_mult=0.1, decay_mult=0.0),
            "norm2": dict(lr_mult=0.1, decay_mult=0.0),
            "backbone.norm": dict(lr_mult=0.1, decay_mult=0.0),
            "mosaic_route_bias": no_decay,
            "mosaic_energy_gain": no_decay,
            "mosaic_restore_logit": no_decay,
            "mosaic_layer_gain": no_decay,
            "mosaic_norm": no_decay,
            "query_embed": no_decay,
            "level_embed": no_decay,
            "learnable_tokens": no_decay,
        },
        norm_decay_mult=0.0,
    ),
)
