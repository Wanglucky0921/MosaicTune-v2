"""MosaicTune-v2：面向遥感跨域分割的多尺度参数高效骨干。

MosaicTune-v2 冻结 DINOv2 的注意力和前馈网络，在每个 Transformer Block
之后注入低秩适配器。适配器将 patch 特征显式分解为语义、细节、对象和
区域四个空间带，并依据各位置的相对能量进行路由。除语义带外，其余空间
带使用逐图逐通道矩标准化后的特征，从而降低传感器、光照和季节风格统计
对跨域预测的干扰。不同深度拥有独立低秩投影，同一阶段共享空间算子，兼顾
适配容量、尺度一致性和参数效率。
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.optim import OptimWrapper
from mmengine.registry import OPTIM_WRAPPERS
from mmseg.models.builder import BACKBONES
from torch import Tensor

from .dino_v2 import DinoVisionTransformer


class MosaicLayerProjector(nn.Module):
    """为单个 Transformer 深度提供独立的低秩编码与零初始化重建。"""

    def __init__(self, embed_dim: int, rank: int, dropout: float) -> None:
        super().__init__()
        self.mosaic_down = nn.Linear(embed_dim, rank)
        self.mosaic_up = nn.Linear(rank, embed_dim)
        self.mosaic_dropout = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.mosaic_down.weight, std=0.02)
        nn.init.zeros_(self.mosaic_down.bias)
        # 初始残差严格为零，保证加载预训练权重后的起点不被改变。
        nn.init.zeros_(self.mosaic_up.weight)
        nn.init.zeros_(self.mosaic_up.bias)

    def encode(self, tokens: Tensor) -> Tensor:
        """把已归一化的 DINOv2 patch token 投影到低秩空间。"""
        return self.mosaic_down(tokens)

    def decode(self, tokens: Tensor) -> Tensor:
        """经非线性和 Dropout 后重建 DINOv2 通道残差。"""
        tokens = self.mosaic_dropout(F.gelu(tokens))
        return self.mosaic_up(tokens)


class _MosaicBandMixerBase(nn.Module):
    """提供显式空间带和相对能量路由所需的共享组件。

    四个分支分别表示：语义带、局部细节带、对象尺度带和区域上下文带。
    后三者来自标准化特征的拉普拉斯式分解，因此
    ``detail + object + region == normalized_feature``，尺度含义可直接检查。
    """

    def __init__(
        self,
        rank: int,
        num_layers: int,
        routing_floor: float = 0.05,
        energy_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if rank <= 0 or num_layers <= 0:
            raise ValueError("rank and num_layers must be positive")
        if not 0.0 <= routing_floor < 0.25:
            raise ValueError("routing_floor must be in [0, 0.25)")
        if energy_temperature <= 0:
            raise ValueError("energy_temperature must be positive")

        self.rank = rank
        self.routing_floor = float(routing_floor)
        self.energy_temperature = float(energy_temperature)

        num_groups = 1
        for candidate in range(min(8, rank), 0, -1):
            if rank % candidate == 0 and rank // candidate >= 2:
                num_groups = candidate
                break

        self.mosaic_norm = nn.GroupNorm(num_groups, rank)
        self.mosaic_band_ops = nn.ModuleList(
            [
                nn.Conv2d(
                    rank,
                    rank,
                    kernel_size=3,
                    padding=1,
                    groups=rank,
                    bias=False,
                )
                for _ in range(4)
            ]
        )
        self.mosaic_channel_mix = nn.Conv2d(rank, rank, kernel_size=1)
        self.mosaic_router = nn.Conv2d(rank, 4, kernel_size=1)
        self.mosaic_route_bias = nn.Parameter(torch.zeros(num_layers, 4))
        self.mosaic_energy_gain = nn.Parameter(torch.ones(num_layers))
        for operation in self.mosaic_band_ops:
            nn.init.zeros_(operation.weight)
        nn.init.eye_(self.mosaic_channel_mix.weight.squeeze(-1).squeeze(-1))
        nn.init.zeros_(self.mosaic_channel_mix.bias)
        nn.init.zeros_(self.mosaic_router.weight)
        nn.init.zeros_(self.mosaic_router.bias)

    @staticmethod
    def _moment_standardize(feature: Tensor) -> Tensor:
        """使用每个样本、每个通道的空间矩进行稳定化。"""
        feature_float = feature.float()
        mean = feature_float.mean(dim=(-2, -1), keepdim=True)
        variance = (feature_float - mean).square().mean(
            dim=(-2, -1), keepdim=True
        )
        normalized = (feature_float - mean) * torch.rsqrt(variance + 1e-5)
        return normalized.to(dtype=feature.dtype)

    @staticmethod
    def _relative_energy(branch: Tensor) -> Tensor:
        """计算分支在每个位置相对其全图均值的通道 RMS 能量。"""
        energy = branch.float().square().mean(dim=1, keepdim=True).add(1e-6).sqrt()
        reference = energy.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        return (energy / reference).clamp(0.05, 20.0).log()

    def _build_bands(self, semantic: Tensor, stable: Tensor) -> List[Tensor]:
        """生成语义、细节、对象和区域四个互补空间带。"""
        object_smooth = F.avg_pool2d(
            stable,
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False,
        )
        region_smooth = F.avg_pool2d(
            stable,
            kernel_size=7,
            stride=1,
            padding=3,
            count_include_pad=False,
        )
        detail = stable - object_smooth
        objects = object_smooth - region_smooth
        return [semantic, detail, objects, region_smooth]

class _MosaicTuneBackboneBase(DinoVisionTransformer):
    """MosaicTune-v2 共用的 DINOv2 注入、冻结和多级输出骨架。"""

    def __init__(
        self,
        mixer_factory,
        mosaic_rank: int = 64,
        mosaic_stage_boundaries: Sequence[int] = (6, 12, 18, 24),
        mosaic_dropout: float = 0.10,
        routing_floor: float = 0.05,
        energy_temperature: float = 1.0,
        max_residual_ratio: float = 0.30,
        tune_layer_norm: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if self.chunked_blocks:
            raise ValueError("MosaicTune requires block_chunks=0")
        boundaries = tuple(int(value) for value in mosaic_stage_boundaries)
        if not boundaries or boundaries[-1] != self.n_blocks:
            raise ValueError(
                "mosaic_stage_boundaries must end at backbone depth "
                f"{self.n_blocks}, got {boundaries}"
            )
        if any(left >= right for left, right in zip((0,) + boundaries[:-1], boundaries)):
            raise ValueError("mosaic_stage_boundaries must be strictly increasing")
        if not 0.0 < max_residual_ratio <= 1.0:
            raise ValueError("max_residual_ratio must be in (0, 1]")
        self.mosaic_rank = int(mosaic_rank)
        self.mosaic_stage_boundaries = boundaries
        self.max_residual_ratio = float(max_residual_ratio)
        self.tune_layer_norm = bool(tune_layer_norm)
        self.mosaic_adapters = nn.ModuleList(
            [
                MosaicLayerProjector(
                    embed_dim=self.embed_dim,
                    rank=self.mosaic_rank,
                    dropout=mosaic_dropout,
                )
                for _ in range(self.n_blocks)
            ]
        )
        stage_starts = (0,) + boundaries[:-1]
        self.mosaic_mixers = nn.ModuleList(
            [
                mixer_factory(
                    rank=self.mosaic_rank,
                    num_layers=end - start,
                    routing_floor=routing_floor,
                    energy_temperature=energy_temperature,
                )
                for start, end in zip(stage_starts, boundaries)
            ]
        )
        self.mosaic_layer_gain = nn.Parameter(
            torch.full((self.n_blocks,), 0.10)
        )

        # custom_runner 只保存 PEFT 参数、可调 LayerNorm 和 decode head。
        self.save_key = [
            "mosaic_adapters",
            "mosaic_mixers",
            "mosaic_layer_gain",
        ]
        if self.tune_layer_norm:
            self.save_key.append("norm")
        self._set_mosaic_trainable()

    def _stage_for_layer(self, layer_index: int) -> Tuple[int, int]:
        """返回当前层所属阶段及阶段内部索引。"""
        start = 0
        for stage_index, end in enumerate(self.mosaic_stage_boundaries):
            if layer_index < end:
                return stage_index, layer_index - start
            start = end
        raise IndexError(f"invalid layer index {layer_index}")

    def _set_mosaic_trainable(self) -> None:
        """仅开放 MosaicTune 和可选的 DINOv2 LayerNorm 仿射参数。"""
        for name, parameter in self.named_parameters():
            trainable = "mosaic_" in name
            if self.tune_layer_norm and (
                name == "norm.weight"
                or name == "norm.bias"
                or ".norm1." in name
                or ".norm2." in name
            ):
                trainable = True
            parameter.requires_grad_(trainable)

    def train(self, mode: bool = True):
        """冻结主干随机行为，仅让 MosaicTune 分支进入训练模式。"""
        if not mode:
            return super().train(False)
        super().train(False)
        self._set_mosaic_trainable()
        self.mosaic_adapters.train(True)
        self.mosaic_mixers.train(True)
        return self

    def _limit_residual(self, base: Tensor, residual: Tensor) -> Tensor:
        """约束适配残差 RMS，避免小源域训练破坏预训练表示。"""
        base_rms = base.detach().float().square().mean(dim=(1, 2), keepdim=True)
        base_rms = base_rms.add(1e-6).sqrt()
        residual_rms = residual.detach().float().square().mean(
            dim=(1, 2), keepdim=True
        )
        residual_rms = residual_rms.add(1e-6).sqrt()
        scale = (self.max_residual_ratio * base_rms / residual_rms).clamp(max=1.0)
        return residual * scale.to(dtype=residual.dtype)

    def _adapt_tokens(
        self,
        tokens: Tensor,
        hw_shape: Tuple[int, int],
        layer_index: int,
    ) -> Tensor:
        """对当前层 patch token 执行矩稳定空间带适配。"""
        cls_token = tokens[:, :1]
        patch_tokens = tokens[:, 1:]
        batch_size, token_count, channels = patch_tokens.shape
        height, width = hw_shape
        if token_count != height * width:
            raise ValueError(
                f"patch token count {token_count} does not match {hw_shape}"
            )

        normalized = F.layer_norm(patch_tokens, (channels,))
        adapter = self.mosaic_adapters[layer_index]
        low_rank = adapter.encode(normalized)
        spatial = low_rank.transpose(1, 2).reshape(
            batch_size, self.mosaic_rank, height, width
        )
        stage_index, local_index = self._stage_for_layer(layer_index)
        mixed = self.mosaic_mixers[stage_index](spatial, local_index)
        residual = adapter.decode(mixed.flatten(2).transpose(1, 2))
        gain = 0.30 * torch.tanh(self.mosaic_layer_gain[layer_index] / 0.30)
        residual = self._limit_residual(patch_tokens, gain * residual)
        return torch.cat((cls_token, patch_tokens + residual), dim=1)

    def forward_features(self, x: Tensor, masks=None):
        """逐层执行冻结 DINOv2、MosaicTune，并输出四级分割特征。"""
        if isinstance(x, list):
            raise TypeError("MosaicTune expects a single image tensor")
        batch_size, _, height, width = x.shape
        patch_size = int(self.patch_size)
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError("input size must be divisible by patch_size")
        hw_shape = (height // patch_size, width // patch_size)

        tokens = self.prepare_tokens_with_masks(x, masks)
        outputs: List[Tensor] = []
        for index, block in enumerate(self.blocks):
            tokens = block(tokens)
            tokens = self._adapt_tokens(tokens, hw_shape, index)
            if index in self.out_indices:
                outputs.append(
                    tokens[:, 1:]
                    .permute(0, 2, 1)
                    .reshape(batch_size, -1, *hw_shape)
                    .contiguous()
                )

        if len(outputs) != len(self.out_indices):
            raise RuntimeError(
                f"expected {len(self.out_indices)} outputs, got {len(outputs)}"
            )
        return outputs


class SelectiveMomentRestoreMixer(_MosaicBandMixerBase):
    """在空间带适配后按样本、按通道恢复有判别力的原始矩信息。

    单个逐层标量无法表达“部分通道是传感器风格、部分通道是植被判别
    信号”。本模块以当前图像低秩特征的空间均值和标准差为条件，为每个通道
    预测恢复门。它不保存运行统计，也不访问目标数据集级信息。
    """

    def __init__(
        self,
        rank: int,
        num_layers: int,
        routing_floor: float = 0.05,
        energy_temperature: float = 1.0,
        restore_reduction: int = 4,
    ) -> None:
        super().__init__(
            rank=rank,
            num_layers=num_layers,
            routing_floor=routing_floor,
            energy_temperature=energy_temperature,
        )
        hidden_dim = max(rank // restore_reduction, 8)
        self.mosaic_restore_down = nn.Linear(2 * rank, hidden_dim)
        self.mosaic_restore_up = nn.Linear(hidden_dim, rank)
        self.mosaic_restore_logit = nn.Parameter(
            torch.zeros(num_layers, rank)
        )

        nn.init.trunc_normal_(self.mosaic_restore_down.weight, std=0.02)
        nn.init.zeros_(self.mosaic_restore_down.bias)
        nn.init.zeros_(self.mosaic_restore_up.weight)
        nn.init.zeros_(self.mosaic_restore_up.bias)

    def _restore_gate(self, feature: Tensor, layer_index: int) -> Tensor:
        """由当前图像的通道均值和标准差预测逐通道恢复比例。"""
        feature_float = feature.float()
        mean = feature_float.mean(dim=(-2, -1))
        variance = (feature_float - mean[..., None, None]).square().mean(
            dim=(-2, -1)
        )
        statistics = torch.cat((mean, (variance + 1e-5).sqrt()), dim=-1)
        adaptive = self.mosaic_restore_up(
            F.gelu(self.mosaic_restore_down(statistics.to(feature.dtype)))
        )
        logits = adaptive + self.mosaic_restore_logit[layer_index]
        return logits.sigmoid().unsqueeze(-1).unsqueeze(-1)

    def _appearance_path(
        self,
        feature: Tensor,
        layer_index: int,
    ) -> Tuple[Tensor, Tensor]:
        """返回 v2 光谱/统计主路及其标准化特征。"""
        stable = self._moment_standardize(feature)
        restore_gate = self._restore_gate(feature, layer_index)
        router_input = restore_gate * feature + (1.0 - restore_gate) * stable

        bands = self._build_bands(feature, stable)
        refined: List[Tensor] = []
        energies: List[Tensor] = []
        for band, operation in zip(bands, self.mosaic_band_ops):
            energies.append(self._relative_energy(band))
            refined.append(band + operation(self.mosaic_norm(band)))

        energy_logits = torch.cat(energies, dim=1)
        energy_gain = F.softplus(self.mosaic_energy_gain[layer_index])
        route_logits = energy_gain * energy_logits / self.energy_temperature
        route_logits = route_logits + self.mosaic_router(router_input)
        route_logits = route_logits + self.mosaic_route_bias[layer_index].view(
            1, 4, 1, 1
        )
        route_weights = route_logits.softmax(dim=1)
        floor = self.routing_floor
        route_weights = (1.0 - 4.0 * floor) * route_weights + floor

        mixed = torch.zeros_like(feature)
        for index, branch in enumerate(refined):
            mixed = mixed + route_weights[:, index:index + 1] * branch

        # 保留有符号空间带，只在 LayerProjector.decode 中执行一次 GELU。
        mixed = self.mosaic_channel_mix(mixed)
        return mixed + restore_gate * feature, stable

    def forward(self, feature: Tensor, layer_index: int) -> Tensor:
        """融合空间带，并以样本条件门恢复原始有符号通道信息。"""
        appearance, _ = self._appearance_path(feature, layer_index)
        return appearance



@BACKBONES.register_module()
class MosaicTuneV2DinoVisionTransformer(_MosaicTuneBackboneBase):
    """MosaicTune-v2：增加选择性矩恢复并修正语义信息通路。"""

    def __init__(self, restore_reduction: int = 4, **kwargs) -> None:
        def mixer_factory(**mixer_kwargs):
            return SelectiveMomentRestoreMixer(
                restore_reduction=restore_reduction,
                **mixer_kwargs,
            )

        super().__init__(
            mixer_factory=mixer_factory,
            **kwargs,
        )


@OPTIM_WRAPPERS.register_module()
class MosaicTuneOptimWrapper(OptimWrapper):
    """兼容普通 DG 与 DACS DA 调用签名的优化包装器。"""

    def update_params(
        self,
        loss: Tensor,
        step_kwargs=None,
        zero_kwargs=None,
        model=None,
    ) -> None:
        del model
        return super().update_params(
            loss,
            step_kwargs=step_kwargs,
            zero_kwargs=zero_kwargs,
        )
