# 文件功能：实现 DINOv2 Transformer Block、随机深度残差和变长 NestedTensor 联合前向。
# 主要用途：组合 LayerNorm、Attention、LayerScale、FFN 与 DropPath，构成 DINOv2 和 MosaicTune-v2 的基本编码层。
# 使用方式：由 DinoVisionTransformer 的 `block_fn` 自动构建；普通张量可直接调用 Block，列表输入需 xFormers 支持。
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/layers/patch_embed.py


import logging
import os

from typing import Callable, List, Any, Tuple, Dict
import warnings


import torch
from torch import nn, Tensor


from .attention import Attention, MemEffAttention
from .drop_path import DropPath
from .layer_scale import LayerScale
from .mlp import Mlp


logger = logging.getLogger("dinov2")


XFORMERS_ENABLED = os.environ.get("XFORMERS_DISABLED") is None
try:

    if XFORMERS_ENABLED:
        from xformers.ops import fmha, scaled_index_add, index_select_cat


        XFORMERS_AVAILABLE = True
        warnings.warn("xFormers is available (Block)")
    else:
        warnings.warn("xFormers is disabled (Block)")
        raise ImportError
except ImportError:

    XFORMERS_AVAILABLE = False

    warnings.warn("xFormers is not available (Block)")


class Block(nn.Module):
    """用途：
        实现 DINOv2 的预归一化 Transformer Block，并按丢弃率选择普通或高效随机深度路径。

    构造参数：
        dim：输入特征或模块通道维度。 类型提示：`int`。
        num_heads：多头自注意力的头数。 类型提示：`int`。
        mlp_ratio：MLP 隐藏维度相对嵌入维度的倍率。 类型提示：`float`。 默认值：`4.0`。
        qkv_bias：Q/K/V 联合投影是否使用偏置。 类型提示：`bool`。 默认值：`False`。
        proj_bias：注意力输出投影是否使用偏置。 类型提示：`bool`。 默认值：`True`。
        ffn_bias：FFN 线性层是否使用偏置。 类型提示：`bool`。 默认值：`True`。
        drop：前馈层输出的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
        attn_drop：注意力权重的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
        init_values：LayerScale 的初始缩放值；为空时可禁用该层。 默认值：`None`。
        drop_path：当前 Block 的随机深度概率。 类型提示：`float`。 默认值：`0.0`。
        act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 类型提示：`Callable[..., nn.Module]`。 默认值：`nn.GELU`。
        norm_layer：归一化层类型或构造函数。 类型提示：`Callable[..., nn.Module]`。 默认值：`nn.LayerNorm`。
        attn_class：用于构造自注意力子层的模块类型。 类型提示：`Callable[..., nn.Module]`。 默认值：`Attention`。
        ffn_layer：前馈网络的类型、构造函数或预设名称。 类型提示：`Callable[..., nn.Module]`。 默认值：`Mlp`。

    主要属性：
        norm1：第一条残差分支先归一化，再做多头自注意力。
        attn：当前 Transformer Block 使用的多头自注意力子模块。
        ls1：配置 init_values 时启用逐通道残差缩放，否则保持恒等。
        drop_path1：小丢弃率路径使用常规 DropPath 模块。
        norm2：第二条残差分支采用独立归一化和 FFN。
        mlp：当前 Transformer Block 使用的前馈网络子模块。
        ls2：FFN 残差也有独立 LayerScale 和随机深度模块。
        drop_path2：当前对象使用的 `drop_path2` Dropout/随机深度模块或概率。
        sample_drop_ratio：保存丢弃率用于选择普通 DropPath 或批次子集优化算法。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values=None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = Attention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
    ) -> None:
        """用途：
            根据可注入的注意力/FFN/归一化类型组装编码块。

        参数：
            dim：输入特征或模块通道维度。 类型提示：`int`。
            num_heads：多头自注意力的头数。 类型提示：`int`。
            mlp_ratio：MLP 隐藏维度相对嵌入维度的倍率。 类型提示：`float`。 默认值：`4.0`。
            qkv_bias：Q/K/V 联合投影是否使用偏置。 类型提示：`bool`。 默认值：`False`。
            proj_bias：注意力输出投影是否使用偏置。 类型提示：`bool`。 默认值：`True`。
            ffn_bias：FFN 线性层是否使用偏置。 类型提示：`bool`。 默认值：`True`。
            drop：前馈层输出的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
            attn_drop：注意力权重的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
            init_values：LayerScale 的初始缩放值；为空时可禁用该层。 默认值：`None`。
            drop_path：当前 Block 的随机深度概率。 类型提示：`float`。 默认值：`0.0`。
            act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 类型提示：`Callable[..., nn.Module]`。 默认值：`nn.GELU`。
            norm_layer：归一化层类型或构造函数。 类型提示：`Callable[..., nn.Module]`。 默认值：`nn.LayerNorm`。
            attn_class：用于构造自注意力子层的模块类型。 类型提示：`Callable[..., nn.Module]`。 默认值：`Attention`。
            ffn_layer：前馈网络的类型、构造函数或预设名称。 类型提示：`Callable[..., nn.Module]`。 默认值：`Mlp`。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 第一条残差分支先归一化，再做多头自注意力。
            - 配置 init_values 时启用逐通道残差缩放，否则保持恒等。
            - 小丢弃率路径使用常规 DropPath 模块。
            - 第二条残差分支采用独立归一化和 FFN。
            - 隐藏通道按 mlp_ratio 放大。
            - FFN 残差也有独立 LayerScale 和随机深度模块。
            - 保存丢弃率用于选择普通 DropPath 或批次子集优化算法。
        """
        super().__init__()
        # print(f"biases: qkv: {qkv_bias}, proj: {proj_bias}, ffn: {ffn_bias}")

        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()

        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()


        self.norm2 = norm_layer(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
        )

        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()


        self.sample_drop_ratio = drop_path


    def forward(self, x: Tensor) -> Tensor:
        """用途：
            依次执行注意力残差和 FFN 残差，输入输出形状均为 [B,N,D]。

        参数：
            x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。

        返回：
            经过当前 Transformer Block 或 Block 序列处理的 token 张量；列表输入时返回列表。

        主要流程：
            - 注意力残差函数封装 Norm→Attention→LayerScale。
            - FFN 残差函数封装 Norm→MLP→LayerScale。
            - 较高随机深度率时，只计算保留的批样本以节省计算。
            - 较低丢弃率下，子集索引开销不划算，使用常规 DropPath。
            - 推理或零丢弃率时完整执行两条确定性残差。
        """
        def attn_residual_func(x: Tensor) -> Tensor:
            """用途：
                注意力残差函数封装 Norm→Attention→LayerScale。

            参数：
                x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。

            返回：
                函数计算结果，类型提示为 `Tensor`。
            """
            return self.ls1(self.attn(self.norm1(x)))


        def ffn_residual_func(x: Tensor) -> Tensor:
            """用途：
                FFN 残差函数封装 Norm→MLP→LayerScale。

            参数：
                x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。

            返回：
                函数计算结果，类型提示为 `Tensor`。
            """
            return self.ls2(self.mlp(self.norm2(x)))


        if self.training and self.sample_drop_ratio > 0.1:
            # the overhead is compensated only for a drop path rate larger than 0.1
            x = drop_add_residual_stochastic_depth(
                x,
                residual_func=attn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
            )
            x = drop_add_residual_stochastic_depth(
                x,
                residual_func=ffn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
            )

        elif self.training and self.sample_drop_ratio > 0.0:
            x = x + self.drop_path1(attn_residual_func(x))
            x = x + self.drop_path1(ffn_residual_func(x))  # FIXME: drop_path2

        else:
            x = x + attn_residual_func(x)
            x = x + ffn_residual_func(x)
        return x


def drop_add_residual_stochastic_depth(
    x: Tensor,
    residual_func: Callable[[Tensor], Tensor],
    sample_drop_ratio: float = 0.0,
) -> Tensor:
    # 1) extract subset using permutation
    """用途：
        仅对随机选中的批样本计算残差，再按无偏比例加回完整批次。

    参数：
        x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。
        residual_func：计算当前残差分支的回调函数。 类型提示：`Callable[[Tensor], Tensor]`。
        sample_drop_ratio：当前随机深度路径丢弃样本的比例。 类型提示：`float`。 默认值：`0.0`。

    返回：
        应用高效随机深度残差后的张量。

    主要流程：
        - 获取批量、token 数、通道维并确定至少保留一个样本。
        - 无放回随机选择实际执行残差分支的批索引。
        - 仅在子集上计算昂贵的注意力或 FFN。
        - 展平非批次维，适配 torch.index_add 的二维累加。
        - 以批量/子集大小缩放，保证随机估计在期望上无偏。
        - 将缩放残差只加回被抽中的对应样本行。
        - 恢复输入张量原始形状。
    """
    b, n, d = x.shape
    sample_subset_size = max(int(b * (1 - sample_drop_ratio)), 1)

    brange = (torch.randperm(b, device=x.device))[:sample_subset_size]
    x_subset = x[brange]

    # 2) apply residual_func to get residual

    residual = residual_func(x_subset)


    x_flat = x.flatten(1)
    residual = residual.flatten(1)


    residual_scale_factor = b / sample_subset_size

    # 3) add the residual

    x_plus_residual = torch.index_add(x_flat, 0, brange, residual.to(dtype=x.dtype), alpha=residual_scale_factor)

    return x_plus_residual.view_as(x)


def get_branges_scales(x, sample_drop_ratio=0.0):
    """用途：
        为单个张量生成随机保留索引及无偏残差缩放系数。

    参数：
        x：输入张量；具体形状由所属模块决定。
        sample_drop_ratio：当前随机深度路径丢弃样本的比例。 默认值：`0.0`。

    返回：
        随机保留的 batch 索引及其对应缩放向量。

    主要流程：
        - 根据批量和丢弃率确定子集大小。
        - 返回值供嵌套张量列表路径统一拼接使用。
    """
    b, n, d = x.shape
    sample_subset_size = max(int(b * (1 - sample_drop_ratio)), 1)
    brange = (torch.randperm(b, device=x.device))[:sample_subset_size]
    residual_scale_factor = b / sample_subset_size

    return brange, residual_scale_factor


def add_residual(x, brange, residual, residual_scale_factor, scaling_vector=None):
    """用途：
        把子集残差写回原张量；可选 LayerScale 向量走 xFormers 融合算子。

    参数：
        x：输入张量；具体形状由所属模块决定。
        brange：当前随机深度采样对应的 batch 索引范围。
        residual：需要与分支输出相加的残差张量。
        residual_scale_factor：随机深度采样后用于保持期望值的残差缩放系数。
        scaling_vector：按随机采样 batch 索引设置的残差缩放向量。 默认值：`None`。

    返回：
        加入随机深度残差后的输出张量。

    主要流程：
        - 无逐通道缩放时使用 PyTorch 原生 index_add。
        - 有 LayerScale 时由 scaled_index_add 融合缩放与索引加法。
    """
    if scaling_vector is None:
        x_flat = x.flatten(1)
        residual = residual.flatten(1)
        x_plus_residual = torch.index_add(x_flat, 0, brange, residual.to(dtype=x.dtype), alpha=residual_scale_factor)

    else:
        x_plus_residual = scaled_index_add(
            x, brange, residual.to(dtype=x.dtype), scaling=scaling_vector, alpha=residual_scale_factor
        )
    return x_plus_residual


attn_bias_cache: Dict[Tuple, Any] = {}


def get_attn_bias_and_cat(x_list, branges=None):
    """用途：
        从不同长度的张量构造块对角注意力 bias，并拼成一个连续序列。

    参数：
        x_list：多组、可能具有不同长度的 token 张量列表。
        branges：各输入序列对应的 batch 索引范围集合。 默认值：`None`。

    返回：
        拼接后的 token、块对角注意力偏置和各原始序列长度。

    主要流程：
        - 随机深度路径用子集批量，否则用每个输入的完整批量。
        - 形状签名决定是否可复用已有 mask。
        - 首次遇到该组合时生成每个样本的序列长度列表。
        - BlockDiagonalMask 阻止拼接后的不同原始样本互相注意。
        - 随机深度路径同时完成批索引选择、展平和拼接。
        - 完整路径先把每个输入合并到 batch=1，再沿 token 维拼接。
        - 返回缓存 mask 以及融合计算所需的连续 token 张量。

    原有说明（保留）：
        this will perform the index select, cat the tensors, and provide the attn_bias from cache
    """

    batch_sizes = [b.shape[0] for b in branges] if branges is not None else [x.shape[0] for x in x_list]

    all_shapes = tuple((b, x.shape[1]) for b, x in zip(batch_sizes, x_list))

    if all_shapes not in attn_bias_cache.keys():
        seqlens = []
        for b, x in zip(batch_sizes, x_list):
            for _ in range(b):
                seqlens.append(x.shape[1])

        attn_bias = fmha.BlockDiagonalMask.from_seqlens(seqlens)
        attn_bias._batch_sizes = batch_sizes
        attn_bias_cache[all_shapes] = attn_bias


    if branges is not None:
        cat_tensors = index_select_cat([x.flatten(1) for x in x_list], branges).view(1, -1, x_list[0].shape[-1])

    else:
        tensors_bs1 = tuple(x.reshape([1, -1, *x.shape[2:]]) for x in x_list)
        cat_tensors = torch.cat(tensors_bs1, dim=1)


    return attn_bias_cache[all_shapes], cat_tensors


def drop_add_residual_stochastic_depth_list(
    x_list: List[Tensor],
    residual_func: Callable[[Tensor, Any], Tensor],
    sample_drop_ratio: float = 0.0,
    scaling_vector=None,
) -> Tensor:
    # 1) generate random set of indices for dropping samples in the batch
    """用途：
        对多个不同 token 长度的张量联合执行随机深度残差。

    参数：
        x_list：多组、可能具有不同长度的 token 张量列表。 类型提示：`List[Tensor]`。
        residual_func：计算当前残差分支的回调函数。 类型提示：`Callable[[Tensor, Any], Tensor]`。
        sample_drop_ratio：当前随机深度路径丢弃样本的比例。 类型提示：`float`。 默认值：`0.0`。
        scaling_vector：按随机采样 batch 索引设置的残差缩放向量。 默认值：`None`。

    返回：
        与输入列表逐项对应的随机深度残差结果。

    主要流程：
        - 每个输入张量独立采样批子集及缩放系数。
        - 将各子集拼成一次融合注意力/FFN调用并构造隔离 mask。
        - 计算联合残差，再依据块对角结构切回各原始输入。
        - 将每个残差按各自随机索引和缩放系数写回。
    """
    branges_scales = [get_branges_scales(x, sample_drop_ratio=sample_drop_ratio) for x in x_list]
    branges = [s[0] for s in branges_scales]
    residual_scale_factors = [s[1] for s in branges_scales]

    # 2) get attention bias and index+concat the tensors

    attn_bias, x_cat = get_attn_bias_and_cat(x_list, branges)

    # 3) apply residual_func to get residual, and split the result

    residual_list = attn_bias.split(residual_func(x_cat, attn_bias=attn_bias))  # type: ignore


    outputs = []
    for x, brange, residual, residual_scale_factor in zip(x_list, branges, residual_list, residual_scale_factors):
        outputs.append(add_residual(x, brange, residual, residual_scale_factor, scaling_vector).view_as(x))
    return outputs


class NestedTensorBlock(Block):
    """用途：
        扩展基础 Block，使一次前向能够联合处理 token 长度不同的张量列表。

    构造参数：
        无本类新增的显式构造参数；其余初始化行为由父类提供。

    主要属性：
        本类不新增持久属性，主要复用父类状态。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def forward_nested(self, x_list: List[Tensor]) -> List[Tensor]:
        """用途：
            x_list 路径依赖 xFormers 块对角注意力实现。

        参数：
            x_list：多组、可能具有不同长度的 token 张量列表。 类型提示：`List[Tensor]`。

        返回：
            函数计算结果，类型提示为 `List[Tensor]`。

        主要流程：
            - 嵌套序列必须使用能接收 attn_bias 的 MemEffAttention。
            - 训练且启用随机深度时，注意力和 FFN 分别做子集联合计算。
            - 此处暂不直接应用 LayerScale，它会融合进 add_residual。
            - FFN 不需要注意力 bias，但保留参数以统一调用签名。
            - 联合计算并写回第一条注意力残差。
            - 在更新后的列表上继续计算第二条 FFN 残差。
            - 推理或零随机深度时，先拼接再完整计算两条残差。
            - 完整 FFN 残差函数同时应用归一化、MLP 和 LayerScale。

        原有说明（保留）：
            x_list contains a list of tensors to nest together and run
        """

        assert isinstance(self.attn, MemEffAttention)


        if self.training and self.sample_drop_ratio > 0.0:


            def attn_residual_func(x: Tensor, attn_bias=None) -> Tensor:
                """用途：
                    此处暂不直接应用 LayerScale，它会融合进 add_residual。

                参数：
                    x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。
                    attn_bias：可选的注意力偏置；变长序列路径中通常是块对角偏置对象。 默认值：`None`。

                返回：
                    函数计算结果，类型提示为 `Tensor`。
                """
                return self.attn(self.norm1(x), attn_bias=attn_bias)


            def ffn_residual_func(x: Tensor, attn_bias=None) -> Tensor:
                """用途：
                    FFN 不需要注意力 bias，但保留参数以统一调用签名。

                参数：
                    x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。
                    attn_bias：可选的注意力偏置；变长序列路径中通常是块对角偏置对象。 默认值：`None`。

                返回：
                    函数计算结果，类型提示为 `Tensor`。
                """
                return self.mlp(self.norm2(x))


            x_list = drop_add_residual_stochastic_depth_list(
                x_list,
                residual_func=attn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
                scaling_vector=self.ls1.gamma if isinstance(self.ls1, LayerScale) else None,
            )

            x_list = drop_add_residual_stochastic_depth_list(
                x_list,
                residual_func=ffn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
                scaling_vector=self.ls2.gamma if isinstance(self.ls1, LayerScale) else None,
            )
            return x_list

        else:

            def attn_residual_func(x: Tensor, attn_bias=None) -> Tensor:
                """用途：
                    实现 `attn_residual_func` 对应的工程功能。

                参数：
                    x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。
                    attn_bias：可选的注意力偏置；变长序列路径中通常是块对角偏置对象。 默认值：`None`。

                返回：
                    函数计算结果，类型提示为 `Tensor`。
                """
                return self.ls1(self.attn(self.norm1(x), attn_bias=attn_bias))


            def ffn_residual_func(x: Tensor, attn_bias=None) -> Tensor:
                """用途：
                    完整 FFN 残差函数同时应用归一化、MLP 和 LayerScale。

                参数：
                    x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。
                    attn_bias：可选的注意力偏置；变长序列路径中通常是块对角偏置对象。 默认值：`None`。

                返回：
                    函数计算结果，类型提示为 `Tensor`。
                """
                return self.ls2(self.mlp(self.norm2(x)))


            attn_bias, x = get_attn_bias_and_cat(x_list)
            x = x + attn_residual_func(x, attn_bias=attn_bias)
            x = x + ffn_residual_func(x)

            return attn_bias.split(x)


    def forward(self, x_or_x_list):
        """用途：
            根据输入类型分派普通 Tensor 或 NestedTensor 列表路径。

        参数：
            x_or_x_list：单个 token 张量或 token 张量列表。

        返回：
            经过当前 Transformer Block 或 Block 序列处理的 token 张量；列表输入时返回列表。

        主要流程：
            - 固定长度批次沿用父类标准 Block。
            - 列表输入要求 xFormers 可用，再进入嵌套序列前向。
            - 其他输入类型不属于该模块支持范围。
        """
        if isinstance(x_or_x_list, Tensor):
            return super().forward(x_or_x_list)

        elif isinstance(x_or_x_list, list):
            if not XFORMERS_AVAILABLE:
                raise AssertionError("xFormers is required for using nested tensors")
            return self.forward_nested(x_or_x_list)

        else:
            raise AssertionError
