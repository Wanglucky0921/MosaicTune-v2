# 文件功能：实现标准多头自注意力和可选 xFormers 内存高效注意力。
# 主要用途：为 DINOv2/MosaicTune-v2 Transformer Block 计算 token 间关系，并支持变长序列的块对角 attention bias。
# 使用方式：由 Block 构造时作为 `attn_class` 使用；设置环境变量 `XFORMERS_DISABLED=1` 可强制走 PyTorch 回退实现。
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py


import logging
import os
import warnings


from torch import Tensor
from torch import nn


logger = logging.getLogger("dinov2")


XFORMERS_ENABLED = os.environ.get("XFORMERS_DISABLED") is None
try:

    if XFORMERS_ENABLED:
        from xformers.ops import memory_efficient_attention, unbind


        XFORMERS_AVAILABLE = True
        warnings.warn("xFormers is available (Attention)")

    else:
        warnings.warn("xFormers is disabled (Attention)")
        raise ImportError
except ImportError:

    XFORMERS_AVAILABLE = False
    warnings.warn("xFormers is not available (Attention)")


class Attention(nn.Module):
    """用途：
        实现标准多头自注意力，包括联合 QKV 投影、缩放点积、Softmax 和输出投影。

    构造参数：
        dim：输入特征或模块通道维度。 类型提示：`int`。
        num_heads：多头自注意力的头数。 类型提示：`int`。 默认值：`8`。
        qkv_bias：Q/K/V 联合投影是否使用偏置。 类型提示：`bool`。 默认值：`False`。
        proj_bias：注意力输出投影是否使用偏置。 类型提示：`bool`。 默认值：`True`。
        attn_drop：注意力权重的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
        proj_drop：注意力输出投影后的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。

    主要属性：
        num_heads：保存注意力头数，将通道均分到每个 head。
        scale：注意力中用于缩放 QK 点积的系数，通常为每头维度平方根的倒数。
        qkv：一次线性映射同时产生 Q、K、V，输出通道数为 3D。
        attn_drop：attn_drop 作用于 softmax 权重，proj_drop 作用于输出投影。
        proj：把多头注意力拼接结果映射回嵌入维度的输出投影层。
        proj_drop：当前对象使用的 `proj_drop` Dropout/随机深度模块或概率。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """用途：
            创建 qkv 投影、缩放因子、输出投影以及两处 Dropout。

        参数：
            dim：输入特征或模块通道维度。 类型提示：`int`。
            num_heads：多头自注意力的头数。 类型提示：`int`。 默认值：`8`。
            qkv_bias：Q/K/V 联合投影是否使用偏置。 类型提示：`bool`。 默认值：`False`。
            proj_bias：注意力输出投影是否使用偏置。 类型提示：`bool`。 默认值：`True`。
            attn_drop：注意力权重的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
            proj_drop：注意力输出投影后的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 保存注意力头数，将通道均分到每个 head。
            - 每头通道维决定点积缩放系数 1/sqrt(d_head)。
            - 一次线性映射同时产生 Q、K、V，输出通道数为 3D。
            - attn_drop 作用于 softmax 权重，proj_drop 作用于输出投影。
        """
        super().__init__()

        self.num_heads = num_heads

        head_dim = dim // num_heads
        self.scale = head_dim**-0.5


        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)


    def forward(self, x: Tensor) -> Tensor:
        """用途：
            输入/输出均为 [B,N,C] 的 token 序列。

        参数：
            x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。

        返回：
            与输入形状一致的多头自注意力输出张量。

        主要流程：
            - 读取批量、token 数和总通道维。
            - 将联合 qkv 重排为 [3,B,heads,N,d_head]。
            - Q 预乘缩放系数，K/V 保持原值。
            - 计算每个头内所有 token 两两之间的相似度。
            - 最后一维归一化为注意力概率并施加随机失活。
            - 用权重聚合 V，再合并多头回到 [B,N,C]。
            - 经过输出线性层和 Dropout 得到最终 token。
        """
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)


        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]

        attn = q @ k.transpose(-2, -1)


        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)


        x = (attn @ v).transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MemEffAttention(Attention):
    """用途：
        在可用时使用 xFormers 内存高效注意力，并为普通张量提供父类回退路径。

    构造参数：
        无本类新增的显式构造参数；其余初始化行为由父类提供。

    主要属性：
        本类不新增持久属性，主要复用父类状态。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def forward(self, x: Tensor, attn_bias=None) -> Tensor:
        """用途：
            attn_bias 用于 NestedTensor 的块对角注意力约束。

        参数：
            x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。
            attn_bias：可选的注意力偏置；变长序列路径中通常是块对角偏置对象。 默认值：`None`。

        返回：
            与输入形状一致的多头自注意力输出张量。

        主要流程：
            - 回退模式无法表达嵌套序列的块对角 bias。
            - 普通固定长度输入直接调用父类 PyTorch 实现。
            - 融合算子期望 q/k/v 为 [B,N,heads,d_head]。
            - 沿联合 qkv 维拆成三个张量。
            - 融合完成缩放、softmax 与 V 聚合，并可应用块对角 bias。
            - 将多头通道重新合并为模型维度 C。
            - 与标准实现一致地执行输出投影和 Dropout。
        """
        if not XFORMERS_AVAILABLE:
            if attn_bias is not None:
                raise AssertionError("xFormers is required for using nested tensors")

            return super().forward(x)


        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)


        q, k, v = unbind(qkv, 2)


        x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)

        x = x.reshape([B, N, C])


        x = self.proj(x)
        x = self.proj_drop(x)
        return x
