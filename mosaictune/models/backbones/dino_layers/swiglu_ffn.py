# 文件功能：实现纯 PyTorch SwiGLU 前馈层及可自动回退的 xFormers 融合版本。
# 主要用途：作为 DINOv2 Block 的可选 FFN，以 SiLU 门控乘法替代标准 GELU MLP。
# 使用方式：配置 `ffn_layer='swiglu'` 或 `'swiglufused'`；设置 `XFORMERS_DISABLED=1` 时使用本地回退实现。
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.


import os
from typing import Callable, Optional
import warnings


from torch import Tensor, nn
import torch.nn.functional as F


class SwiGLUFFN(nn.Module):
    """用途：
        实现纯 PyTorch SwiGLU 前馈层，以 SiLU 门控乘法生成隐藏特征。

    构造参数：
        in_features：线性层输入特征维度。 类型提示：`int`。
        hidden_features：MLP 隐藏层通道数；为空时通常使用输入通道数。 类型提示：`Optional[int]`。 默认值：`None`。
        out_features：线性层输出特征维度。 类型提示：`Optional[int]`。 默认值：`None`。
        act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 类型提示：`Callable[..., nn.Module]`。 默认值：`None`。
        drop：前馈层输出的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
        bias：是否在线性层或卷积层中创建偏置参数。 类型提示：`bool`。 默认值：`True`。

    主要属性：
        w12：w12 一次产生待激活分支和门控分支，各占 hidden_features。
        w3：w3 将门控后的隐藏表示投影至输出维度。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = None,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        """用途：
            创建联合门控投影 w12 和输出投影 w3。

        参数：
            in_features：线性层输入特征维度。 类型提示：`int`。
            hidden_features：MLP 隐藏层通道数；为空时通常使用输入通道数。 类型提示：`Optional[int]`。 默认值：`None`。
            out_features：线性层输出特征维度。 类型提示：`Optional[int]`。 默认值：`None`。
            act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 类型提示：`Callable[..., nn.Module]`。 默认值：`None`。
            drop：前馈层输出的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
            bias：是否在线性层或卷积层中创建偏置参数。 类型提示：`bool`。 默认值：`True`。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 默认保持输入输出维一致，隐藏维也默认等于输入维。
            - w12 一次产生待激活分支和门控分支，各占 hidden_features。
            - w3 将门控后的隐藏表示投影至输出维度。
        """
        super().__init__()

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)

        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)


    def forward(self, x: Tensor) -> Tensor:
        """用途：
            计算 SwiGLU(x)=w3(SiLU(x1)⊙x2)。

        参数：
            x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。

        返回：
            当前模块完成前向计算后的张量、特征字典或预测结果。

        主要流程：
            - 联合投影后沿最后一维等分为两个分支。
            - 一支经过 SiLU 后与另一支逐元素相乘形成门控隐藏特征。
            - 输出投影恢复目标通道数。
        """
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)

        hidden = F.silu(x1) * x2

        return self.w3(hidden)


XFORMERS_ENABLED = os.environ.get("XFORMERS_DISABLED") is None
try:

    if XFORMERS_ENABLED:
        from xformers.ops import SwiGLU


        XFORMERS_AVAILABLE = True
        warnings.warn("xFormers is available (SwiGLU)")
    else:
        warnings.warn("xFormers is disabled (SwiGLU)")
        raise ImportError
except ImportError:

    SwiGLU = SwiGLUFFN
    XFORMERS_AVAILABLE = False

    warnings.warn("xFormers is not available (SwiGLU)")


class SwiGLUFFNFused(SwiGLU):
    """用途：
        在 xFormers 可用时提供融合 SwiGLU，否则保持与本地实现兼容的构造接口。

    构造参数：
        in_features：线性层输入特征维度。 类型提示：`int`。
        hidden_features：MLP 隐藏层通道数；为空时通常使用输入通道数。 类型提示：`Optional[int]`。 默认值：`None`。
        out_features：线性层输出特征维度。 类型提示：`Optional[int]`。 默认值：`None`。
        act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 类型提示：`Callable[..., nn.Module]`。 默认值：`None`。
        drop：前馈层输出的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
        bias：是否在线性层或卷积层中创建偏置参数。 类型提示：`bool`。 默认值：`True`。

    主要属性：
        本类不新增持久属性，主要复用父类状态。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = None,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        """用途：
            调整隐藏维并转交当前 SwiGLU 基类构造。

        参数：
            in_features：线性层输入特征维度。 类型提示：`int`。
            hidden_features：MLP 隐藏层通道数；为空时通常使用输入通道数。 类型提示：`Optional[int]`。 默认值：`None`。
            out_features：线性层输出特征维度。 类型提示：`Optional[int]`。 默认值：`None`。
            act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 类型提示：`Callable[..., nn.Module]`。 默认值：`None`。
            drop：前馈层输出的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
            bias：是否在线性层或卷积层中创建偏置参数。 类型提示：`bool`。 默认值：`True`。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 先补全可省略的输出/隐藏维度。
            - 乘 2/3 抵消门控双分支参数量，并向上对齐到 8 便于 GPU 内核计算。
            - 由 xFormers 或回退类创建实际线性参数。
        """
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        hidden_features = (int(hidden_features * 2 / 3) + 7) // 8 * 8

        super().__init__(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            bias=bias,
        )
