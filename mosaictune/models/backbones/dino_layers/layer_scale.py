# 文件功能：实现 Transformer 残差分支的逐通道可学习缩放 LayerScale。
# 主要用途：以小初值控制深层网络残差幅度，改善 DINOv2 Transformer 的训练稳定性。
# 使用方式：由 Block 在 `init_values` 非空时自动创建，也可实例化 `LayerScale(dim, init_values)` 后作用于 token 张量。
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# Modified from: https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py#L103-L110


from typing import Union


import torch
from torch import Tensor
from torch import nn


class LayerScale(nn.Module):
    """用途：
        使用可学习的逐通道参数缩放 Transformer 残差分支。

    构造参数：
        dim：输入特征或模块通道维度。 类型提示：`int`。
        init_values：LayerScale 的初始缩放值；为空时可禁用该层。 类型提示：`Union[float, Tensor]`。 默认值：`1e-05`。
        inplace：是否允许直接覆盖输入张量。 类型提示：`bool`。 默认值：`False`。

    主要属性：
        inplace：是否对输入张量原地执行逐通道缩放。
        gamma：gamma 形状为 [dim]，会广播到批次与 token 维。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(
        self,
        dim: int,
        init_values: Union[float, Tensor] = 1e-5,
        inplace: bool = False,
    ) -> None:
        """用途：
            初始化接近零的逐通道参数，并记录是否允许原地计算。

        参数：
            dim：输入特征或模块通道维度。 类型提示：`int`。
            init_values：LayerScale 的初始缩放值；为空时可禁用该层。 类型提示：`Union[float, Tensor]`。 默认值：`1e-05`。
            inplace：是否允许直接覆盖输入张量。 类型提示：`bool`。 默认值：`False`。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - gamma 形状为 [dim]，会广播到批次与 token 维。
        """
        super().__init__()
        self.inplace = inplace

        self.gamma = nn.Parameter(init_values * torch.ones(dim))


    def forward(self, x: Tensor) -> Tensor:
        """用途：
            对输入最后一维逐通道缩放。

        参数：
            x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。

        返回：
            当前模块完成前向计算后的张量、特征字典或预测结果。
        """
        return x.mul_(self.gamma) if self.inplace else x * self.gamma
