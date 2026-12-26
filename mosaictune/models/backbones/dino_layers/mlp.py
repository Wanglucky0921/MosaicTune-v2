# 文件功能：实现 Transformer Block 中标准的两层前馈 MLP。
# 主要用途：对每个 token 独立执行升维、激活、Dropout 和降维，补充注意力后的通道混合能力。
# 使用方式：由 Block 通过 `ffn_layer=Mlp` 自动构建，也可直接传入 `[B,N,D]` 张量调用。
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/layers/mlp.py


from typing import Callable, Optional


from torch import Tensor, nn


class Mlp(nn.Module):
    """用途：
        实现 Transformer 中逐 token 执行的两层前馈网络。

    构造参数：
        in_features：线性层输入特征维度。 类型提示：`int`。
        hidden_features：MLP 隐藏层通道数；为空时通常使用输入通道数。 类型提示：`Optional[int]`。 默认值：`None`。
        out_features：线性层输出特征维度。 类型提示：`Optional[int]`。 默认值：`None`。
        act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 类型提示：`Callable[..., nn.Module]`。 默认值：`nn.GELU`。
        drop：前馈层输出的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
        bias：是否在线性层或卷积层中创建偏置参数。 类型提示：`bool`。 默认值：`True`。

    主要属性：
        fc1：第一层扩展通道，第二层投影回目标输出维。
        act：MLP 两个线性层之间使用的激活层。
        fc2：把隐藏特征投影回输出维度的第二个线性层。
        drop：同一 Dropout 模块在激活后及输出后复用。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        """用途：
            以输入维为默认隐藏/输出维，并组装 Linear-Activation-Linear。

        参数：
            in_features：线性层输入特征维度。 类型提示：`int`。
            hidden_features：MLP 隐藏层通道数；为空时通常使用输入通道数。 类型提示：`Optional[int]`。 默认值：`None`。
            out_features：线性层输出特征维度。 类型提示：`Optional[int]`。 默认值：`None`。
            act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 类型提示：`Callable[..., nn.Module]`。 默认值：`nn.GELU`。
            drop：前馈层输出的 Dropout 概率。 类型提示：`float`。 默认值：`0.0`。
            bias：是否在线性层或卷积层中创建偏置参数。 类型提示：`bool`。 默认值：`True`。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 未指定输出或隐藏通道时退化为维度保持的 MLP。
            - 第一层扩展通道，第二层投影回目标输出维。
            - 同一 Dropout 模块在激活后及输出后复用。
        """
        super().__init__()

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)

        self.drop = nn.Dropout(drop)


    def forward(self, x: Tensor) -> Tensor:
        """用途：
            对 token 的最后一个特征维逐位置执行前馈变换。

        参数：
            x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。

        返回：
            当前模块完成前向计算后的张量、特征字典或预测结果。

        主要流程：
            - 先升维并进行非线性变换和随机失活。
            - 再投影至输出维并进行第二次随机失活。
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)

        x = self.fc2(x)
        x = self.drop(x)
        return x
