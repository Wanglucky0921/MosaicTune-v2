# 文件功能：实现逐样本随机丢弃整条残差分支的 Stochastic Depth/DropPath。
# 主要用途：在 Transformer 训练阶段进行结构级正则化，推理阶段保持恒等或完整残差计算。
# 使用方式：由 Block 根据 drop_path 概率自动构建，也可直接调用 `drop_path` 函数或 `DropPath` 模块。
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/layers/drop.py


from torch import nn


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    """用途：
        按样本随机丢弃整条残差分支，并通过缩放保持期望值不变。

    参数：
        x：输入张量；具体形状由所属模块决定。
        drop_prob：需要随机丢弃的概率。 类型提示：`float`。 默认值：`0.0`。
        training：是否采用训练模式执行随机深度。 类型提示：`bool`。 默认值：`False`。

    返回：
        函数计算得到的结果；具体结构见用途和主要流程。

    主要流程：
        - 推理阶段或零丢弃率时保持恒等映射。
        - 保留概率决定伯努利掩码及反向缩放系数。
        - 仅批次维独立采样，其余维广播，所以同一样本整条路径同步丢弃。
        - 在输入相同设备/类型上构造伯努利掩码。
        - 除以 keep_prob 维持训练输出的数学期望。
        - 广播相乘完成逐样本随机深度。
    """
    if drop_prob == 0.0 or not training:
        return x

    keep_prob = 1 - drop_prob

    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets

    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)

    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)

    output = x * random_tensor
    return output


class DropPath(nn.Module):
    """用途：
        把逐样本随机深度函数包装为可插入 `nn.Module` 网络结构的层。

    构造参数：
        drop_prob：需要随机丢弃的概率。 默认值：`None`。

    主要属性：
        drop_prob：当前对象使用的 `drop_prob` Dropout/随机深度模块或概率。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。

    原有说明（保留）：
        Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    """


    def __init__(self, drop_prob=None):
        """用途：
            保存该层使用的路径丢弃概率。

        参数：
            drop_prob：需要随机丢弃的概率。 默认值：`None`。

        返回：
            无显式返回值；完成当前对象的初始化。
        """
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob


    def forward(self, x):
        """用途：
            前向时把模块当前训练/推理状态传给函数实现。

        参数：
            x：输入张量；具体形状由所属模块决定。

        返回：
            当前模块完成前向计算后的张量、特征字典或预测结果。
        """
        return drop_path(x, self.drop_prob, self.training)
