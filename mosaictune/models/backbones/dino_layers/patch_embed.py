# 文件功能：使用步长等于 patch 大小的卷积把二维图像转换为 Transformer patch token。
# 主要用途：完成 DINOv2 输入端的图像分块、通道投影、展平和可选归一化。
# 使用方式：由 DinoVisionTransformer 自动创建；也可实例化 PatchEmbed 后输入 `[B,C,H,W]` 图像张量。
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/layers/patch_embed.py


from typing import Callable, Optional, Tuple, Union


from torch import Tensor
import torch.nn as nn


def make_2tuple(x):
    """用途：
        将标量尺寸规范化为 (高, 宽)，元组输入则原样校验返回。

    参数：
        x：输入张量；具体形状由所属模块决定。

    返回：
        由输入值复制得到的二元组。

    主要流程：
        - 已是元组时必须恰好包含两个空间维度。
        - 标量尺寸会同时用于高度和宽度。
    """
    if isinstance(x, tuple):
        assert len(x) == 2
        return x


    assert isinstance(x, int)
    return (x, x)


class PatchEmbed(nn.Module):
    """用途：
        使用步长等于 patch 大小的卷积把 `[B,C,H,W]` 图像转换为 patch token。

    构造参数：
        img_size：输入图像尺寸，可以是整数或高宽二元组。 类型提示：`Union[int, Tuple[int, int]]`。 默认值：`224`。
        patch_size：每个图像 patch 的高宽尺寸。 类型提示：`Union[int, Tuple[int, int]]`。 默认值：`16`。
        in_chans：输入图像通道数。 类型提示：`int`。 默认值：`3`。
        embed_dim：Transformer token 的嵌入维度。 类型提示：`int`。 默认值：`768`。
        norm_layer：归一化层类型或构造函数。 类型提示：`Optional[Callable]`。 默认值：`None`。
        flatten_embedding：是否把二维 patch 网格展平为 token 序列。 类型提示：`bool`。 默认值：`True`。

    主要属性：
        img_size：保存空间元数据，供前向校验和 FLOPs 估算使用。
        patch_size：以二元组保存的图像 patch 高度和宽度。
        patches_resolution：输入图像按 patch 划分后得到的二维网格分辨率。
        num_patches：当前对象使用的 `num_patches` 数量配置。
        in_chans：保存输入通道与 token 嵌入维度。
        embed_dim：每个 patch token 的输出嵌入维度。
        flatten_embedding：True 输出 [B,N,D]，False 输出 [B,H_p,W_p,D]。
        proj：此卷积等价于对每个不重叠 patch 执行共享线性投影。
        norm：未提供 norm_layer 时不对 token 做额外归一化。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。

    原有说明（保留）：
        2D image to patch embedding: (B,C,H,W) -> (B,N,D)

        Args:
            img_size: Image size.
            patch_size: Patch token size.
            in_chans: Number of input image channels.
            embed_dim: Number of linear projection output channels.
            norm_layer: Normalization layer.
    """


    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Optional[Callable] = None,
        flatten_embedding: bool = True,
    ) -> None:
        """用途：
            计算 patch 网格属性并创建卷积投影与可选归一化层。

        参数：
            img_size：输入图像尺寸，可以是整数或高宽二元组。 类型提示：`Union[int, Tuple[int, int]]`。 默认值：`224`。
            patch_size：每个图像 patch 的高宽尺寸。 类型提示：`Union[int, Tuple[int, int]]`。 默认值：`16`。
            in_chans：输入图像通道数。 类型提示：`int`。 默认值：`3`。
            embed_dim：Transformer token 的嵌入维度。 类型提示：`int`。 默认值：`768`。
            norm_layer：归一化层类型或构造函数。 类型提示：`Optional[Callable]`。 默认值：`None`。
            flatten_embedding：是否把二维 patch 网格展平为 token 序列。 类型提示：`bool`。 默认值：`True`。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 统一把尺寸转换为 (H,W)，便于支持非方形输入配置。
            - 整数除法得到名义 patch 网格尺寸。
            - 保存空间元数据，供前向校验和 FLOPs 估算使用。
            - 保存输入通道与 token 嵌入维度。
            - True 输出 [B,N,D]，False 输出 [B,H_p,W_p,D]。
            - 此卷积等价于对每个不重叠 patch 执行共享线性投影。
            - 未提供 norm_layer 时不对 token 做额外归一化。
        """
        super().__init__()


        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)

        patch_grid_size = (
            image_HW[0] // patch_HW[0],
            image_HW[1] // patch_HW[1],
        )


        self.img_size = image_HW
        self.patch_size = patch_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]


        self.in_chans = in_chans
        self.embed_dim = embed_dim


        self.flatten_embedding = flatten_embedding


        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW)

        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()


    def forward(self, x: Tensor) -> Tensor:
        """用途：
            将 [B,C,H,W] 图像转换为 token 序列或 patch 网格。

        参数：
            x：输入张量；具体形状由所属模块决定。 类型提示：`Tensor`。

        返回：
            当前模块完成前向计算后的张量、特征字典或预测结果。

        主要流程：
            - 读取实际输入空间尺寸并取得配置的 patch 尺寸。
            - 高宽必须可被 patch 完整划分，避免边缘信息被卷积静默舍弃。
            - 卷积输出为 [B,D,H_p,W_p] 的 patch 特征图。
            - 保存实际 patch 网格尺寸，支持不同于初始化 img_size 的合法输入。
            - 展平空间维并转为 Transformer 所需的 [B,N,D]。
            - 对每个 patch token 应用归一化或恒等映射。
            - 请求网格输出时恢复为通道后置的 [B,H_p,W_p,D]。
        """
        _, _, H, W = x.shape
        patch_H, patch_W = self.patch_size


        assert H % patch_H == 0, f"Input image height {H} is not a multiple of patch height {patch_H}"
        assert W % patch_W == 0, f"Input image width {W} is not a multiple of patch width: {patch_W}"


        x = self.proj(x)  # B C H W

        H, W = x.size(2), x.size(3)

        x = x.flatten(2).transpose(1, 2)  # B HW C

        x = self.norm(x)

        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)  # B H W C
        return x


    def flops(self) -> float:
        """用途：
            估算固定初始化尺寸下 patch 投影与归一化的浮点运算量。

        参数：
            无调用方需要提供的显式参数。

        返回：
            当前 PatchEmbed 卷积和可选归一化的估算浮点运算量。

        主要流程：
            - 取名义输出 patch 网格高宽。
            - 每个位置执行 D×C×patch_area 次乘加量级运算。
            - 归一化层按每个位置、每个通道追加近似运算量。
        """
        Ho, Wo = self.patches_resolution

        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])

        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops
