# 文件功能：实现适用于 MMSeg 多尺度特征输出的 DINOv2 Vision Transformer 骨架。
# 主要用途：提供 PatchEmbed、位置编码插值、Transformer Block 堆叠和指定层二维特征抽取，并作为 MosaicTune-v2 的父类。
# 使用方式：可在配置中直接设置 `backbone.type='DinoVisionTransformer'`，或由 MosaicTuneV2DinoVisionTransformer 继承使用。
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py


from functools import partial

import math
from typing import Sequence, Tuple, Union, Callable


import torch
import torch.nn as nn
import torch.utils.checkpoint

from mmseg.models.builder import BACKBONES

from mmengine.model import BaseModule

import torch.nn.functional as F

from .dino_layers import (
    Mlp,
    PatchEmbed,
    SwiGLUFFNFused,
    MemEffAttention,
    NestedTensorBlock as Block,
)


def named_apply(
    fn: Callable, module: nn.Module, name="", depth_first=True, include_root=False
) -> nn.Module:
    """用途：
        以带完整层级名称的方式递归访问模块树并调用 fn。

    参数：
        fn：递归访问每个模块时调用的回调函数。 类型提示：`Callable`。
        module：当前处理的 PyTorch 模块。 类型提示：`nn.Module`。
        name：模块、参数、样本或可视化结果的名称。 默认值：`''`。
        depth_first：为真时先递归子模块再处理父模块；为假时顺序相反。 默认值：`True`。
        include_root：递归访问时是否同时对根模块调用回调。 默认值：`False`。

    返回：
        递归处理后的根模块对象。

    主要流程：
        - 广度优先语义下，先处理当前节点再处理子节点。
        - 遍历直接子模块并拼出点分隔完整名称。
        - 递归时子节点必须纳入回调范围。
        - 深度优先语义下，在所有子节点完成后再处理当前节点。
    """
    if not depth_first and include_root:
        fn(module=module, name=name)

    for child_name, child_module in module.named_children():
        child_name = ".".join((name, child_name)) if name else child_name

        named_apply(
            fn=fn,
            module=child_module,
            name=child_name,
            depth_first=depth_first,
            include_root=True,
        )

    if depth_first and include_root:
        fn(module=module, name=name)
    return module


class BlockChunk(nn.ModuleList):
    """用途：
        用 ModuleList 顺序执行一组 Transformer Block，服务于 FSDP 分块包装。

    构造参数：
        无本类新增的显式构造参数；其余初始化行为由父类提供。

    主要属性：
        本类不新增持久属性，主要复用父类状态。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def forward(self, x):
        """用途：
            将输入依次送入此 chunk 中的 Identity/Transformer Block。

        参数：
            x：输入张量；具体形状由所属模块决定。

        返回：
            经过当前 Transformer Block 或 Block 序列处理的 token 张量；列表输入时返回列表。

        主要流程：
            - 每层输出作为下一层输入。
        """
        for b in self:
            x = b(x)
        return x


@BACKBONES.register_module()
class DinoVisionTransformer(BaseModule):
    """用途：
        实现可供 MMSeg 使用的 DINOv2 ViT 骨干及多尺度中间特征输出接口。

    构造参数：
        img_size：输入图像尺寸，可以是整数或高宽二元组。 默认值：`224`。
        patch_size：每个图像 patch 的高宽尺寸。 默认值：`16`。
        in_chans：输入图像通道数。 默认值：`3`。
        embed_dim：Transformer token 的嵌入维度。 默认值：`768`。
        depth：Transformer Block 的总层数。 默认值：`12`。
        num_heads：多头自注意力的头数。 默认值：`12`。
        mlp_ratio：MLP 隐藏维度相对嵌入维度的倍率。 默认值：`4.0`。
        qkv_bias：Q/K/V 联合投影是否使用偏置。 默认值：`True`。
        ffn_bias：FFN 线性层是否使用偏置。 默认值：`True`。
        proj_bias：注意力输出投影是否使用偏置。 默认值：`True`。
        drop_path_rate：全部 Block 使用的最大随机深度概率。 默认值：`0.0`。
        drop_path_uniform：是否让所有 Block 使用相同的随机深度概率。 默认值：`False`。
        init_values：LayerScale 的初始缩放值；为空时可禁用该层。 默认值：`None`。
        embed_layer：图像到 patch token 的嵌入层类型。 默认值：`PatchEmbed`。
        act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 默认值：`nn.GELU`。
        block_fn：Transformer Block 的构造函数或预绑定工厂。 默认值：`partial(Block, attn_class=MemEffAttention)`。
        ffn_layer：前馈网络的类型、构造函数或预设名称。 默认值：`'mlp'`。
        block_chunks：Block 分块数量，用于 FSDP 等分块包装场景。 默认值：`1`。
        out_indices：需要作为多尺度特征返回的 Block 索引。 默认值：`[7, 11, 15, 23]`。
        init_cfg：MMEngine 模块初始化配置。 默认值：`None`。

    主要属性：
        out_indices：out_indices 决定语义分割解码头接收哪些层的 patch 特征。
        num_features：对外特征维与 token 嵌入维均为 embed_dim。
        embed_dim：对外特征维与 token 嵌入维均为 embed_dim。
        num_tokens：当前只使用一个可学习 cls_token。
        n_blocks：保存深度、头数和 patch 大小供特征提取及形状恢复使用。
        num_heads：当前对象使用的 `num_heads` 数量配置。
        patch_size：以二元组保存的图像 patch 高度和宽度。
        patch_embed：卷积式 PatchEmbed 将输入图像转换为 [B,N,D]。
        cls_token：cls_token 在每个样本前扩展并拼到 patch tokens 首位。
        pos_embed：位置编码包含一个 cls 位置和 num_patches 个网格位置。
        chunked_blocks：是否把 Transformer Block 分装到多个 BlockChunk 中。
        blocks：外层 ModuleList 保存各顺序 BlockChunk。
        norm：最终 LayerNorm 供中间层提取接口使用；分类 head 在分割中为空操作。
        head：骨干顶端的任务头；基础特征提取模式下通常为恒等映射。
        mask_token：mask_token 支持 DINO 自监督预训练/特征提取时替换指定 patch。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        ffn_bias=True,
        proj_bias=True,
        drop_path_rate=0.0,
        drop_path_uniform=False,
        init_values=None,  # for layerscale: None or 0 => no layerscale
        embed_layer=PatchEmbed,
        act_layer=nn.GELU,
        block_fn=partial(Block, attn_class=MemEffAttention),
        ffn_layer="mlp",
        block_chunks=1,
        out_indices=[7, 11, 15, 23],
        init_cfg=None,
    ):
        """用途：
            创建 patch/token 参数、位置编码、Transformer Blocks 和输出层索引。

        参数：
            img_size：输入图像尺寸，可以是整数或高宽二元组。 默认值：`224`。
            patch_size：每个图像 patch 的高宽尺寸。 默认值：`16`。
            in_chans：输入图像通道数。 默认值：`3`。
            embed_dim：Transformer token 的嵌入维度。 默认值：`768`。
            depth：Transformer Block 的总层数。 默认值：`12`。
            num_heads：多头自注意力的头数。 默认值：`12`。
            mlp_ratio：MLP 隐藏维度相对嵌入维度的倍率。 默认值：`4.0`。
            qkv_bias：Q/K/V 联合投影是否使用偏置。 默认值：`True`。
            ffn_bias：FFN 线性层是否使用偏置。 默认值：`True`。
            proj_bias：注意力输出投影是否使用偏置。 默认值：`True`。
            drop_path_rate：全部 Block 使用的最大随机深度概率。 默认值：`0.0`。
            drop_path_uniform：是否让所有 Block 使用相同的随机深度概率。 默认值：`False`。
            init_values：LayerScale 的初始缩放值；为空时可禁用该层。 默认值：`None`。
            embed_layer：图像到 patch token 的嵌入层类型。 默认值：`PatchEmbed`。
            act_layer：激活层类型或构造函数，用于创建模块中的非线性变换。 默认值：`nn.GELU`。
            block_fn：Transformer Block 的构造函数或预绑定工厂。 默认值：`partial(Block, attn_class=MemEffAttention)`。
            ffn_layer：前馈网络的类型、构造函数或预设名称。 默认值：`'mlp'`。
            block_chunks：Block 分块数量，用于 FSDP 等分块包装场景。 默认值：`1`。
            out_indices：需要作为多尺度特征返回的 Block 索引。 默认值：`[7, 11, 15, 23]`。
            init_cfg：MMEngine 模块初始化配置。 默认值：`None`。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 输入图像尺寸。
            - 输入图像通道数。
            - 注意力头数。
            - 保存深度、头数和 patch 大小供特征提取及形状恢复使用。
            - 卷积式 PatchEmbed 将输入图像转换为 [B,N,D]。
            - 可选择所有 Block 使用相同随机深度率。
            - identity 模式创建不改变输入的占位 FFN。
            - 保持与普通 FFN 构造签名兼容。
        """
        super().__init__(init_cfg)

        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.out_indices = out_indices


        self.num_features = (
            self.embed_dim
        ) = embed_dim  # num_features for consistency with other models

        self.num_tokens = 1

        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size


        self.patch_embed = embed_layer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        num_patches = self.patch_embed.num_patches


        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + self.num_tokens, embed_dim)
        )


        if drop_path_uniform is True:
            dpr = [drop_path_rate] * depth

        else:
            dpr = [
                x.item() for x in torch.linspace(0, drop_path_rate, depth)
            ]  # stochastic depth decay rule


        if ffn_layer == "mlp":
            ffn_layer = Mlp

        elif ffn_layer == "swiglufused" or ffn_layer == "swiglu":
            ffn_layer = SwiGLUFFNFused

        elif ffn_layer == "identity":


            def f(*args, **kwargs):
                """用途：
                    保持与普通 FFN 构造签名兼容。

                参数：
                    *args：继续转交父类或被包装构造函数的位置参数。
                    **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

                返回：
                    函数计算得到的结果；具体结构见用途和主要流程。
                """
                return nn.Identity()

            ffn_layer = f

        else:
            raise NotImplementedError


        blocks_list = [
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                ffn_layer=ffn_layer,
                init_values=init_values,
            )
            for i in range(depth)
        ]

        if block_chunks > 0:
            self.chunked_blocks = True

            chunked_blocks = []

            chunksize = depth // block_chunks
            for i in range(0, depth, chunksize):
                # this is to keep the block index consistent if we chunk the block list
                chunked_blocks.append(
                    [nn.Identity()] * i + blocks_list[i : i + chunksize]
                )

            self.blocks = nn.ModuleList([BlockChunk(p) for p in chunked_blocks])

        else:
            self.chunked_blocks = False
            self.blocks = nn.ModuleList(blocks_list)


        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()


        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))


    def interpolate_pos_encoding(self, x, w, h):
        """用途：
            把预训练方形位置编码双三次插值到当前输入的 patch 网格。

        参数：
            x：输入张量；具体形状由所属模块决定。
            w：图像或 patch 网格的宽度。
            h：图像或 patch 网格的高度。

        返回：
            与当前 patch 网格尺寸匹配的位置编码张量。

        主要流程：
            - 暂存输入精度，插值使用 float 后再恢复。
            - 当前 patch 数与预训练位置编码 patch 数分别记为 npatch、N。
            - patch 数相同且输入为方形时无需插值。
            - float32 插值能减少半精度位置编码误差。
            - cls 位置保持不变，仅对二维 patch 位置插值。
            - 读取嵌入维和当前目标 patch 网格高宽。
            - 先恢复预训练二维网格，再在空间维执行双三次插值。
            - 拼回 cls 位置并恢复输入 dtype。
        """
        previous_dtype = x.dtype

        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1

        if npatch == N and w == h:
            return self.pos_embed

        pos_embed = self.pos_embed.float()

        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]

        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        # we add a small number to avoid floating point error in the interpolation
        # see discussion at https://github.com/facebookresearch/dino/issues/8

        w0, h0 = w0 + 0.1, h0 + 0.1


        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(
                1, int(math.sqrt(N)), int(math.sqrt(N)), dim
            ).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode="bicubic",
        )


        assert (
            int(w0) == patch_pos_embed.shape[-2]
            and int(h0) == patch_pos_embed.shape[-1]
        )

        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)

        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(
            previous_dtype
        )


    def prepare_tokens_with_masks(self, x, masks=None):
        """用途：
            图像前处理主路径：patch 嵌入、可选掩码替换、cls 拼接、位置编码相加。

        参数：
            x：输入张量；具体形状由所属模块决定。
            masks：与输入图像对应的 patch mask。 默认值：`None`。

        返回：
            加入 cls token、mask token 和位置编码后的 token 序列。

        主要流程：
            - 保存批量/输入空间尺寸供位置编码插值使用。
            - 映射为 [B,N,D]。
            - 掩码位置用可学习 mask_token 替代原始 patch 表示。
            - 为批内每个样本扩展 cls_token 并放到序列首位。
            - 加入与当前分辨率匹配的位置编码。
        """
        B, nc, w, h = x.shape

        x = self.patch_embed(x)

        if masks is not None:
            x = torch.where(
                masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x
            )


        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)

        x = x + self.interpolate_pos_encoding(x, w, h)

        return x


    def forward_features_list(self, x_list, masks_list):
        """用途：
            支持多种分辨率/长度输入列表的 DINO 自监督特征路径。

        参数：
            x_list：多组、可能具有不同长度的 token 张量列表。
            masks_list：与多组输入序列逐一对应的 patch mask 列表。

        返回：
            每组输入对应的特征字典列表。

        主要流程：
            - 每个输入独立转为 token，然后作为列表联合经过 NestedTensor Blocks。
            - 嵌套 Block 用块对角注意力避免不同输入互相通信。
            - 保存所有最终序列并逐输入组织标准特征字典。
            - 最终归一化后分别切分 cls token 与 patch tokens。
        """
        x = [
            self.prepare_tokens_with_masks(x, masks)
            for x, masks in zip(x_list, masks_list)
        ]

        for blk in self.blocks:
            x = blk(x)


        all_x = x
        output = []
        for x, masks in zip(all_x, masks_list):

            x_norm = self.norm(x)
            output.append(
                {
                    "x_norm_clstoken": x_norm[:, 0],
                    "x_norm_patchtokens": x_norm[:, 1:],
                    "x_prenorm": x,
                    "masks": masks,
                }
            )
        return output


    def forward_features(self, x, masks=None):
        """用途：
            MMSeg 主干特征路径：在 out_indices 抽取并恢复四维特征图。

        参数：
            x：输入张量；具体形状由所属模块决定。
            masks：与输入图像对应的 patch mask。 默认值：`None`。

        返回：
            包含归一化 cls token、patch token、预归一化特征和 mask 的字典。

        主要流程：
            - 记录输入批量和空间大小，用于 patch token 网格恢复。
            - 列表输入分派到变长序列专用路径。
            - 普通图像先转换为带 cls/位置编码的 token 序列。
            - 按配置层索引收集多级分割特征。
            - 顺序执行 DINO/MosaicTune-v2 Transformer Block。
            - 命中 out_indices 时去掉 cls_token 并恢复 [B,D,H_p,W_p]。
        """
        B, _, h, w = x.shape

        if isinstance(x, list):
            return self.forward_features_list(x, masks)


        x = self.prepare_tokens_with_masks(x, masks)

        outs = []
        for idx, blk in enumerate(self.blocks):

            x = blk(x)

            if idx in self.out_indices:
                outs.append(
                    x[:, 1:, :]
                    .permute(0, 2, 1)
                    .reshape(B, -1, h // self.patch_size, w // self.patch_size)
                    .contiguous()
                )
        return outs


    def _get_intermediate_layers_not_chunked(self, x, n=1):
        """用途：
            从未分块 Block 列表提取指定中间层的完整 token 序列。

        参数：
            x：输入张量；具体形状由所属模块决定。
            n：需要返回的中间层数量或显式层索引序列。 默认值：`1`。

        返回：
            指定普通 Block 层输出的 token 张量列表。

        主要流程：
            - 准备首层输入 token。
            - 整数 n 表示最后 n 层；序列 n 表示显式层号集合。
            - 所有层仍顺序执行，只缓存目标层输出。
            - 防止请求了超出实际深度的层号。
        """
        x = self.prepare_tokens_with_masks(x)
        # If n is an int, take the n last blocks. If it's a list, take them
        output, total_block_len = [], len(self.blocks)

        blocks_to_take = (
            range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        )

        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in blocks_to_take:
                output.append(x)

        assert len(output) == len(
            blocks_to_take
        ), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output


    def _get_intermediate_layers_chunked(self, x, n=1):
        """用途：
            从 FSDP 分块布局提取指定中间层，同时维护全局层号。

        参数：
            x：输入张量；具体形状由所属模块决定。
            n：需要返回的中间层数量或显式层索引序列。 默认值：`1`。

        返回：
            指定分块 Block 层输出的 token 张量列表。

        主要流程：
            - 初始化 token、输出列表及全局 Block 计数器。
            - 逐 chunk 遍历，并跳过为索引一致性补入的前置 Identity。
        """
        x = self.prepare_tokens_with_masks(x)
        output, i, total_block_len = [], 0, len(self.blocks[-1])
        # If n is an int, take the n last blocks. If it's a list, take them
        blocks_to_take = (
            range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        )

        for block_chunk in self.blocks:
            for blk in block_chunk[i:]:  # Passing the nn.Identity()
                x = blk(x)
                if i in blocks_to_take:
                    output.append(x)
                i += 1
        assert len(output) == len(
            blocks_to_take
        ), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output


    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: Union[int, Sequence] = 1,  # Layers or n last layers to take
        reshape: bool = False,
        return_class_token: bool = False,
        norm=True,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor]]]:
        """用途：
            公共中间层接口，可选归一化、空间重排和返回 cls_token。

        参数：
            x：输入张量；具体形状由所属模块决定。 类型提示：`torch.Tensor`。
            n：需要返回的中间层数量或显式层索引序列。 类型提示：`Union[int, Sequence]`。 默认值：`1`。
            reshape：是否把 token 序列恢复为二维特征图。 类型提示：`bool`。 默认值：`False`。
            return_class_token：是否同时返回 cls token。 类型提示：`bool`。 默认值：`False`。
            norm：是否或如何对中间特征执行最终归一化。 默认值：`True`。

        返回：
            选定层的中间特征；可选同时返回 cls token。

        主要流程：
            - 根据构造时的 Block 存储布局选择内部实现。
            - 可选对每个目标层输出应用共享最终 LayerNorm。
            - 先保存 cls_token，再从特征输出中移除序列首位。
            - reshape=True 时将 patch token 恢复为 [B,D,H_p,W_p]。
            - 请求类别 token 时按层返回 (patch_features, cls_token) 二元组。
        """
        if self.chunked_blocks:
            outputs = self._get_intermediate_layers_chunked(x, n)
        else:
            outputs = self._get_intermediate_layers_not_chunked(x, n)

        if norm:
            outputs = [self.norm(out) for out in outputs]

        class_tokens = [out[:, 0] for out in outputs]
        outputs = [out[:, 1:] for out in outputs]

        if reshape:
            B, _, w, h = x.shape
            outputs = [
                out.reshape(B, w // self.patch_size, h // self.patch_size, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
                for out in outputs
            ]

        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        return tuple(outputs)


    def forward(self, *args, **kwargs):
        """用途：
            MMSeg 调用入口：抽取四级特征并调整为空间金字塔尺度。

        参数：
            *args：继续转交父类或被包装构造函数的位置参数。
            **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

        返回：
            当前模块完成前向计算后的张量、特征字典或预测结果。

        主要流程：
            - forward_features 返回 out_indices 对应的特征集合。
            - 普通路径 ret 是 Tensor 列表，调整为相对 patch 网格的 ×4/×2/×1/×0.5。
            - 嵌套返回结构时对第一组特征内部执行同样尺度调整。
            - 多尺度列表交给 MMSeg decode_head/auxiliary_head。
        """
        ret = self.forward_features(*args, **kwargs)

        if isinstance(ret[0], torch.Tensor):
            ret[0] = F.interpolate(
                ret[0], scale_factor=4, mode="bilinear", align_corners=False
            )
            ret[1] = F.interpolate(
                ret[1], scale_factor=2, mode="bilinear", align_corners=False
            )
            ret[3] = F.interpolate(
                ret[3], scale_factor=0.5, mode="bilinear", align_corners=False
            )

        else:
            ret[0][0] = F.interpolate(
                ret[0][0], scale_factor=4, mode="bilinear", align_corners=False
            )
            ret[0][1] = F.interpolate(
                ret[0][1], scale_factor=2, mode="bilinear", align_corners=False
            )
            ret[0][3] = F.interpolate(
                ret[0][3], scale_factor=0.5, mode="bilinear", align_corners=False
            )

        return ret
