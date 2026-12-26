# 文件功能：递归构造 PEFT 优化器参数组，并为每个参数保存完整名称及逐参数学习率/衰减策略。
# 主要用途：按名称分组可训练参数，并保留参数名以便核查优化器状态。
# 使用方式：在 optim_wrapper 配置中设置 `constructor='PEFTOptimWrapperConstructor'`，并可通过 `paramwise_cfg` 定制参数策略。
# Copyright (c) OpenMMLab. All rights reserved.

import logging

from typing import List, Optional, Union

from mmengine.optim.optimizer.optimizer_wrapper import OptimWrapper


import torch
import torch.nn as nn

from torch.nn import GroupNorm, LayerNorm


from mmengine.logging import print_log
from mmengine.registry import OPTIM_WRAPPER_CONSTRUCTORS, OPTIM_WRAPPERS, OPTIMIZERS
from mmengine.utils import is_list_of
from mmengine.utils.dl_utils import mmcv_full_available
from mmengine.utils.dl_utils.parrots_wrapper import _BatchNorm, _InstanceNorm
from mmengine.optim.optimizer import DefaultOptimWrapperConstructor, OptimWrapper


@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
class PEFTOptimWrapperConstructor(DefaultOptimWrapperConstructor):
    """用途：
        递归构造带完整参数名的 optimizer 参数组，用于记录参与更新的参数。

    构造参数：
        optim_wrapper_cfg：优化器包装器及底层 optimizer 的配置。 类型提示：`dict`。
        paramwise_cfg：按参数名称或模块类型设置学习率、权重衰减的规则。 类型提示：`Optional[dict]`。 默认值：`None`。

    主要属性：
        本类不新增持久属性，主要复用父类状态。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(self, optim_wrapper_cfg: dict, paramwise_cfg: Optional[dict] = None):
        # assert "keywords" in optim_wrapper_cfg
        # self.keywords = optim_wrapper_cfg.pop("keywords")
        """用途：
            复用默认构造器解析基础 optimizer 与 paramwise_cfg。

        参数：
            optim_wrapper_cfg：优化器包装器及底层 optimizer 的配置。 类型提示：`dict`。
            paramwise_cfg：按参数名称或模块类型设置学习率、权重衰减的规则。 类型提示：`Optional[dict]`。 默认值：`None`。

        返回：
            无显式返回值；完成当前对象的初始化。
        """
        super().__init__(optim_wrapper_cfg, paramwise_cfg)


    def add_params(
        self,
        params: List[dict],
        module: nn.Module,
        prefix: str = "",
        is_dcn_module: Optional[Union[int, float]] = None,
    ) -> None:
        # get param-wise options
        """用途：
            递归把可训练参数加入独立参数组，并额外保存与参数一一对应的 names。

        参数：
            params：正在构造的 optimizer 参数组列表。 类型提示：`List[dict]`。
            module：当前处理的 PyTorch 模块。 类型提示：`nn.Module`。
            prefix：递归遍历形成的模块/参数完整名称前缀。 类型提示：`str`。 默认值：`''`。
            is_dcn_module：当前模块是否为可变形卷积，用于决定参数衰减规则。 类型提示：`Optional[Union[int, float]]`。 默认值：`None`。

        返回：
            无显式返回值（Python 返回 `None`）；结果通过对象状态或传入容器体现。

        主要流程：
            - custom_keys 可为名称包含匹配指定 lr/decay 倍率。
            - 先字典序、再按长度降序，保证更具体的长关键字优先命中。
            - 读取 MMEngine 标准逐参数倍率策略。
            - 标记当前模块是否归一化层或深度可分离卷积。
            - 只处理当前模块的直接参数，子模块在函数末尾递归处理。
            - MosaicTuneV2DinoVisionTransformer.train 已冻结的参数不交给优化器。
            - names 保存对应的完整参数名。
            - 可选跳过共享参数导致的重复加入。
        """
        custom_keys = self.paramwise_cfg.get("custom_keys", {})
        # first sort with alphabet order and then sort with reversed len of str

        sorted_keys = sorted(sorted(custom_keys.keys()), key=len, reverse=True)


        bias_lr_mult = self.paramwise_cfg.get("bias_lr_mult", None)
        bias_decay_mult = self.paramwise_cfg.get("bias_decay_mult", None)
        norm_decay_mult = self.paramwise_cfg.get("norm_decay_mult", None)
        dwconv_decay_mult = self.paramwise_cfg.get("dwconv_decay_mult", None)
        flat_decay_mult = self.paramwise_cfg.get("flat_decay_mult", None)
        bypass_duplicate = self.paramwise_cfg.get("bypass_duplicate", False)
        dcn_offset_lr_mult = self.paramwise_cfg.get("dcn_offset_lr_mult", None)

        # special rules for norm layers and depth-wise conv layers

        is_norm = isinstance(module, (_BatchNorm, _InstanceNorm, GroupNorm, LayerNorm))
        is_dwconv = (
            isinstance(module, torch.nn.Conv2d) and module.in_channels == module.groups
        )


        for name, param in module.named_parameters(recurse=False):

            if not param.requires_grad:
                continue

            param_group = {"params": [param], "names": [f"{prefix}.{name}"]}

            if bypass_duplicate and self._is_in(param_group, params):
                print_log(
                    f"{prefix} is duplicate. It is skipped since "
                    f"bypass_duplicate={bypass_duplicate}",
                    logger="current",
                    level=logging.WARNING,
                )
                continue

            if not param.requires_grad:
                params.append(param_group)
                continue

            # if the parameter match one of the custom keys, ignore other rules

            is_custom = False
            for key in sorted_keys:
                if key in f"{prefix}.{name}":

                    is_custom = True
                    lr_mult = custom_keys[key].get("lr_mult", 1.0)
                    param_group["lr"] = self.base_lr * lr_mult

                    if self.base_wd is not None:
                        decay_mult = custom_keys[key].get("decay_mult", 1.0)
                        param_group["weight_decay"] = self.base_wd * decay_mult
                    # add custom settings to param_group

                    for k, v in custom_keys[key].items():
                        param_group[k] = v
                    break


            if not is_custom:
                # bias_lr_mult affects all bias parameters
                # except for norm.bias dcn.conv_offset.bias
                if (
                    name == "bias"
                    and not (is_norm or is_dcn_module)
                    and bias_lr_mult is not None
                ):

                    param_group["lr"] = self.base_lr * bias_lr_mult

                if (
                    prefix.find("conv_offset") != -1
                    and is_dcn_module
                    and dcn_offset_lr_mult is not None
                    and isinstance(module, torch.nn.Conv2d)
                ):
                    # deal with both dcn_offset's bias & weight

                    param_group["lr"] = self.base_lr * dcn_offset_lr_mult

                # apply weight decay policies

                if self.base_wd is not None:
                    # norm decay
                    if is_norm and norm_decay_mult is not None:
                        param_group["weight_decay"] = self.base_wd * norm_decay_mult
                    # bias lr and decay
                    elif (
                        name == "bias"
                        and not is_dcn_module
                        and bias_decay_mult is not None
                    ):
                        param_group["weight_decay"] = self.base_wd * bias_decay_mult
                    # depth-wise conv
                    elif is_dwconv and dwconv_decay_mult is not None:
                        param_group["weight_decay"] = self.base_wd * dwconv_decay_mult
                    # flatten parameters except dcn offset
                    elif (
                        param.ndim == 1
                        and not is_dcn_module
                        and flat_decay_mult is not None
                    ):
                        param_group["weight_decay"] = self.base_wd * flat_decay_mult

            params.append(param_group)

            for key, value in param_group.items():
                full_name = f"{prefix}.{name}" if prefix else name
                if key == "params":
                    print_log(
                        f"paramwise_options -- {full_name}:num of {key}={sum(v.numel() for v in value)}",
                        logger="current",
                    )
                else:
                    print_log(
                        f"paramwise_options -- {full_name}:{key}={value}",
                        logger="current",
                    )


        if mmcv_full_available():
            from mmcv.ops import DeformConv2d, ModulatedDeformConv2d

            is_dcn_module = isinstance(module, (DeformConv2d, ModulatedDeformConv2d))
        else:
            is_dcn_module = False

        for child_name, child_mod in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            self.add_params(
                params, child_mod, prefix=child_prefix, is_dcn_module=is_dcn_module
            )


    def __call__(self, model: nn.Module) -> OptimWrapper:
        """用途：
            构造入口：先触发模型冻结策略，再建立 raw optimizer 和优化器包装器。

        参数：
            model：参与参数选择、训练或保存的模型/骨干对象。 类型提示：`nn.Module`。

        返回：
            根据配置构造完成的 OptimWrapper 对象。

        主要流程：
            - 关键调用：MosaicTuneV2DinoVisionTransformer.train() 按适配器和归一化层设置 requires_grad。
            - 解开外层模型包装器，避免参数名前缀和递归遍历错误。
            - 复制配置，防止构建过程原地污染 Runner 持有的 cfg。
            - raw optimizer 配置与包装器配置分开构建。
            - 有 paramwise_cfg 时递归创建带 names 的参数组。
            - 根据注册表创建 AdamW/SGD 等真实优化器。
            - 最后以 raw optimizer 为默认参数创建 MosaicTuneOptimWrapper 等包装器。
            - Runner 后续通过该对象调用 update_params(loss, model=backbone)。
        """
        model.train()

        if hasattr(model, "module"):
            model = model.module


        optim_wrapper_cfg = self.optim_wrapper_cfg.copy()
        optim_wrapper_cfg.setdefault("type", "OptimWrapper")

        optimizer_cfg = self.optimizer_cfg.copy()
        # if no paramwise option is specified, just use the global setting

        if not self.paramwise_cfg:
            optimizer_cfg["params"] = model.parameters()
            optimizer = OPTIMIZERS.build(optimizer_cfg)

        else:
            # set param-wise lr and weight decay recursively
            params: List = []
            self.add_params(params, model)
            optimizer_cfg["params"] = params

            optimizer = OPTIMIZERS.build(optimizer_cfg)

        optim_wrapper = OPTIM_WRAPPERS.build(
            optim_wrapper_cfg, default_args=dict(optimizer=optimizer)
        )

        return optim_wrapper
