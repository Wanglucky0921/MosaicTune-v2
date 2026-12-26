# 文件功能：定义映射到 RescueNet 五类标签空间的 Potsdam 语义分割数据集。
# 主要用途：使 Potsdam 源域与 RescueNet 目标域共享类别定义，用于跨域 DG 实验。
# 使用方式：导入扩展包后，在数据配置中设置 `type='PotsdamRescueDataset'` 并提供 data_root、data_prefix 和 pipeline。
# Copyright (c) OpenMMLab. All rights reserved.

from mmseg.registry import DATASETS

from mmseg.datasets import BaseSegDataset


@DATASETS.register_module()

class PotsdamRescueDataset(BaseSegDataset):
    """用途：
        把 Potsdam 样本按 RescueNet 五类标签空间组织为 MMSeg 数据集。

    构造参数：
        **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

    主要属性：
        METAINFO：类别顺序与颜色表同时供训练标签解释、评估和绘图使用。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    METAINFO = dict(classes = ('impervious_surface', 'building',  'vegetation',
                 'car', 'clutter'),
    palette = [[255, 255, 255], [0, 0, 255], [0, 255, 0],
                 [255, 255, 0], [255, 0, 0]])


    def __init__(self, **kwargs):
        """用途：
            kwargs 包含 data_root、data_prefix、pipeline 等配置项。

        参数：
            **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 图像/标签均为 png；reduce_zero_label=True 会把原 0 类按 MMSeg 约定移为 ignore/重编号。
        """
        super(PotsdamRescueDataset, self).__init__(
            img_suffix='.png',
            seg_map_suffix='.png',
            reduce_zero_label=True,
            **kwargs)
