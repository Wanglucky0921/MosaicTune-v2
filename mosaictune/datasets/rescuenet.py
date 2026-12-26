# 文件功能：定义 RescueNet 五类灾害场景语义分割数据集及其可视化颜色表。
# 主要用途：作为 Potsdam→RescueNet 等 DG 设置中的目标域验证或测试数据集。
# 使用方式：导入扩展包后，在 MMSeg 数据配置中填写 `type='RescueDataset'` 和对应路径、pipeline。
# Copyright (c) OpenMMLab. All rights reserved.

from mmseg.registry import DATASETS

from mmseg.datasets import BaseSegDataset


@DATASETS.register_module()

class RescueDataset(BaseSegDataset):
    """用途：
        定义 RescueNet 灾害场景五类语义分割数据集及可视化元信息。

    构造参数：
        **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

    主要属性：
        METAINFO：metainfo 会被 Runner 传播到 model、metric 和 visualizer。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    METAINFO = dict(classes = ('impervious_surface', 'building',  'vegetation',
                 'car', 'clutter'),
    palette = [[255, 255, 255], [0, 0, 255], [0, 255, 0],
                 [255, 255, 0], [255, 0, 0]])


    def __init__(self, **kwargs):
        """用途：
            kwargs 由配置系统传入，包含根路径、相对前缀和测试 pipeline。

        参数：
            **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - RescueNet 图像为 jpg，标签使用“_lab.png”后缀，并采用 reduce_zero_label 约定。
        """
        super(RescueDataset, self).__init__(
            img_suffix='.jpg',
            seg_map_suffix='_lab.png',
            reduce_zero_label=True,
            **kwargs)
