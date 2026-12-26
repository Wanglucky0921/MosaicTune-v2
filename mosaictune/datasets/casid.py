# 文件功能：定义 CASID 遥感语义分割数据集的类别、调色板和文件后缀规则。
# 主要用途：支持 MosaicTune-v2 在不同气候域上的领域泛化训练与评测。
# 使用方式：先导入 `mosaictune` 完成注册，再在配置中设置 `dataset.type='CasidDataset'`。

from mmseg.registry import DATASETS

from mmseg.datasets import BaseSegDataset


@DATASETS.register_module()

class CasidDataset(BaseSegDataset):
    """用途：
        定义 CASID 多气候域语义分割数据集的五类标签、颜色表和文件后缀约定。

    构造参数：
        **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

    主要属性：
        METAINFO：数据集元信息会传给可视化器和 IoU 指标；类别索引必须与标签像素值一致。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    METAINFO = dict(classes = ('background', 'building', 'forest', 'road', 'water'),
    palette = [[0, 0, 0,], [255, 255, 0], [85, 255, 0], [255, 0, 0], [0, 112, 255]])


    def __init__(self, **kwargs):
        """用途：
            接收配置中的 data_root、data_prefix、pipeline 等通用参数。

        参数：
            **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 本实现不支持通过 split 文件切分，只接受未设置或 train；验证域由 data_prefix 区分。
            - BaseSegDataset 若收到 split 会尝试读取列表文件，因此在这里移除兼容字段。
            - 固定 CASID 图像与标签后缀，其他路径和 pipeline 继续交给父类。
        """
        assert kwargs.get('split') in [None, 'train']

        if 'split' in kwargs:
            kwargs.pop('split')

        super(CasidDataset, self).__init__(
            img_suffix='.png',
            seg_map_suffix='-label.png',
            # split=None,
            **kwargs)
