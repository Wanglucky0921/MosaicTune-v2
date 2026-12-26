# 文件功能：把一个有标签源域数据集和一个目标域数据集包装成同步返回的 DA 配对数据集。
# 主要用途：为 DACS 训练步骤提供 `source_data` 与 `target_data`，并通过取模处理两域长度不一致。
# 使用方式：在 DA 配置中设置 `dataset.type='UDA_dataset'`，并传入 `source_dataset`、`target_dataset` 两个嵌套配置。
# from .basesegdataset import BaseSegDataset

from mmseg.registry import DATASETS


@DATASETS.register_module()

class UDA_dataset(object):
    """用途：
        将有标签源域和无标签目标域数据集配对，向一次 DA 迭代同时提供两个域的样本。

    构造参数：
        **cfg：完整模型配置中除 `type` 外的关键字参数。

    主要属性：
        source_dataset：构建有标签源域数据集；其样本包含 inputs 与带 gt_sem_seg 的 data_samples。
        target_dataset：构建目标域数据集；训练逻辑把它当作无标签输入并由 EMA teacher 生成伪标签。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(self,**cfg):
        """用途：
            cfg 必须包含 source_dataset 和 target_dataset 两个嵌套数据集配置。

        参数：
            **cfg：完整模型配置中除 `type` 外的关键字参数。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 构建有标签源域数据集；其样本包含 inputs 与带 gt_sem_seg 的 data_samples。
            - 构建目标域数据集；训练逻辑把它当作无标签输入并由 EMA teacher 生成伪标签。
        """
        self.source_dataset = DATASETS.build(cfg['source_dataset'])

        self.target_dataset = DATASETS.build(cfg['target_dataset'])


    def __getitem__(self,idx):
        """用途：
            DataLoader 每次取样时调用；返回的嵌套字典由 DACS_encoder_decoder.train_step 解包。

        参数：
            idx：当前元素、Block 或样本的索引。

        返回：
            包含 `source_data` 与 `target_data` 的配对样本字典。

        主要流程：
            - 取模让较短源域数据集循环使用，避免两域样本数不一致时越界。
            - 目标域同样独立取模，两域只是按当前位置配对，不表示语义上一一对应。
            - 保留两套完整 MMSeg 样本，等待各自执行 data_preprocessor。
            - 返回 {'source_data': ..., 'target_data': ...}。
        """
        source_data = self.source_dataset[idx % len(self.source_dataset)]

        target_data = self.target_dataset[idx % len(self.target_dataset)]

        data = {
            'source_data': source_data,
            'target_data': target_data
        }

        return data


    def __len__(self):
        """用途：
            令一个“逻辑 epoch”覆盖较长的数据域；InfiniteSampler 下主要用于建立采样器长度。

        参数：
            无调用方需要提供的显式参数。

        返回：
            包装数据集的有效长度，取源域和目标域长度的较大值。
        """
        return max(len(self.source_dataset),len(self.target_dataset))
