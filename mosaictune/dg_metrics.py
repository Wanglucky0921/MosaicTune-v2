# 文件功能：实现按数据域分别统计 IoU，并计算多域宏平均结果的 DG 评测器。
# 主要用途：在拼接多个目标域数据集测试时输出各域 mIoU 以及 `mean_mIoU` 等汇总指标。
# 使用方式：导入扩展包后，在 evaluator 配置中设置 `type='DGIoUMetric'`、`dataset_keys` 和 `mean_used_keys`。

import os.path as osp

from typing import Dict, Sequence


import numpy as np
from mmengine.logging import MMLogger, print_log
from PIL import Image


from mmseg.registry import METRICS

from mmseg.evaluation.metrics.iou_metric import IoUMetric

from collections import defaultdict


@METRICS.register_module()
class DGIoUMetric(IoUMetric):
    """用途：
        按样本路径区分测试域，分别统计 IoU，并计算多个目标域的宏平均指标。

    构造参数：
        dataset_keys：用于从样本路径识别不同测试域的关键字列表。 默认值：`[]`。
        mean_used_keys：计算跨域宏平均指标时纳入统计的域关键字。 默认值：`[]`。
        **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

    主要属性：
        dataset_keys：dataset_keys 中的字符串会与 seg_map_path 做包含关系匹配。
        mean_used_keys：计算跨域宏平均时实际采用的域关键字列表。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(self, dataset_keys=[], mean_used_keys=[], **kwargs):
        """用途：
            保存域名匹配关键字，并指定哪些域参与跨域均值计算。

        参数：
            dataset_keys：用于从样本路径识别不同测试域的关键字列表。 默认值：`[]`。
            mean_used_keys：计算跨域宏平均指标时纳入统计的域关键字。 默认值：`[]`。
            **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 先初始化 IoUMetric 的 ignore_index、format_only 和输出目录等状态。
            - dataset_keys 中的字符串会与 seg_map_path 做包含关系匹配。
            - 显式给定时，仅对指定域求 mean_* 指标。
            - 未给定时，默认让全部已声明测试域参与均值。
        """
        super().__init__(**kwargs)

        self.dataset_keys = dataset_keys

        if mean_used_keys:
            self.mean_used_keys = mean_used_keys

        else:
            self.mean_used_keys = dataset_keys


    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """用途：
            将一个批次的预测转换为“域名 + 四个混淆统计量”并累积到 results。

        参数：
            data_batch：评测循环传入的原始批数据；本实现按 BaseMetric 接口接收但不直接使用。 类型提示：`dict`。
            data_samples：模型输出的分割样本序列，包含预测、真值和图像路径。 类型提示：`Sequence[dict]`。

        返回：
            无显式返回值（Python 返回 `None`）；结果通过对象状态或传入容器体现。

        主要流程：
            - 类别总数来自 Runner 注入的 dataset_meta。
            - 批内逐样本统计，避免提前把不同测试域的像素混在一起。
            - 去掉单通道维，得到形状为 H×W 的预测类别索引图。
            - 非纯导出模式下才读取真值并计算交集、并集、预测面积和真值面积。
            - 使用原图主文件名，保证预测与输入可一一对应。
            - 生成绝对输出路径，后端保存位置不受当前工作目录影响。
            - PIL 保存前把张量搬到 CPU 并转换为 NumPy 数组。
            - 恢复 ADE20K 等数据集原始从 1 开始的类别编号。

        原有说明（保留）：
            Process one batch of data and data_samples.

            The processed results should be stored in ``self.results``, which will
            be used to compute the metrics when all batches have been processed.

            Args:
                data_batch (dict): A batch of data from the dataloader.
                data_samples (Sequence[dict]): A batch of outputs from the model.
        """

        num_classes = len(self.dataset_meta["classes"])

        for data_sample in data_samples:

            pred_label = data_sample["pred_sem_seg"]["data"].squeeze()
            # format_only always for test dataset without ground truth

            if not self.format_only:

                label = data_sample["gt_sem_seg"]["data"].squeeze().to(pred_label)

                res1, res2, res3, res4 = self.intersect_and_union(
                    pred_label, label, num_classes, self.ignore_index
                )

                dataset_key = "unknown"

                for key in self.dataset_keys:

                    if key in data_samples[0]["seg_map_path"]:
                        dataset_key = key
                        break

                self.results.append([dataset_key, res1, res2, res3, res4])
            # format_result

            if self.output_dir is not None:

                basename = osp.splitext(osp.basename(data_sample["img_path"]))[0]

                png_filename = osp.abspath(osp.join(self.output_dir, f"{basename}.png"))

                output_mask = pred_label.cpu().numpy()
                # The index range of official ADE20k dataset is from 0 to 150.
                # But the index range of output is from 0 to 149.
                # That is because we set reduce_zero_label=True.
                if data_sample.get("reduce_zero_label", False):

                    output_mask = output_mask + 1

                output = Image.fromarray(output_mask.astype(np.uint8))

                output.save(png_filename)


    def compute_metrics(self, results: list) -> Dict[str, float]:
        """用途：
            按数据域分别调用 IoUMetric，再计算配置所选测试域的宏平均结果。

        参数：
            results：由 `process` 累积的逐样本评测结果列表。 类型提示：`list`。

        返回：
            包含各域指标和跨域平均指标的有序字典。

        主要流程：
            - key 为域名，value 为该域每个样本的四组统计量。
            - 最终返回给 Runner 的扁平化指标字典。
            - 先恢复 process 阶段编码的按域分组结构。
            - 同名指标跨域收集，用于生成 mean_mIoU 等宏平均值。
            - 对每个目标域独立计算完整的 IoU/Dice/Fscore 指标。
            - 复用当前 Runner 的日志实例，保持分布式日志行为一致。
            - 父类接收该域的混淆统计量并执行标准指标公式。
            - 返回值会由测试 Loop 汇总并写入日志/可视化后端。

        原有说明（保留）：
            Compute the metrics from processed results.

            Args:
                results (list): The processed results of each batch.

            Returns:
                Dict[str, float]: The computed metrics. The keys are the names of
                    the metrics, and the values are corresponding results. The key
                    mainly includes aAcc, mIoU, mAcc, mDice, mFscore, mPrecision,
                    mRecall.
        """

        dataset_results = defaultdict(list)

        metrics = {}

        for result in results:
            dataset_results[result[0]].append(result[1:])

        metrics_type2mean = defaultdict(list)

        for key, key_result in dataset_results.items():

            logger: MMLogger = MMLogger.get_current_instance()
            print_log(f"----------metrics for {key}------------", logger)

            key_metrics = super().compute_metrics(key_result)
            print_log(f"number of samples for {key}: {len(key_result)}")

            for k, v in key_metrics.items():
                metrics[f"{key}_{k}"] = v
                if key in self.mean_used_keys:
                    metrics_type2mean[k].append(v)

        for k, v in metrics_type2mean.items():
            metrics[f"mean_{k}"] = sum(v) / len(v)

        return metrics
