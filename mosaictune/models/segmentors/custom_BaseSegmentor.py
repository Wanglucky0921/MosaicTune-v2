# 文件功能：扩展 MMSeg BaseSegmentor，使当前训练迭代号能够贯穿 train_step、forward 和 loss。
# 主要用途：为 DACS 分阶段训练提供迭代上下文，同时保留 loss、predict、tensor 三种标准前向模式。
# 使用方式：作为自定义分割器的基类继承；本工程由 `DACS_encoder_decoder` 使用，不需要在配置中直接实例化。

from typing import Dict,Union

import torch

from mmengine.optim import OptimWrapper

from mmseg.models.segmentors.base import BaseSegmentor

from torch import Tensor

from mmseg.utils import OptSampleList,ForwardResults


class custom_BaseSegmentor(BaseSegmentor):
    """用途：
        扩展 MMSeg BaseSegmentor，在标准前向和训练接口中透传当前迭代号。

    构造参数：
        无本类新增的显式构造参数；其余初始化行为由父类提供。

    主要属性：
        本类不新增持久属性，主要复用父类状态。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def _run_forward(self, data: Union[dict, tuple, list],
                     mode: str,iter = None) -> Union[Dict[str, torch.Tensor], list]:
        """用途：
            根据 batch 容器类型解包参数并转发到 forward(mode, iter)。

        参数：
            data：一个批次的数据；具体结构由数据预处理器和调用模式决定。 类型提示：`Union[dict, tuple, list]`。
            mode：运行模式；常见值为 `loss`、`predict`、`tensor` 或训练/评估布尔状态。 类型提示：`str`。
            iter：当前训练迭代编号，用于 DACS 和 EMA 的分阶段逻辑。 默认值：`None`。

        返回：
            函数计算结果，类型提示为 `Union[Dict[str, torch.Tensor], list]`。

        主要流程：
            - MMSeg 标准预处理结果是 {'inputs': ..., 'data_samples': ...} 字典。
            - **data 展开后进入 forward(inputs, data_samples, mode, iter)。
            - 兼容自定义预处理器返回位置参数序列。
            - 其他容器无法可靠映射到模型签名，立即报错。
            - loss 模式返回损失字典；predict/tensor 模式返回相应结果。

        原有说明（保留）：
            Unpacks data for :meth:`forward`

            Args:
                data (dict or tuple or list): Data sampled from dataset.
                mode (str): Mode of forward.

            Returns:
                dict or list: Results of training or testing mode.
        """

        if isinstance(data, dict):

            results = self(**data, mode=mode,iter = iter)

        elif isinstance(data, (list, tuple)):
            results = self(*data, mode=mode,iter = iter)

        else:
            raise TypeError('Output of `data_preprocessor` should be '
                            f'list, tuple or dict, but got {type(data)}')

        return results

    def train_step(self, data: Union[dict, tuple, list],
                   optim_wrapper: OptimWrapper,iter = None) -> Dict[str, torch.Tensor]:
        # Enable automatic mixed precision training context.
        """用途：
            通用单步训练：预处理、loss 前向、解析损失并调用 OptimWrapper。

        参数：
            data：一个批次的数据；具体结构由数据预处理器和调用模式决定。 类型提示：`Union[dict, tuple, list]`。
            optim_wrapper：MMEngine 优化器包装器，负责上下文、反向传播和参数更新。 类型提示：`OptimWrapper`。
            iter：当前训练迭代编号，用于 DACS 和 EMA 的分阶段逻辑。 默认值：`None`。

        返回：
            函数计算结果，类型提示为 `Dict[str, torch.Tensor]`。

        主要流程：
            - OptimWrapper 决定是否启用 AMP，以及分布式梯度累积所需上下文。
            - 标准化/批处理原始数据；DACS_encoder_decoder 会覆盖此方法以分别处理两域数据。
            - mode='loss' 进入子类 loss()，同时传递当前迭代号。
            - 把多个 loss 项汇总为用于反向的标量，并产生 LoggerHook 使用的数值字典。
            - 触发反向、可选梯度裁剪、优化器 step 与清零梯度。
            - Runner 将该字典交给日志处理器。
        """
        with optim_wrapper.optim_context(self):

            data = self.data_preprocessor(data, True)

            losses = self._run_forward(data, mode='loss',iter = iter)  # type: ignore

        parsed_losses, log_vars = self.parse_losses(losses)  # type: ignore

        optim_wrapper.update_params(parsed_losses)

        return log_vars

    def forward(self,
                inputs: Tensor,
                data_samples: OptSampleList = None,
                mode: str = 'tensor',iter = None) -> ForwardResults:
        """用途：
            MMSeg 三模式统一入口：loss 用于训练、predict 用于测试、tensor 用于裸前向。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`Tensor`。
            data_samples：批内分割样本列表；训练时通常包含真值，推理时包含元信息。 类型提示：`OptSampleList`。 默认值：`None`。
            mode：运行模式；常见值为 `loss`、`predict`、`tensor` 或训练/评估布尔状态。 类型提示：`str`。 默认值：`'tensor'`。
            iter：当前训练迭代编号，用于 DACS 和 EMA 的分阶段逻辑。 默认值：`None`。

        返回：
            当前模块完成前向计算后的张量、特征字典或预测结果。

        主要流程：
            - 训练路径，返回命名 loss 字典。
            - 验证/测试路径，返回带 pred_sem_seg 的 SegDataSample。
            - 不计算 loss/后处理的张量路径，常用于调试和导出。
            - 避免无声接受拼写错误或未实现模式。
        """
        if mode == 'loss':
            return self.loss(inputs, data_samples,iter = iter)

        elif mode == 'predict':
            return self.predict(inputs, data_samples)

        elif mode == 'tensor':
            return self._forward(inputs, data_samples)

        else:
            raise RuntimeError(f'Invalid mode "{mode}". '
                               'Only supports loss, predict and tensor mode')
