# 文件功能：实现能够把当前迭代号传给模型 train_step 的自定义 IterBasedTrainLoop。
# 主要用途：驱动 DA 训练、验证和 Hook 生命周期，并让 DACS 在指定迭代后开启伪标签混合。
# 使用方式：在 DA 配置中设置 `train_cfg=dict(type='my_iter_loop', max_iters=..., val_interval=...)`。

from mmengine.runner.loops import IterBasedTrainLoop,_InfiniteDataloaderIterator,calc_dynamic_intervals

from mmengine.registry import LOOPS

from torch.utils.data import DataLoader

from typing import Dict, List, Optional, Sequence, Tuple, Union

from mmengine.logging import HistoryBuffer, print_log

import logging


@LOOPS.register_module()

class my_iter_loop(IterBasedTrainLoop):
    """用途：
        在 MMEngine 按迭代训练循环基础上向 DA 模型额外传递当前迭代号。

    构造参数：
        runner：拥有模型、循环、Hook、优化器和日志器的 MMEngine Runner。
        dataloader：DataLoader 对象或用于构建 DataLoader 的配置字典。 类型提示：`Union[DataLoader, Dict]`。
        max_iters：训练循环允许执行的最大迭代数。 类型提示：`int`。
        val_begin：允许开始验证的迭代编号。 类型提示：`int`。 默认值：`1`。
        val_interval：相邻两次验证之间的迭代间隔。 类型提示：`int`。 默认值：`1000`。
        val_before_train：是否在第一次训练迭代前先执行验证。 默认值：`False`。
        dynamic_intervals：训练过程中动态调整验证间隔的配置。 类型提示：`Optional[List[Tuple[int, int]]]`。 默认值：`None`。

    主要属性：
        val_before_train：可选地在任何参数更新前先跑一次验证。
        _iter：所有 Hook 完成后递增迭代号；因此传给模型的是本次迭代开始时的编号。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(
                self,
                runner,
                dataloader: Union[DataLoader, Dict],
                max_iters: int,
                val_begin: int = 1,
                val_interval: int = 1000,
                val_before_train = False,
                dynamic_intervals: Optional[List[Tuple[int, int]]] = None) -> None:
            """用途：
                保存 Runner、DataLoader、最大迭代数与验证调度参数。

            参数：
                runner：拥有模型、循环、Hook、优化器和日志器的 MMEngine Runner。
                dataloader：DataLoader 对象或用于构建 DataLoader 的配置字典。 类型提示：`Union[DataLoader, Dict]`。
                max_iters：训练循环允许执行的最大迭代数。 类型提示：`int`。
                val_begin：允许开始验证的迭代编号。 类型提示：`int`。 默认值：`1`。
                val_interval：相邻两次验证之间的迭代间隔。 类型提示：`int`。 默认值：`1000`。
                val_before_train：是否在第一次训练迭代前先执行验证。 默认值：`False`。
                dynamic_intervals：训练过程中动态调整验证间隔的配置。 类型提示：`Optional[List[Tuple[int, int]]]`。 默认值：`None`。

            返回：
                无显式返回值；完成当前对象的初始化。

            主要流程：
                - 父类创建无限 dataloader iterator、迭代计数器和动态验证间隔状态。
                - 可选地在任何参数更新前先跑一次验证。
            """
            super().__init__(runner, dataloader,max_iters,val_begin,val_interval,dynamic_intervals)

            self.val_before_train = val_before_train

    def run(self) -> None:
            """用途：
                驱动 Hook、取 batch、调用 run_iter，并按间隔进入验证循环。

            参数：
                无调用方需要提供的显式参数。

            返回：
                函数计算结果，类型提示为 `None`。

            主要流程：
                - 通知 Hook 整个训练阶段开始，例如初始化日志与计时状态。
                - IterBasedTrainLoop 把全部迭代视为一个逻辑 epoch。
                - 根据配置决定是否先验证未训练/恢复后的模型。
                - 恢复训练时，Runner 已恢复 self._iter，但 dataloader 迭代器仍从头开始。
                - 丢弃已训练数量的 batch，使采样位置与 checkpoint 中的迭代号对齐。
                - 执行一次前向、反向传播和参数更新。
                - 根据 dynamic_intervals 更新当前验证频率。
                - MMEngine 约定返回训练后的模型，便于上层调用者继续使用。

            原有说明（保留）：
                Launch training.
            """

            self.runner.call_hook('before_train')
            # In iteration-based training loop, we treat the whole training process
            # as a big epoch and execute the corresponding hook.

            self.runner.call_hook('before_train_epoch')

            if self.val_before_train:
                self.runner.val_loop.run()

            if self._iter > 0:
                print_log(
                    f'Advance dataloader {self._iter} steps to skip data '
                    'that has already been trained',
                    logger='current',
                    level=logging.WARNING)

                for _ in range(self._iter):
                    next(self.dataloader_iterator)

            while self._iter < self._max_iters and not self.stop_training:

                self.runner.model.train()

                data_batch = next(self.dataloader_iterator)

                self.run_iter(data_batch)

                self._decide_current_val_interval()

                if (self.runner.val_loop is not None
                        and self._iter >= self.val_begin
                        and (self._iter % self.val_interval == 0
                            or self._iter == self._max_iters)):
                    self.runner.val_loop.run()

            self.runner.call_hook('after_train_epoch')
            self.runner.call_hook('after_train')

            return self.runner.model


    def run_iter(self, data_batch: Sequence[dict]) -> None:
        """用途：
            关键职责是把 iter=self._iter 传给 DACS_encoder_decoder.train_step。

        参数：
            data_batch：训练循环从 DataLoader 取得的一个批次。 类型提示：`Sequence[dict]`。

        返回：
            无显式返回值（Python 返回 `None`）；结果通过对象状态或传入容器体现。

        主要流程：
            - 让计时、日志等 Hook 在模型计算前观察当前 batch。
            - 分布式包装模型时取出真实 module，因为自定义 train_step 需要额外 iter 参数。
            - data_batch 结构为 source_data/target_data；iter 控制 DACS 在 4000 次后启用伪标签。
            - 将 loss 日志字典交给 LoggerHook，并完成本次迭代的计时。
            - 所有 Hook 完成后递增迭代号；因此传给模型的是本次迭代开始时的编号。

        原有说明（保留）：
            Iterate one mini-batch.
            Args:
                data_batch (Sequence[dict]): Batch of data from dataloader.
        """

        self.runner.call_hook(
            'before_train_iter', batch_idx=self._iter, data_batch=data_batch)


        if hasattr(self.runner.model, 'module'):
            model = self.runner.model.module
        else:
            model = self.runner.model

        # Enable gradient accumulation mode and avoid unnecessary gradient
        # synchronization during gradient accumulation process.
        # outputs should be a dict of loss.

        # DACS implements its own train_step and therefore does not inherit
        # BaseModel's automatic optim_context.  Enter it here so AMP wrappers
        # actually autocast the source, teacher and ClassMix forwards.
        with self.runner.optim_wrapper.optim_context(model):
            outputs = model.train_step(
                data_batch,
                optim_wrapper=self.runner.optim_wrapper,
                iter=self._iter,
            )

        self.runner.call_hook(
            'after_train_iter',
            batch_idx=self._iter,
            data_batch=data_batch,
            outputs=outputs)

        self._iter += 1
