# 文件功能：扩展 MMEngine Runner 的测试和 checkpoint 保存流程。
# 主要用途：测试时先初始化再恢复权重；训练保存时依据 backbone.save_key 过滤冻结主干和 EMA 参数。
# 使用方式：配置顶层设置 `runner_type='custom_runner'`，其余生命周期由 `tools/train.py`、`tools/test.py` 自动调用。

from mmengine.runner import Runner

from mmengine.registry import RUNNERS

from typing import Optional, List

from mmengine.model import is_model_wrapper

from mmengine.fileio import FileClient, join_path
import warnings

import mmengine
import time
from mmengine.utils import apply_to, get_git_hash

from mmengine.runner.checkpoint import save_checkpoint, weights_to_cpu

from mmengine.optim import OptimWrapper


@RUNNERS.register_module()
class custom_runner(Runner):
    """用途：
        扩展 MMEngine Runner 的测试恢复顺序和轻量 PEFT checkpoint 保存逻辑。

    构造参数：
        无本类新增的显式构造参数；其余初始化行为由父类提供。

    主要属性：
        _test_loop：将配置字典或已有 Loop 实例统一解析成可执行测试循环。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def test(self) -> dict:
        """用途：
            测试入口特意在加载 checkpoint 前调用 init_weights，以配合自定义骨干初始化。

        参数：
            无调用方需要提供的显式参数。

        返回：
            函数计算结果，类型提示为 `dict`。

        主要流程：
            - 没有 test_dataloader/test_cfg/test_evaluator 时不能启动测试。
            - 将配置字典或已有 Loop 实例统一解析成可执行测试循环。
            - 先触发全局 before_run Hook，保持与 MMEngine 生命周期一致。
            - 建立模型参数结构并执行骨干/头部自己的初始化逻辑。
            - 再加载或恢复权重，使 checkpoint 覆盖随机/预训练初始化值。
            - test_loop.run 依次完成推理、evaluator.process 与指标汇总。
            - 通知日志、可视化等 Hook 测试生命周期已经结束。
            - 把测试指标字典返回给 tools/test.py 等上层调用者。

        原有说明（保留）：
            Launch test.

            Returns:
                dict: A dict of metrics on testing set.
        """

        if self._test_loop is None:
            raise RuntimeError(
                '`self._test_loop` should not be None when calling test '
                'method. Please provide `test_dataloader`, `test_cfg` and '
                '`test_evaluator` arguments when initializing runner.')


        self._test_loop = self.build_test_loop(self._test_loop)  # type: ignore


        self.call_hook('before_run')

        self.model.init_weights()

        # make sure checkpoint-related hooks are triggered after `before_run`

        self.load_or_resume()


        metrics = self.test_loop.run()  # type: ignore

        self.call_hook('after_run')

        return metrics


    def save_checkpoint(
        self,
        out_dir: str,
        filename: str,
        file_client_args: Optional[dict] = None,
        save_optimizer: bool = True,
        save_param_scheduler: bool = True,
        meta: Optional[dict] = None,
        by_epoch: bool = True,
        backend_args: Optional[dict] = None,
    ):
        """用途：
            保存经过 save_key 过滤的参数高效微调 checkpoint。

        参数：
            out_dir：可视化或预测结果的输出目录。 类型提示：`str`。
            filename：保存 checkpoint 的文件名。 类型提示：`str`。
            file_client_args：旧版文件客户端配置，保留用于兼容 MMEngine。 类型提示：`Optional[dict]`。 默认值：`None`。
            save_optimizer：是否把 optimizer 状态写入 checkpoint。 类型提示：`bool`。 默认值：`True`。
            save_param_scheduler：是否把参数调度器状态写入 checkpoint。 类型提示：`bool`。 默认值：`True`。
            meta：checkpoint 元信息字典。 类型提示：`Optional[dict]`。 默认值：`None`。
            by_epoch：是否以 epoch 而不是 iteration 表示训练进度。 类型提示：`bool`。 默认值：`True`。
            backend_args：文件读写后端配置，用于本地或远程存储访问。 类型提示：`Optional[dict]`。 默认值：`None`。

        返回：
            无显式返回值（Python 返回 `None`）；结果通过对象状态或传入容器体现。

        主要流程：
            - 未传元数据时创建新字典，避免后续 update 操作失败。
            - 按迭代保存时，当前迭代完成后应记录 iter + 1。
            - 根据输出 URI 推断文件后端并拼接最终路径。
            - 保存权重前解开分布式或其他 ModelWrapper。
            - 先构造完整 checkpoint；随后只对 state_dict 做 PEFT 参数筛选。
            - 需要可恢复训练时同时保存优化器及其梯度缩放等包装状态。
            - 用户要求保存但未配置调度器时，记录警告并跳过此部分。
            - 按优化器名称保存它对应的多个 scheduler 状态。

        原有说明（保留）：
            Save checkpoints.

            ``CheckpointHook`` invokes this method to save checkpoints
            periodically.

            Args:
                out_dir (str): The directory that checkpoints are saved.
                filename (str): The checkpoint filename.
                file_client_args (dict, optional): Arguments to instantiate a
                    FileClient. See :class:`mmengine.fileio.FileClient` for
                    details. Defaults to None. It will be deprecated in future.
                    Please use `backend_args` instead.
                save_optimizer (bool): Whether to save the optimizer to
                    the checkpoint. Defaults to True.
                save_param_scheduler (bool): Whether to save the param_scheduler
                    to the checkpoint. Defaults to True.
                meta (dict, optional): The meta information to be saved in the
                    checkpoint. Defaults to None.
                by_epoch (bool): Decide the number of epoch or iteration saved in
                    checkpoint. Defaults to True.
                backend_args (dict, optional): Arguments to instantiate the
                    prefix of uri corresponding backend. Defaults to None.
                    New in v0.2.0.
        """

        if meta is None:
            meta = {}

        elif not isinstance(meta, dict):
            raise TypeError(
                f'meta should be a dict or None, but got {type(meta)}')


        if by_epoch:
            # self.epoch increments 1 after
            # `self.call_hook('after_train_epoch)` but `save_checkpoint` is
            # called by `after_train_epoch`` method of `CheckpointHook` so
            # `epoch` should be `self.epoch + 1`
            meta.setdefault('epoch', self.epoch + 1)
            meta.setdefault('iter', self.iter)

        else:
            meta.setdefault('epoch', self.epoch)
            meta.setdefault('iter', self.iter + 1)


        if file_client_args is not None:
            warnings.warn(
                '"file_client_args" will be deprecated in future. '
                'Please use "backend_args" instead', DeprecationWarning)
            if backend_args is not None:
                raise ValueError(
                    '"file_client_args" and "backend_args" cannot be set at '
                    'the same time.')


            file_client = FileClient.infer_client(file_client_args, out_dir)
            filepath = file_client.join_path(out_dir, filename)

        else:
            filepath = join_path(  # type: ignore
                out_dir, filename, backend_args=backend_args)


        meta.update(
            cfg=self.cfg.pretty_text,
            seed=self.seed,
            experiment_name=self.experiment_name,
            time=time.strftime('%Y%m%d_%H%M%S', time.localtime()),
            mmengine_version=mmengine.__version__ + get_git_hash())


        if hasattr(self.train_dataloader.dataset, 'metainfo'):
            meta.update(dataset_meta=self.train_dataloader.dataset.metainfo)


        if is_model_wrapper(self.model):
            model = self.model.module
        else:
            model = self.model


        checkpoint = {
            'meta':
            meta,
            'state_dict':
            weights_to_cpu(model.state_dict()),
            'message_hub':
            apply_to(self.message_hub.state_dict(),
                     lambda x: hasattr(x, 'cpu'), lambda x: x.cpu()),
        }

        state_dict = checkpoint['state_dict']
        save_ema = bool(getattr(model, 'save_ema_in_checkpoint', False))

        def keep_peft_tensor(name):
            if name.startswith('ema_model.') and not save_ema:
                return False
            if isinstance(model.backbone.save_key, List):
                return (
                    any(key in name for key in model.backbone.save_key)
                    or 'decode_head' in name
                )
            return model.backbone.save_key in name or 'decode_head' in name

        state_dict = {
            key: value for key, value in state_dict.items()
            if keep_peft_tensor(key)
        }

        checkpoint['state_dict'] = state_dict
        # save optimizer state dict to checkpoint

        if save_optimizer:
            if isinstance(self.optim_wrapper, OptimWrapper):
                checkpoint['optimizer'] = apply_to(
                    self.optim_wrapper.state_dict(),
                    lambda x: hasattr(x, 'cpu'), lambda x: x.cpu())
            else:
                raise TypeError(
                    'self.optim_wrapper should be an `OptimWrapper` '
                    'or `OptimWrapperDict` instance, but got '
                    f'{self.optim_wrapper}')

        # save param scheduler state dict

        if save_param_scheduler and self.param_schedulers is None:
            self.logger.warning(
                '`save_param_scheduler` is True but `self.param_schedulers` '
                'is None, so skip saving parameter schedulers')
            save_param_scheduler = False

        if save_param_scheduler:
            if isinstance(self.param_schedulers, dict):
                checkpoint['param_schedulers'] = dict()

                for name, schedulers in self.param_schedulers.items():
                    checkpoint['param_schedulers'][name] = []
                    for scheduler in schedulers:
                        state_dict = scheduler.state_dict()
                        checkpoint['param_schedulers'][name].append(state_dict)

            else:
                checkpoint['param_schedulers'] = []
                for scheduler in self.param_schedulers:  # type: ignore
                    state_dict = scheduler.state_dict()  # type: ignore
                    checkpoint['param_schedulers'].append(state_dict)


        self.call_hook('before_save_checkpoint', checkpoint=checkpoint)

        save_checkpoint(
            checkpoint,
            filepath,
            file_client_args=file_client_args,
            backend_args=backend_args)
