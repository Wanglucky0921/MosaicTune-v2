# 文件功能：实现基于 DACS 的无监督领域适应分割器，包括学生模型、EMA 教师、伪标签和 ClassMix。
# 主要用途：在有标签源域与无标签目标域之间训练 MosaicTune-v2，并将源域监督损失与混合域损失联合优化。
# 使用方式：DA 配置设置 `model.type='DACS_encoder_decoder'`，并配合 `UDA_dataset`、`my_iter_loop` 和 MosaicTuneOptimWrapper。
'''
Domain Adaptation Network based on DACS
'''

from mmseg.registry import MODELS

import logging
from typing import List, Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.logging import print_log
from mmengine.optim import OptimWrapper

import numpy as np
from torch import Tensor

from ..backbones import DinoVisionTransformer
from mmseg.registry import MODELS

from mmseg.utils import (ConfigType, OptConfigType, OptMultiConfig,
                         OptSampleList, SampleList, add_prefix)

from .custom_BaseSegmentor import custom_BaseSegmentor

from typing import Iterable
import types


def detach_everything(everything):
    """用途：
        递归切断张量或张量容器的计算图，保留非容器对象原值。

    参数：
        everything：需要递归分离计算图的张量或嵌套容器。

    返回：
        与输入结构一致、但其中张量已经从计算图分离的新结构。

    主要流程：
        - Tensor 直接 detach，禁止梯度回传到其生成路径。
        - 可迭代对象逐项递归处理，并统一返回 list。
    """
    if isinstance(everything, Tensor):
        return everything.detach()

    elif isinstance(everything, Iterable):
        return [detach_everything(x) for x in everything]
    else:
        return everything


def safe_train_method(self, mode=True):
    """用途：
        绑定到 EMA 骨干的训练模式保护函数。

    参数：
        mode：调用方请求的训练模式布尔值；本函数会忽略真值并强制使用评估模式。 默认值：`True`。

    返回：
        无显式返回值；副作用是强制 EMA 骨干保持评估模式。

    主要流程：
        - 强制 EMA 骨干保持 eval，避免学生 model.train() 改变教师随机层状态。
    """
    super(DinoVisionTransformer, self).train(False)


@MODELS.register_module()
class DACS_encoder_decoder(custom_BaseSegmentor):
    """用途：
        组合 MosaicTune-v2 学生、EMA 教师、伪标签与 ClassMix 的无监督领域适应分割器。

    构造参数：
        **cfg：完整模型配置中除 `type` 外的关键字参数。

    主要属性：
        backbone：学生骨干是 MosaicTuneV2DinoVisionTransformer。
        neck：连接骨干多尺度特征与解码头的可选 neck 子模块。
        train_cfg：保存分割头训练和推理策略。
        test_cfg：当前对象保存的 `test_cfg` 配置。
        ema_model：EMA 教师具有独立 backbone/decode_head 参数，不共享学生张量。
        auxiliary_head：一个辅助分割头或由多个辅助头组成的 ModuleList。
        decode_head：decode_head 决定损失、类别数和输出通道数。
        align_corners：插值恢复空间尺寸时是否对齐角点，取值继承自主解码头。
        num_classes：当前分割任务的类别数量。
        out_channels：解码头输出 logits 的通道数量。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。
    """
    def __init__(self,**cfg):
        """用途：
            从同一配置组装学生网络，并复制出冻结的标准 EncoderDecoder 教师。

        参数：
            **cfg：完整模型配置中除 `type` 外的关键字参数。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - BaseSegmentor 只接收预处理器及初始化配置。
            - 学生骨干是 MosaicTuneV2DinoVisionTransformer。
            - 配置存在 neck 时才构建多尺度颈部。
            - 构建主分割头和可选辅助头。
            - 保存分割头训练和推理策略。
            - 浅复制当前配置并把模型类型改成 MMSeg 标准 EncoderDecoder。
            - EMA 教师具有独立 backbone/decode_head 参数，不共享学生张量。
            - 教师全部参数关闭梯度，只由 update_ema 移动平均更新。
        """
        # DACS 原实现把 4000 写死为伪标签阶段起点。大批量训练按“见过的
        # 样本数”缩短总迭代时，需要同比缩放这一边界，否则源域预热会占据
        # 过多训练预算。默认值仍为 4000，因而既有配置与 checkpoint 行为不变。
        cfg = cfg.copy()
        self.pseudo_label_start_iter = int(
            cfg.pop('pseudo_label_start_iter', 4000)
        )
        if self.pseudo_label_start_iter < 0:
            raise ValueError('pseudo_label_start_iter must be non-negative')
        # A ``load_from`` continuation restores the student weights but the
        # project's compact PEFT checkpoints intentionally omit the frozen EMA
        # teacher.  These opt-in controls preserve the original global DACS
        # schedule and synchronize the teacher from the restored student on
        # the first step.  Defaults keep fresh-training behavior unchanged.
        self.continuation_iter_offset = int(
            cfg.pop('continuation_iter_offset', 0)
        )
        if self.continuation_iter_offset < 0:
            raise ValueError('continuation_iter_offset must be non-negative')
        self.initialize_ema_from_student = bool(
            cfg.pop('initialize_ema_from_student', False)
        )
        self._ema_initialized_from_student = False
        super().__init__(
            data_preprocessor=cfg.get('data_preprocessor',None),
            init_cfg=cfg.get('init_cfg',None)
        )


        self.backbone = MODELS.build(cfg['backbone'])

        if cfg.get('neck',None) is not None:
            self.neck = MODELS.build(cfg['neck'])

        self._init_decode_head(cfg.get('decode_head',None))
        self._init_auxiliary_head(cfg.get('auxiliary_head',None))


        self.train_cfg = cfg.get('train_cfg',None)
        self.test_cfg = cfg.get('test_cfg',None)

        '''
        init ema teacher model
        '''

        ema_cfg = cfg.copy()
        ema_cfg['type'] = 'EncoderDecoder'

        self.ema_model = MODELS.build(ema_cfg)

        ema_model_backbone = self.ema_model.backbone
        ema_model_backbone.train = types.MethodType(safe_train_method, ema_model_backbone)

        for name,param in self.ema_model.named_parameters():
            param.requires_grad = False

    @torch.no_grad()
    def _initialize_continuation_teacher(self) -> None:
        """Copy a loaded continuation student into the omitted EMA teacher."""
        self.ema_model.backbone.load_state_dict(self.backbone.state_dict())
        self.ema_model.decode_head.load_state_dict(self.decode_head.state_dict())
        if hasattr(self, 'neck') and hasattr(self.ema_model, 'neck'):
            self.ema_model.neck.load_state_dict(self.neck.state_dict())
        self._ema_initialized_from_student = True

    def _init_auxiliary_head(self, auxiliary_head: ConfigType) -> None:
        """用途：
            构建一个或多个 MMSeg auxiliary head。

        参数：
            auxiliary_head：辅助分割头配置；可以是单个配置、配置列表或空值。 类型提示：`ConfigType`。

        返回：
            无显式返回值（Python 返回 `None`）；结果通过对象状态或传入容器体现。

        主要流程：
            - 未配置时不创建属性，with_auxiliary_head 会判断其存在性。
            - 列表配置按顺序构建 ModuleList。
            - 单配置直接构建一个辅助头。

        原有说明（保留）：
            Initialize ``auxiliary_head``
        """

        if auxiliary_head is not None:

            if isinstance(auxiliary_head, list):
                self.auxiliary_head = nn.ModuleList()
                for head_cfg in auxiliary_head:
                    self.auxiliary_head.append(MODELS.build(head_cfg))

            else:
                self.auxiliary_head = MODELS.build(auxiliary_head)


    def _init_decode_head(self, decode_head: ConfigType) -> None:
        """用途：
            构建主解码头并同步分割器需要的输出属性。

        参数：
            decode_head：主分割解码头配置。 类型提示：`ConfigType`。

        返回：
            无显式返回值（Python 返回 `None`）；结果通过对象状态或传入容器体现。

        主要流程：
            - decode_head 决定损失、类别数和输出通道数。

        原有说明（保留）：
            Initialize ``decode_head``
        """

        self.decode_head = MODELS.build(decode_head)
        self.align_corners = self.decode_head.align_corners
        self.num_classes = self.decode_head.num_classes
        self.out_channels = self.decode_head.out_channels


    def train_step(self, data: Union[dict, tuple, list],
                   optim_wrapper: OptimWrapper,iter = None) -> Dict[str, torch.Tensor]:
        """用途：
            依次执行源域监督、教师伪标签、DACS 混合、反向更新和 EMA 更新。

        参数：
            data：一个批次的数据；具体结构由数据预处理器和调用模式决定。 类型提示：`Union[dict, tuple, list]`。
            optim_wrapper：MMEngine 优化器包装器，负责上下文、反向传播和参数更新。 类型提示：`OptimWrapper`。
            iter：当前训练迭代编号，用于 DACS 和 EMA 的分阶段逻辑。 默认值：`None`。

        返回：
            函数计算结果，类型提示为 `Dict[str, torch.Tensor]`。

        主要流程：
            - 聚合源域和混合域损失，最终一次性 parse/backward。
            - UDADataset 返回成对的 source_data/target_data。
            - L_src=L_seg(f(x_s),y_s)，始终存在的源域监督分割损失。
            - 教师推理不构建计算图，也不会累积梯度。
            - encode_decode 需要每张目标图像的元信息以恢复尺寸。
            - EMA 教师对无标签目标域图像输出每类 logits。
            - 使用 MosaicTuneOptimWrapper 更新学生网络。
            - 返回各损失标量供 Runner/Hook 记录。

        原有说明（保留）：
            Implements the default model training process including
            preprocessing, model forward propagation, loss calculation,
            optimization, and back-propagation.

            Args:
                data (dict or tuple or list): Data sampled from dataset.
                optim_wrapper (OptimWrapper): OptimWrapper instance
                    used to update model parameters.

            Returns:
                Dict[str, torch.Tensor]: A ``dict`` of tensor for logging.
        """

        local_iter = 0 if iter is None else int(iter)
        effective_iter = self.continuation_iter_offset + local_iter
        if (
            self.initialize_ema_from_student
            and not self._ema_initialized_from_student
        ):
            self._initialize_continuation_teacher()

        losses = dict()

        source_data = data['source_data']
        target_data = data['target_data']

        source_data = self.data_preprocessor(source_data, True)
        target_data = self.data_preprocessor(target_data, True)


        loss_source = self.loss(**source_data)
        losses.update(loss_source)
        #get pseudo label

        if effective_iter > self.pseudo_label_start_iter:

            with torch.no_grad():

                batch_img_metas = [
                    data_sample.metainfo for data_sample in target_data['data_samples']
                ]

                ema_seg_logits = self.ema_model.encode_decode(target_data['inputs'],batch_img_metas)

                ema_probability = ema_seg_logits.softmax(dim=1)

                _,ema_psudo_ann = torch.max(ema_probability,dim=1)
                # print(ema_psudo_ann)
            #dacs training

            Mixmask = self.generate_class_mask(src_ann=source_data['data_samples'])

            mix_data = self.mix_src_tgt(src_img=source_data['inputs'],src_ann=source_data['data_samples'],tgt_img=target_data['inputs'],tgt_pseudo_ann=ema_psudo_ann,mask=Mixmask)

            loss_mix = self.loss(**mix_data)


            for key in loss_mix:
                loss_mix[key] = 0.5*loss_mix[key]


            loss_mix = {f'mix_{key}': value for key, value in loss_mix.items()}

            losses.update(loss_mix)


        parsed_losses, log_vars = self.parse_losses(losses)  # type: ignore

        optim_wrapper.update_params(parsed_losses, model=self.backbone)

        self.update_ema(effective_iter)

        return log_vars


    def update_ema(self, iter):
        """用途：
            θ'_t←αθ'_t+(1-α)θ_t，分别更新骨干和解码头。

        参数：
            iter：当前训练迭代编号，用于 DACS 和 EMA 的分阶段逻辑。

        返回：
            无显式返回值（Python 返回 `None`）；结果通过对象状态或传入容器体现。

        主要流程：
            - 稳态 EMA 衰减上限为 0.99。
            - 缺失迭代号时按第 0 步处理。
            - 训练早期使用随迭代增大的衰减，避免零初始化偏差。
            - 按参数注册顺序对学生/教师骨干执行原地指数移动平均。
            - 解码头使用相同 EMA 规则；当前代码未更新 neck/auxiliary_head。
        """

        alpha_teacher = 0.99

        if iter is None:
            iter = 0

        alpha_teacher = min(1 - 1 / (iter + 1), alpha_teacher)

        for ema_param, param in zip(self.ema_model.backbone.parameters(), self.backbone.parameters()):
            ema_param.data = alpha_teacher * ema_param.data + (1 - alpha_teacher) * param.data

        for ema_param, param in zip(self.ema_model.decode_head.parameters(), self.decode_head.parameters()):
            ema_param.data = alpha_teacher * ema_param.data + (1 - alpha_teacher) * param.data


    def generate_class_mask_single(label, classes):
        """用途：
            历史同名单样本掩码实现；下方实例方法会在类定义时覆盖该对象。

        参数：
            label：分割标签张量或类别索引图。
            classes：参与掩码生成或可视化的类别编号/类别名称集合。

        返回：
            单张标签对应的二值 ClassMix 掩码。

        主要流程：
            - 广播比较标签图与所选类别，得到逐类别命中张量。
            - 沿类别维求和，任一所选类别命中即为 1。
        """
        label, classes = torch.broadcast_tensors(label.unsqueeze(0), classes.unsqueeze(1).unsqueeze(2))

        N = label.eq(classes).sum(0)
        return N #512,512

    def generate_class_mask(self,src_ann=None):
        """用途：
            为每张源域标签随机选择约一半出现类别，生成 ClassMix 掩码列表。

        参数：
            src_ann：源域语义分割标注或样本列表。 默认值：`None`。

        返回：
            批量 ClassMix 掩码张量。

        主要流程：
            - 选择源域标签中一半的类别。
            - 从 SegDataSample 提取并堆叠为 [B,H,W] 标签张量。
            - 批内逐样本独立抽取类别集合。
            - 只在该样本实际出现的类别中采样。
            - 在输入所在设备上无放回选择 ceil(n_cls/2) 个类别。
            - 把类别集合转换为与标签图同形的二值掩码。
        """
        gt_sem_seg = torch.stack([data_sample.gt_sem_seg.data for data_sample in src_ann]).squeeze(1)


        bs = gt_sem_seg.shape[0]
        mask = []
        for i in range(bs):

            classes = torch.unique(gt_sem_seg[i])
            n_cls = classes.shape[0]

            indices = np.random.choice(n_cls, (n_cls + 1) // 2, replace=False)
            class_choiced = classes[torch.as_tensor(indices, device=classes.device)]

            mask_i = self.generate_class_mask_single(gt_sem_seg[i],class_choiced)
            mask.append(mask_i)

        return mask

    def generate_class_mask_single(self,label, classes):
        """用途：
            实际生效的单样本 ClassMix 掩码函数。

        参数：
            label：分割标签张量或类别索引图。
            classes：参与掩码生成或可视化的类别编号/类别名称集合。

        返回：
            单张标签对应的二值 ClassMix 掩码。

        主要流程：
            - 通过广播构造 [K,H,W] 的类别比较结果。
            - 对 K 个所选类别求和得到 [H,W] 的 0/1 掩码。
        """
        label, classes = torch.broadcast_tensors(label.unsqueeze(0), classes.unsqueeze(1).unsqueeze(2))

        N = label.eq(classes).sum(0)
        return N #512,512

    def mix_src_tgt(self,src_img = None,src_ann = None,tgt_img = None,tgt_pseudo_ann = None,mask = None):
        """用途：
            根据 ClassMix 掩码融合源域真值区域和目标域伪标签区域。

        参数：
            src_img：源域图像批张量。 默认值：`None`。
            src_ann：源域语义分割标注或样本列表。 默认值：`None`。
            tgt_img：无标签目标域图像批张量。 默认值：`None`。
            tgt_pseudo_ann：EMA 教师为目标域生成的伪标签张量。 默认值：`None`。
            mask：遮罩张量；含义由调用位置决定，可为 patch mask、ClassMix mask 或可视化 mask。 默认值：`None`。

        返回：
            可直接传给分割损失接口的混合图像与混合标签字典。

        主要流程：
            - 掩码数即当前批大小。
            - 保留 SegDataSample 容器供混合标签回填。
            - 源标签堆叠为 [B,H,W] 以执行张量混合。
            - 预分配与源图/源标签同形的混合结果。
            - 每张样本使用自己的类别掩码完成像素级线性组合。
            - 组织为 loss() 与 SegDataPreProcessor 后格式一致的输入字典。
            - 将混合标签写回每个 SegDataSample 的 gt_sem_seg。
        """
        bs = len(mask)

        src_ann_copy = src_ann.copy()

        src_ann = torch.stack([data_sample.gt_sem_seg.data for data_sample in src_ann]).squeeze(1)


        mix_img = torch.zeros_like(src_img)
        mix_ann = torch.zeros_like(src_ann)

        for i in range(bs):
            mix_img[i] = mask[i] * src_img[i] + (1-mask[i])*tgt_img[i]
            mix_ann[i] = mask[i] * src_ann[i] + (1-mask[i])*tgt_pseudo_ann[i]#src_ann, 4,512,512 ->4,6,512,512

        mix_data = {}
        mix_data['inputs'] = mix_img
        mix_data['data_samples'] = src_ann_copy

        for i in range(bs):
            mix_data['data_samples'][i].gt_sem_seg.data = mix_ann[i].unsqueeze(0)
        return mix_data

    def extract_feat(self, inputs: Tensor) -> List[Tensor]:
        """用途：
            学生特征提取入口：MosaicTune-v2 骨干后可选接 neck。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`Tensor`。

        返回：
            骨干及可选 neck 产生的多尺度特征。

        主要流程：
            - 骨干返回解码头需要的四级二维特征。
            - 配置 neck 时继续进行通道/尺度变换。

        原有说明（保留）：
            Extract features from images.
        """

        x = self.backbone(inputs)#4,3,512,512->[[4,1024,128,128],[4,1024,64,64],[4,1024,32,32],[4,1024,16,16]]

        if self.with_neck:
            x = self.neck(x)
        return x


    def encode_decode(self, inputs: Tensor,
                      batch_img_metas: List[dict]) -> Tensor:
        """用途：
            端到端输出与输入空间对应的语义 logits，供教师和推理共用。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`Tensor`。
            batch_img_metas：批内图像元信息列表，包含原始尺寸、翻转状态等推理信息。 类型提示：`List[dict]`。

        返回：
            恢复到输入空间尺寸的逐类别分割 logits。

        主要流程：
            - 先编码为多尺度骨干特征。
            - decode_head.predict 根据 img_metas 执行分割解码和尺寸恢复。

        原有说明（保留）：
            Encode images with backbone and decode into a semantic segmentation
            map of the same size as input.
        """

        x = self.extract_feat(inputs)

        seg_logits = self.decode_head.predict(x, batch_img_metas,
                                              self.test_cfg)

        return seg_logits


    def _decode_head_forward_train(self, inputs: List[Tensor],
                                   data_samples: SampleList) -> dict:
        """用途：
            计算主解码头训练损失并添加 decode. 前缀。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`List[Tensor]`。
            data_samples：批内分割样本列表；训练时通常包含真值，推理时包含元信息。 类型提示：`SampleList`。

        返回：
            带 `decode.` 前缀的主解码头损失字典。

        主要流程：
            - head.loss 内部完成 logits、resize 与配置的像素损失。

        原有说明（保留）：
            Run forward function and calculate loss for decode head in
            training.
        """
        losses = dict()

        loss_decode = self.decode_head.loss(inputs, data_samples,
                                            self.train_cfg)

        losses.update(add_prefix(loss_decode, 'decode'))
        return losses


    def _auxiliary_head_forward_train(self, inputs: List[Tensor],
                                      data_samples: SampleList) -> dict:
        """用途：
            计算一个或多个辅助头损失并添加唯一前缀。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`List[Tensor]`。
            data_samples：批内分割样本列表；训练时通常包含真值，推理时包含元信息。 类型提示：`SampleList`。

        返回：
            带辅助头前缀的损失字典。

        主要流程：
            - 多辅助头按索引命名 aux_i。
            - 单辅助头统一命名 aux。

        原有说明（保留）：
            Run forward function and calculate loss for auxiliary head in
            training.
        """
        losses = dict()

        if isinstance(self.auxiliary_head, nn.ModuleList):
            for idx, aux_head in enumerate(self.auxiliary_head):
                loss_aux = aux_head.loss(inputs, data_samples, self.train_cfg)
                losses.update(add_prefix(loss_aux, f'aux_{idx}'))

        else:
            loss_aux = self.auxiliary_head.loss(inputs, data_samples,
                                                self.train_cfg)
            losses.update(add_prefix(loss_aux, 'aux'))

        return losses


    def loss(
        self,
        inputs: Tensor,
        data_samples: SampleList,
        iter=None,
    ) -> dict:
        """用途：
            对给定图像/标签计算学生主头及辅助头监督损失。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`Tensor`。
            data_samples：批内分割样本列表；训练时通常包含真值，推理时包含元信息。 类型提示：`SampleList`。
            iter：当前训练迭代编号，用于 DACS 和 EMA 的分阶段逻辑。 默认值：`None`。

        返回：
            供 `parse_losses` 聚合的训练损失字典。

        主要流程：
            - 源域和混合域都会走同一 MosaicTune-v2 特征提取器。
            - 聚合各分割头返回的命名损失。
            - 主头损失是必需项。
            - 配置辅助头时追加深监督损失。

        原有说明（保留）：
            Calculate losses from a batch of inputs and data samples.

            Args:
                inputs (Tensor): Input images.
                data_samples (list[:obj:`SegDataSample`]): The seg data samples.
                    It usually includes information such as `metainfo` and
                    `gt_sem_seg`.

            Returns:
                dict[str, Tensor]: a dictionary of loss components
        """

        x = self.extract_feat(inputs)#[4,64,128,128|4,128,64,64|4,256,64,64|4,512,64,64]

        losses = dict()


        loss_decode = self._decode_head_forward_train(x, data_samples)
        losses.update(loss_decode)


        if self.with_auxiliary_head:
            loss_aux = self._auxiliary_head_forward_train(x, data_samples)
            losses.update(loss_aux)

        return losses


    def predict(self,
                inputs: Tensor,
                data_samples: OptSampleList = None) -> SampleList:
        """用途：
            标准 MMSeg 预测入口：准备元信息、推理并封装 SegDataSample。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`Tensor`。
            data_samples：批内分割样本列表；训练时通常包含真值，推理时包含元信息。 类型提示：`OptSampleList`。 默认值：`None`。

        返回：
            批内每张图像对应的 SegDataSample 预测结果列表。

        主要流程：
            - 优先使用数据管线提供的原始尺寸、padding 等元信息。
            - 裸 Tensor 输入时构造最小默认元信息。
            - 根据 test_cfg.mode 选择整图或滑窗推理。
            - 去 padding/翻转并转成 pred_sem_seg、seg_logits 字段。

        原有说明（保留）：
            Predict results from a batch of inputs and data samples with post-
            processing.

            Args:
                inputs (Tensor): Inputs with shape (N, C, H, W).
                data_samples (List[:obj:`SegDataSample`], optional): The seg data
                    samples. It usually includes information such as `metainfo`
                    and `gt_sem_seg`.

            Returns:
                list[:obj:`SegDataSample`]: Segmentation results of the
                input images. Each SegDataSample usually contain:

                - ``pred_sem_seg``(PixelData): Prediction of semantic segmentation.
                - ``seg_logits``(PixelData): Predicted logits of semantic
                    segmentation before normalization.
        """

        if data_samples is not None:
            batch_img_metas = [
                data_sample.metainfo for data_sample in data_samples
            ]

        else:
            batch_img_metas = [
                dict(
                    ori_shape=inputs.shape[2:],
                    img_shape=inputs.shape[2:],
                    pad_shape=inputs.shape[2:],
                    padding_size=[0, 0, 0, 0])
            ] * inputs.shape[0]


        seg_logits = self.inference(inputs, batch_img_metas)


        return self.postprocess_result(seg_logits, data_samples)


    def _forward(self,
                 inputs: Tensor,
                 data_samples: OptSampleList = None) -> Tensor:
        """用途：
            tensor 模式的无后处理前向，只返回解码头原始输出。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`Tensor`。
            data_samples：批内分割样本列表；训练时通常包含真值，推理时包含元信息。 类型提示：`OptSampleList`。 默认值：`None`。

        返回：
            未经后处理的模型原始分割 logits。

        主要流程：
            - 与 predict 不同，此处不调用 head.predict 或后处理。

        原有说明（保留）：
            Network forward process.

            Args:
                inputs (Tensor): Inputs with shape (N, C, H, W).
                data_samples (List[:obj:`SegDataSample`]): The seg
                    data samples. It usually includes information such
                    as `metainfo` and `gt_sem_seg`.

            Returns:
                Tensor: Forward output of model without any post-processes.
        """
        x = self.extract_feat(inputs)

        return self.decode_head.forward(x)


    def slide_inference(self, inputs: Tensor,
                        batch_img_metas: List[dict]) -> Tensor:
        """用途：
            以重叠滑窗覆盖大图，并对重叠区域 logits 求平均。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`Tensor`。
            batch_img_metas：批内图像元信息列表，包含原始尺寸、翻转状态等推理信息。 类型提示：`List[dict]`。

        返回：
            滑窗累积并按覆盖次数平均后的整图 logits。

        主要流程：
            - 从测试配置读取窗口步长和裁剪尺寸。
            - 计算保证覆盖整幅图像所需的纵横窗口数。
            - preds 累加各窗口 logits，count_mat 记录每像素被覆盖次数。
            - 双层循环枚举所有滑窗位置。
            - 先按步长得到左上角，再裁到图像边界。
            - 边缘窗口向内回移，尽可能保持固定 crop 大小。
            - 从整个批次截取相同空间窗口。
            - 独立编码解码当前窗口得到局部 logits。

        原有说明（保留）：
            Inference by sliding-window with overlap.

            If h_crop > h_img or w_crop > w_img, the small patch will be used to
            decode without padding.

            Args:
                inputs (tensor): the tensor should have a shape NxCxHxW,
                    which contains all images in the batch.
                batch_img_metas (List[dict]): List of image metainfo where each may
                    also contain: 'img_shape', 'scale_factor', 'flip', 'img_path',
                    'ori_shape', and 'pad_shape'.
                    For details on the values of these keys see
                    `mmseg/datasets/pipelines/formatting.py:PackSegInputs`.

            Returns:
                Tensor: The segmentation results, seg_logits from model of each
                    input image.
        """


        h_stride, w_stride = self.test_cfg.stride
        h_crop, w_crop = self.test_cfg.crop_size
        batch_size, _, h_img, w_img = inputs.size()
        out_channels = self.out_channels

        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1

        preds = inputs.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = inputs.new_zeros((batch_size, 1, h_img, w_img))

        for h_idx in range(h_grids):
            for w_idx in range(w_grids):

                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)

                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)

                crop_img = inputs[:, :, y1:y2, x1:x2]
                # change the image shape to patch shape
                batch_img_metas[0]['img_shape'] = crop_img.shape[2:]
                # the output of encode_decode is seg logits tensor map
                # with shape [N, C, H, W]

                crop_seg_logit = self.encode_decode(crop_img, batch_img_metas)

                preds += F.pad(crop_seg_logit,
                               (int(x1), int(preds.shape[3] - x2), int(y1),
                                int(preds.shape[2] - y2)))


                count_mat[:, :, y1:y2, x1:x2] += 1

        assert (count_mat == 0).sum() == 0

        seg_logits = preds / count_mat

        return seg_logits


    def whole_inference(self, inputs: Tensor,
                        batch_img_metas: List[dict]) -> Tensor:
        """用途：
            整图推理直接调用一次 encode_decode。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`Tensor`。
            batch_img_metas：批内图像元信息列表，包含原始尺寸、翻转状态等推理信息。 类型提示：`List[dict]`。

        返回：
            一次整图前向得到的分割 logits。

        主要流程：
            - 不切窗，显存需求随整图尺寸增长。

        原有说明（保留）：
            Inference with full image.

            Args:
                inputs (Tensor): The tensor should have a shape NxCxHxW, which
                    contains all images in the batch.
                batch_img_metas (List[dict]): List of image metainfo where each may
                    also contain: 'img_shape', 'scale_factor', 'flip', 'img_path',
                    'ori_shape', and 'pad_shape'.
                    For details on the values of these keys see
                    `mmseg/datasets/pipelines/formatting.py:PackSegInputs`.

            Returns:
                Tensor: The segmentation results, seg_logits from model of each
                    input image.
        """


        seg_logits = self.encode_decode(inputs, batch_img_metas)

        return seg_logits


    def inference(self, inputs: Tensor, batch_img_metas: List[dict]) -> Tensor:
        """用途：
            检查测试模式并分派 slide/whole 推理实现。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。 类型提示：`Tensor`。
            batch_img_metas：批内图像元信息列表，包含原始尺寸、翻转状态等推理信息。 类型提示：`List[dict]`。

        返回：
            按测试配置选择滑窗或整图模式得到的 logits。

        主要流程：
            - 仅支持 MMSeg 约定的两种模式。
            - 检查批内原始空间尺寸是否一致并在不一致时发出提示。
            - 配置 mode 决定具体推理分支。

        原有说明（保留）：
            Inference with slide/whole style.

            Args:
                inputs (Tensor): The input image of shape (N, 3, H, W).
                batch_img_metas (List[dict]): List of image metainfo where each may
                    also contain: 'img_shape', 'scale_factor', 'flip', 'img_path',
                    'ori_shape', 'pad_shape', and 'padding_size'.
                    For details on the values of these keys see
                    `mmseg/datasets/pipelines/formatting.py:PackSegInputs`.

            Returns:
                Tensor: The segmentation results, seg_logits from model of each
                    input image.
        """

        assert self.test_cfg.get('mode', 'whole') in ['slide', 'whole'], \
            f'Only "slide" or "whole" test mode are supported, but got ' \
            f'{self.test_cfg["mode"]}.'

        ori_shape = batch_img_metas[0]['ori_shape']
        if not all(_['ori_shape'] == ori_shape for _ in batch_img_metas):
            print_log(
                'Image shapes are different in the batch.',
                logger='current',
                level=logging.WARN)

        if self.test_cfg.mode == 'slide':
            seg_logit = self.slide_inference(inputs, batch_img_metas)
        else:
            seg_logit = self.whole_inference(inputs, batch_img_metas)

        return seg_logit


    def aug_test(self, inputs, batch_img_metas, rescale=True):
        """用途：
            多尺度/翻转增强测试：平均各增强版本 logits 后取 argmax。

        参数：
            inputs：模型输入图像张量，通常形状为 `[B, C, H, W]`。
            batch_img_metas：批内图像元信息列表，包含原始尺寸、翻转状态等推理信息。
            rescale：绘制前是否把预测恢复到原图尺寸。 默认值：`True`。

        返回：
            多尺度/翻转增强结果平均后的类别预测列表。

        主要流程：
            - 当前实现只支持所有增强结果恢复到原尺寸后融合。
            - 第一种增强初始化累加 logits。
            - 逐一累加其余增强版本输出。
            - 取增强维度算术平均并选择最大类别。
            - 拆开批次维，返回逐样本预测列表。

        原有说明（保留）：
            Test with augmentations.

            Only rescale=True is supported.
        """
        # aug_test rescale all imgs back to ori_shape for now

        assert rescale
        # to save memory, we get augmented seg logit inplace

        seg_logit = self.inference(inputs[0], batch_img_metas[0], rescale)

        for i in range(1, len(inputs)):
            cur_seg_logit = self.inference(inputs[i], batch_img_metas[i],
                                           rescale)
            seg_logit += cur_seg_logit

        seg_logit /= len(inputs)
        seg_pred = seg_logit.argmax(dim=1)
        # unravel batch dim

        seg_pred = list(seg_pred)
        return seg_pred
