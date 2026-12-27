# 代码来源与保留声明

本目录从 [CrossEarth-Gate](https://github.com/ShileiCao/CrossEarth-Gate) 的本地工作树中抽取。抽取时基准提交为 `49098f224be805a0a52253613b545bf7a6bf7469`，工作树另有本地研发代码。MosaicTune-v2、查询加权及相关实验配置来自该工作树，基准提交本身不能还原这些本地修改。

独立版沿用了原工程的分割器、DACS 训练流程、数据读取与处理、优化器构建、运行循环和部分评估实现。主要调整包括独立的 `mosaictune` 包、公共配置继承、训练与测试入口、移除其他方法的注册和专用参数，以及将配对实验拆成可分别运行的配置。

| 组件 | 来源及范围 |
| --- | --- |
| DINOv2 | [Meta DINOv2](https://github.com/facebookresearch/dinov2) 的视觉骨干与基础层位于 `mosaictune/models/backbones/dino_v2.py` 和 `dino_layers/`。保留文件中的 Meta 版权与 Apache-2.0 声明。 |
| OpenMMLab | 训练、评估入口及部分运行组件沿用 [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) 和 [MMEngine](https://github.com/open-mmlab/mmengine) 的接口和实现。Mask2Former 还使用 [MMDetection](https://github.com/open-mmlab/mmdetection) 和 [MMCV](https://github.com/open-mmlab/mmcv) 的组件。原有文件声明已保留。 |
| 骨干权重 | 配置沿用原工程指定的 [Earth-Adapter 转换权重来源](https://huggingface.co/wsdwJohn1231/Earth-Adapter)。权重和各数据集均需另行获取。 |

[Apache License 2.0 全文](LICENSES/Apache-2.0.txt) 供采用该许可证的组件使用。本目录未指定统一的项目许可证。上述 CrossEarth-Gate 本地版本中未找到顶层 LICENSE 或 COPYING 文件，公开分发前请确认相关上游代码的授权范围。

## 分割示例

README 中的影像与人工标注来自 Xia 等人的 [OpenEarthMap（WACV 2023）](https://zenodo.org/records/7223446)。下表按 [OpenEarthMap 的地区来源表](https://open-earth-map.org/attribution.html) 和[标注许可说明](https://open-earth-map.org/overview_oem) 列出署名与许可。

| 样本 | 影像提供方 | 对比图许可 |
| --- | --- | --- |
| [ulaanbaatar_31](docs/results/oem-ulaanbaatar_31.png) | City of Ulaanbaatar and Asia Foundation，经 OpenAerialMap | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [baybay_53](docs/results/oem-baybay_53.png) | SkyEye，经 OpenAerialMap | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [slaskie_38](docs/results/oem-slaskie_38.png)、[podlaskie_4](docs/results/oem-podlaskie_4.png) | 波兰 Head Office of Geodesy and Cartography，经 LandCover.ai | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |

制作对比图时，将完整影像缩小展示，按 OpenEarthMap 配色绘制人工标注和本项目模型的预测，并添加列标题和图例。表中许可仅适用于对应示例图。计算指标时使用原始分辨率的预测和标注。
