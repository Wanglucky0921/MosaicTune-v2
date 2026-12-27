# MosaicTune-v2

面向遥感跨域语义分割的参数高效微调工程。模型采用 DINOv2-L 和 Mask2Former。训练时冻结主干中的注意力和前馈网络，在每个 Transformer 层后加入低秩投影，同一阶段的适配器共享多尺度空间运算。默认配置同时更新部分 LayerNorm 和分割头。

工程可独立运行。训练和评估所需的[数据集与预训练权重](#外部文件)需另行准备。

## OpenEarthMap 实验结果

在自定义地理划分 **OEM-Geo-v1** 上，MosaicTune-v2 的域泛化（DG）和无监督域适应（UDA）分别达到 **65.62%** 和 **66.24%** mIoU。两组实验均使用 DINOv2-L 和 Mask2Former，取第 20,000 步的学生模型，在相同的 19 个目标地区、81 张测试影像上评估。

| 任务 | 模型或训练策略 | mIoU ↑ | mAcc ↑ | aAcc ↑ | mF1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| DG | 仅低秩投影（`plain`） | 64.46 | 75.85 | 81.58 | 75.91 |
| DG | [MosaicTune-v2 完整模型](projects/mosaic_ablation/dg.py) | **65.62** | **76.45** | **82.10** | **76.51** |
| UDA | [标准 DACS](projects/mosaic_ablation/uda.py) | 64.49 | 75.33 | 81.83 | 75.80 |
| UDA | [DACS + 统一权重](projects/mosaic_ablation/uda_uniform.py) | 65.40 | 76.47 | 81.90 | 76.51 |
| UDA | [DACS + 查询加权](projects/mosaic_ablation/uda_query.py) | **66.24** | **76.75** | **82.40** | **77.41** |

各项指标以百分比计，粗体表示同一任务内的最高值。每组只报告一个随机种子（`seed=0`），按八类地物统计。[汇总指标和逐类 IoU（CSV）](docs/results/oem-geo-v1.csv)

- **DG** 训练只使用带标注的源域影像。加入多尺度特征混合模块后，mIoU 提高了 **1.16 个百分点**。
- **UDA** 训练还使用无标注的目标域影像。三组共用 MosaicTune-v2 主干和第 4,000 步的预热检查点。查询加权相对标准 DACS 提高了 **1.74 个百分点**，相对统一权重提高了 **0.84 个百分点**。差值均用舍入前的 mIoU 计算。

### 分割对比

以下样例选自目标域测试集。每组从左到右依次为原始影像、人工标注和两种方法的预测。除特别说明外，图注列出的是单张影像的类别 IoU。

**DG · 乌兰巴托居民区**（`ulaanbaatar_31`）

图像右上方，完整模型将更少的草地误判为裸地，草地 IoU 从 52.99% 提高到 61.27%。

![乌兰巴托居民区的原始影像、人工标注、仅低秩投影和完整模型预测](docs/results/oem-ulaanbaatar_31.png)

**UDA · 波兰西里西亚水岸**（`slaskie_38`）

标准 DACS 把左下方的部分水域识别成草地。查询加权后，水体 IoU 从 70.96% 提高到 98.21%。

![西里西亚水岸的原始影像、人工标注、标准 DACS 和查询加权预测](docs/results/oem-slaskie_38.png)

这张图对整体结果影响较大。仅汇总其余 80 张图时，查询加权相对标准 DACS 的 mIoU 优势从 1.74 缩小到 0.55 个百分点。

<details>
<summary>查看更多样例，包括乡村道路和农田误分</summary>

**DG · 菲律宾 Baybay 村道**（`baybay_53`）

两种模型都识别出了横穿村庄的主路，道路 IoU 分别为 71.00% 和 72.27%。

![Baybay 村道的原始影像、人工标注、仅低秩投影和完整模型预测](docs/results/oem-baybay_53.png)

**UDA · 波兰波德拉谢农田**（`podlaskie_4`）

查询加权后，右下方更多农田被误分为草地，农田 IoU 从 91.96% 降至 73.81%。在全部 81 张图上，农田 IoU 也从 82.08% 降至 80.68%。

![波德拉谢农田的原始影像、人工标注、标准 DACS 和查询加权预测](docs/results/oem-podlaskie_4.png)

</details>

图中颜色沿用 [OpenEarthMap 类别配色](https://open-earth-map.org/overview_oem)。[影像、标注来源与许可](THIRD_PARTY.md#分割示例)

## 安装与检查

从本仓库根目录运行以下命令。参考环境为 Linux、Python 3.10、PyTorch 2.7.1、torchvision 0.22.1 和 CUDA 12.8。先根据机器的 CUDA 环境安装相匹配的 PyTorch 与 torchvision，再安装带编译算子的 MMCV 2.1.0。Mask2Former 依赖 `mmcv.ops`，仅安装 `mmcv-lite` 无法运行。没有匹配的二进制包时需在所用 PyTorch 环境中编译 MMCV。

```bash
python -m pip install -r requirements.txt
python -c "from mmcv.ops import MultiScaleDeformableAttention; import mosaictune"
CUDA_VISIBLE_DEVICES="" python -m unittest discover -v
```

单元测试使用合成输入，无需真实数据、模型权重或 GPU。OpenEarthMap 等配置在训练时使用支持 BF16 的 CUDA 设备，并由运行钩子管理主干精度。沿用默认的 `MosaicTuneOptimWrapper` 时请勿额外传入 `--amp`。

## 外部文件

- **预训练权重**　使用 [转换后的 DINOv2-L 权重](https://huggingface.co/wsdwJohn1231/Earth-Adapter)，默认路径为 `checkpoints/dinov2_converted.pth`。配置采用 16 像素的 patch。微调检查点会省略冻结参数，评估和续训时也需要相同的骨干权重。可在命令末尾用 `--cfg-options model.backbone.init_cfg.checkpoint=/path/to/dinov2_converted.pth` 指向已有文件。
- **OpenEarthMap**　将原始压缩包放在 `dataset/OpenEarthMap/raw/OpenEarthMap.tar.gz`，执行 `python tools/prepare_openearthmap.py`。默认生成 `dataset/OpenEarthMap/processed/geo_v1/` 下的清单和 `protocol.json`。已有完整预处理结果时可直接使用。数据按地区划分，训练和评估共用同一套清单。
- **LoveDA**　原始目录应含 `{Train,Val}/{Urban,Rural}/{images_png,masks_png}`。运行 `python tools/prepare_downloaded_datasets.py loveda --source /path/to/LoveDA --output data/loveda_uda` 生成 512 像素切片。
- **其他任务**　Potsdam 和 Vaihingen 的标准切片放在 `data/potsdamRGB` 和 `data/vaihingen`。Potsdam → RescueNet 与 CASID 的准备参数见 `python tools/prepare_downloaded_datasets.py --help`。FLAIR 使用 `python tools/prepare_flair_da.py --help` 查看路径。完整目录结构见 `configs/_base_/{DA_dataset,DG_dataset}/`。

加载时分两步恢复模型。DINOv2 预训练文件不含适配器，微调检查点会省略冻结主干，因此 MMEngine 在单次加载时可能提示 `missing keys`。若两份文件合起来仍缺少参数、形状不匹配或出现额外参数，请核对所选配置和权重版本。

## OpenEarthMap

DG 训练只使用源域标注。UDA 训练另外读取无标注的目标域图像，通过 DACS 的 EMA 教师生成伪标签，再将源域真值与目标域伪标签混合训练。两种配置都用 `source_val` 验证，最终在 `target_test` 评估八类分割结果。

```bash
# DG
python tools/train.py --config configs/DG/dinov2/openearthmap/mosaictune_v2.py \
  --work-dir work_dirs/oem_dg

# UDA，标准 DACS
python tools/train.py --config configs/DA/dinov2/openearthmap/mosaictune_v2.py \
  --work-dir work_dirs/oem_uda
```

### 查询加权及配对对照

查询加权沿用同一个主干。对于混合图中仅由目标伪标签监督的类别，计算教师查询的类别概率与掩码覆盖程度，调整分类损失权重。统一权重对照使用相同的总权重，将其均分给这些类别。实现见 [evidence.py](projects/mask_evidence/evidence.py) 和 [model.py](projects/mask_evidence/model.py)。

单独运行查询加权可使用 `projects/mask_evidence/oem.py`。做配对对照时，先保存共享的 4,000 步预热状态，再让 DACS、统一权重和查询加权三组分别恢复到同一进度，训练到总计 20,000 步。使用相同的随机种子，保持三组的工作目录互相独立。`--trusted-checkpoint` 允许加载含优化器等对象的完整 MMEngine 检查点，仅对自己生成或已确认可信的文件启用。

```bash
python tools/train.py --config projects/mosaic_ablation/uda_warm.py \
  --work-dir work_dirs/oem/warm

for arm in uda uda_uniform uda_query
do
  python tools/train.py --config "projects/mosaic_ablation/$arm.py" \
    --work-dir "work_dirs/oem/$arm" --resume --trusted-checkpoint \
    --cfg-options load_from=work_dirs/oem/warm/iter_4000.pth
done
```

### 评估

使用与训练对应的配置和检查点。下面的命令会在指定目录写入 `metrics.json`、`confusion.json` 和 `regions.json`，分别包含总体及逐类结果、混淆矩阵和地区结果。

```bash
python tools/test_openearthmap_standard.py \
  --config projects/mosaic_ablation/uda_query.py \
  --checkpoint work_dirs/oem/uda_query/iter_20000.pth \
  --work-dir work_dirs/oem/query_test --trusted-checkpoint
```

## 其他实验入口

| 任务 | 配置或代码 |
| --- | --- |
| LoveDA 双向 UDA | `configs/DA/dinov2/mosaictune_v2_uda/{u2r,r2u}.py` |
| Potsdam RGB 与 Vaihingen 双向 UDA | `configs/DA/dinov2/mosaictune_v2_uda/{pr2vi,vi2pr}.py` |
| FLAIR UDA | `configs/DA/dinov2/flair/mosaictune_v2.py` |
| Potsdam → RescueNet 与 CASID DG | `configs/DG/dinov2/mosaictune_v2/{pi2r,pr2r,subms,temms,troms,trorf}.py` |
| LoveDA U→R 配对与筛选实验 | `configs/DA/dinov2/` 下的 `mosaictune_v2_paired`、`mosaictune_v2_screen`、`mosaictune_v2_reliability` 和 `mosaictune_v2_source_pair` |
| OpenEarthMap 主干消融 | `projects/mosaic_ablation/dg.py`，用 `--cfg-options model.backbone.variant=plain` 切换。支持 `full`、`plain`、`same_scale`、`raw_bands`、`no_energy` |
| 局部能量路由和区域监督 | `projects/mosaic_routing/dg.py`、`projects/mosaic_routing/region.py` |

**注意实验协议。** `configs/DA/dinov2/mosaictune_v2/` 下四个历史配置保留了目标域标注读取和目标域验证，仅供回溯。严格 UDA 请选 `mosaictune_v2_uda/` 下的配置，该目录仅在最终测试时使用目标域真值。

以 LoveDA 城市到乡村为例，`randomness.seed` 指定随机种子。不同种子请分别使用独立的工作目录。

```bash
cfg=configs/DA/dinov2/mosaictune_v2_uda/u2r.py
python tools/train.py --config "$cfg" --work-dir work_dirs/u2r_seed0 \
  --cfg-options randomness.seed=0
python tools/test.py --config "$cfg" --work-dir work_dirs/u2r_eval \
  --checkpoint work_dirs/u2r_seed0/iter_20000.pth --trusted-checkpoint
```

## 源码导航

- [骨干与适配器](mosaictune/models/backbones/mosaictune_dino_v2.py) 和 [公共配置](configs/_base_/mosaictune_v2.py)
- [DACS 训练流程](mosaictune/models/segmentors/my_DANet.py) 和 [运行钩子](mosaictune/hooks/)
- [数据读取代码](mosaictune/datasets/) 和 [训练、测试及数据准备入口](tools/)
- [上游来源与许可说明](THIRD_PARTY.md)

`.gitignore` 已排除默认数据目录、权重、训练输出和常见归档文件。若本地另设数据目录，提交前请检查 `git status --short`。
