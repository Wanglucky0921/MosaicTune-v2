# MosaicTune-v2

面向遥感跨域语义分割的参数高效微调工程。模型采用 DINOv2-L 和 Mask2Former。训练时冻结主干中的注意力和前馈网络，在每个 Transformer 层后加入低秩投影，同一阶段的适配器共享多尺度空间运算。默认配置同时更新部分 LayerNorm 和分割头。

这个版本可独立运行，无需原工程的目录、Python 包或配置文件。仓库只提供代码、配置和使用说明。依赖、预训练权重、数据集及实验检查点需另行准备。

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
