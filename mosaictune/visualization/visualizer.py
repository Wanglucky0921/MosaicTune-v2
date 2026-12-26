# 文件功能：实现语义分割与深度结果的着色、叠加、拼接、显示和后端保存。
# 主要用途：训练/验证/测试过程中可视化 gt_sem_seg、pred_sem_seg 或深度图，并使用数据集类别与调色板。
# 使用方式：配置 `visualizer.type='custom_SegLocalVisualizer'`；通常由 SegVisualizationHook 调用 `add_datasample`。
# Copyright (c) OpenMMLab. All rights reserved.

from typing import Dict, List, Optional


import cv2
import mmcv

import numpy as np
import torch

from mmengine.dist import master_only
from mmengine.structures import PixelData

from mmengine.visualization import Visualizer


from mmseg.registry import VISUALIZERS
from mmseg.structures import SegDataSample

from mmseg.utils import get_classes, get_palette


@VISUALIZERS.register_module()
class custom_SegLocalVisualizer(Visualizer):
    """用途：
        绘制语义分割真值、预测和深度图，并把结果显示、写盘或发送到可视化后端。

    构造参数：
        name：模块、参数、样本或可视化结果的名称。 类型提示：`str`。 默认值：`'visualizer'`。
        image：用于绘制或叠加结果的 RGB 图像数组。 类型提示：`Optional[np.ndarray]`。 默认值：`None`。
        vis_backends：接收图像和标量结果的可视化后端配置列表。 类型提示：`Optional[Dict]`。 默认值：`None`。
        save_dir：可视化后端保存文件的目录。 类型提示：`Optional[str]`。 默认值：`None`。
        classes：参与掩码生成或可视化的类别编号/类别名称集合。 类型提示：`Optional[List]`。 默认值：`None`。
        palette：每个类别对应的 RGB 颜色表。 类型提示：`Optional[List]`。 默认值：`None`。
        dataset_name：数据集名称，用于选择类别名称和调色板。 类型提示：`Optional[str]`。 默认值：`None`。
        alpha：分割颜色覆盖到原图时的透明度系数，范围应在 0 到 1 之间。 类型提示：`float`。 默认值：`1.0`。
        **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

    主要属性：
        alpha：alpha=1 表示完全显示类别色，较小值会与原图进行透明混合。
        dataset_meta：以 MMSeg 约定的 dataset_meta 结构保存元信息。

    使用说明：
        通常由 Python 直接实例化，或由 MMEngine/MMSeg 注册器根据配置中的 `type` 构建。

    原有说明（保留）：
        Local Visualizer.

        Args:
            name (str): Name of the instance. Defaults to 'visualizer'.
            image (np.ndarray, optional): the origin image to draw. The format
                should be RGB. Defaults to None.
            vis_backends (list, optional): Visual backend config list.
                Defaults to None.
            save_dir (str, optional): Save file dir for all storage backends.
                If it is None, the backend storage will not save any data.
            classes (list, optional): Input classes for result rendering, as the
                prediction of segmentation model is a segment map with label
                indices, `classes` is a list which includes items responding to the
                label indices. If classes is not defined, visualizer will take
                `cityscapes` classes by default. Defaults to None.
            palette (list, optional): Input palette for result rendering, which is
                a list of color palette responding to the classes. Defaults to None.
            dataset_name (str, optional): `Dataset name or alias <https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/utils/class_names.py#L302-L317>`_
                visulizer will use the meta information of the dataset i.e. classes
                and palette, but the `classes` and `palette` have higher priority.
                Defaults to None.
            alpha (int, float): The transparency of segmentation mask.
                    Defaults to 0.8.

        Examples:
            >>> import numpy as np
            >>> import torch
            >>> from mmengine.structures import PixelData
            >>> from mmseg.structures import SegDataSample
            >>> from mmseg.visualization import SegLocalVisualizer

            >>> seg_local_visualizer = SegLocalVisualizer()
            >>> image = np.random.randint(0, 256,
            ...                     size=(10, 12, 3)).astype('uint8')
            >>> gt_sem_seg_data = dict(data=torch.randint(0, 2, (1, 10, 12)))
            >>> gt_sem_seg = PixelData(**gt_sem_seg_data)
            >>> gt_seg_data_sample = SegDataSample()
            >>> gt_seg_data_sample.gt_sem_seg = gt_sem_seg
            >>> seg_local_visualizer.dataset_meta = dict(
            >>>     classes=('background', 'foreground'),
            >>>     palette=[[120, 120, 120], [6, 230, 230]])
            >>> seg_local_visualizer.add_datasample('visualizer_example',
            ...                         image, gt_seg_data_sample)
            >>> seg_local_visualizer.add_datasample(
            ...                        'visualizer_example', image,
            ...                         gt_seg_data_sample, show=True)
    """


    def __init__(self,
                 name: str = 'visualizer',
                 image: Optional[np.ndarray] = None,
                 vis_backends: Optional[Dict] = None,
                 save_dir: Optional[str] = None,
                 classes: Optional[List] = None,
                 palette: Optional[List] = None,
                 dataset_name: Optional[str] = None,
                 alpha: float = 1.0,
                 **kwargs):
        """用途：
            初始化通用可视化后端，并保存本项目采用的掩码透明度和数据集元信息。

        参数：
            name：模块、参数、样本或可视化结果的名称。 类型提示：`str`。 默认值：`'visualizer'`。
            image：用于绘制或叠加结果的 RGB 图像数组。 类型提示：`Optional[np.ndarray]`。 默认值：`None`。
            vis_backends：接收图像和标量结果的可视化后端配置列表。 类型提示：`Optional[Dict]`。 默认值：`None`。
            save_dir：可视化后端保存文件的目录。 类型提示：`Optional[str]`。 默认值：`None`。
            classes：参与掩码生成或可视化的类别编号/类别名称集合。 类型提示：`Optional[List]`。 默认值：`None`。
            palette：每个类别对应的 RGB 颜色表。 类型提示：`Optional[List]`。 默认值：`None`。
            dataset_name：数据集名称，用于选择类别名称和调色板。 类型提示：`Optional[str]`。 默认值：`None`。
            alpha：分割颜色覆盖到原图时的透明度系数，范围应在 0 到 1 之间。 类型提示：`float`。 默认值：`1.0`。
            **kwargs：继续转交父类、底层层或 MMEngine 基类的关键字参数。

        返回：
            无显式返回值；完成当前对象的初始化。

        主要流程：
            - 父类负责实例命名、当前图像、保存目录以及各可视化后端。
            - alpha=1 表示完全显示类别色，较小值会与原图进行透明混合。
            - 统一解析类别名和调色板，供后续真值/预测绘制共用。
        """
        super().__init__(name, image, vis_backends, save_dir, **kwargs)

        self.alpha: float = alpha

        self.set_dataset_meta(palette, classes, dataset_name)


    def _get_center_loc(self, mask: np.ndarray) -> np.ndarray:
        """用途：
            在二值类别区域最密集的一行中选取中点，作为类别文字锚点。

        参数：
            mask：某一类别在图像中的二维布尔区域掩码。 类型提示：`np.ndarray`。

        返回：
            目标类别区域的中心坐标；空区域返回约定的默认坐标。

        主要流程：
            - 收集当前类别所有前景像素的 [y, x] 坐标。
            - 按行、列排序，便于统计每个 y 坐标出现次数。
            - 提取全部行坐标并统计出现频率与区间位置。
            - 选择像素最多的一行，使文字尽量落在较宽的区域内。
            - 取该行全部候选点，再选水平方向的中位位置。
            - OpenCV 使用 [x, y] 坐标顺序。

        原有说明（保留）：
            Get semantic seg center coordinate.

            Args:
                mask: np.ndarray: get from sem_seg
        """

        loc = np.argwhere(mask == 1)


        loc_sort = np.array(
            sorted(loc.tolist(), key=lambda row: (row[0], row[1])))

        y_list = loc_sort[:, 0]
        unique, indices, counts = np.unique(
            y_list, return_index=True, return_counts=True)

        y_loc = unique[counts.argmax()]

        y_most_freq_loc = loc[loc_sort[:, 0] == y_loc]
        center_num = len(y_most_freq_loc) // 2
        x = y_most_freq_loc[center_num][1]
        y = y_most_freq_loc[center_num][0]

        return np.array([x, y])


    def _draw_sem_seg(self,
                      image: np.ndarray,
                      sem_seg: PixelData,
                      classes: Optional[List],
                      palette: Optional[List],
                      with_labels: Optional[bool] = False) -> np.ndarray:
        """用途：
            将语义类别索引图着色并按 alpha 与原始 RGB 图像混合。

        参数：
            image：用于绘制或叠加结果的 RGB 图像数组。 类型提示：`np.ndarray`。
            sem_seg：语义分割类别索引图。 类型提示：`PixelData`。
            classes：参与掩码生成或可视化的类别编号/类别名称集合。 类型提示：`Optional[List]`。
            palette：每个类别对应的 RGB 颜色表。 类型提示：`Optional[List]`。
            with_labels：是否在注意力可视化中保留标签相关信息。 类型提示：`Optional[bool]`。 默认值：`False`。

        返回：
            与输入图像同尺寸的语义分割着色/叠加图。

        主要流程：
            - 合法标签范围由数据集类别表长度决定。
            - 把 PixelData 搬到 CPU，并提取其中的实际张量/数组。
            - 取得图中出现的标签，倒序可确定后写入掩码的覆盖次序。
            - 丢弃 ignore_index 等超出类别范围的像素值。
            - 逐标签查询与数据集一致的 RGB 颜色。
            - 建立与原图等大的彩色类别掩码。
            - 将每类像素位置填充为对应颜色。
            - 可选地在各类别区域内部绘制类别名称。

        原有说明（保留）：
            Draw semantic seg of GT or prediction.

            Args:
                image (np.ndarray): The image to draw.
                sem_seg (:obj:`PixelData`): Data structure for pixel-level
                    annotations or predictions.
                classes (list, optional): Input classes for result rendering, as
                    the prediction of segmentation model is a segment map with
                    label indices, `classes` is a list which includes items
                    responding to the label indices. If classes is not defined,
                    visualizer will take `cityscapes` classes by default.
                    Defaults to None.
                palette (list, optional): Input palette for result rendering, which
                    is a list of color palette responding to the classes.
                    Defaults to None.
                with_labels(bool, optional): Add semantic labels in visualization
                    result, Default to True.

            Returns:
                np.ndarray: the drawn image which channel is RGB.
        """

        num_classes = len(classes)


        sem_seg = sem_seg.cpu().data

        ids = np.unique(sem_seg)[::-1]

        legal_indices = ids < num_classes
        ids = ids[legal_indices]
        labels = np.array(ids, dtype=np.int64)


        colors = [palette[label] for label in labels]


        mask = np.zeros_like(image, dtype=np.uint8)

        for label, color in zip(labels, colors):
            mask[sem_seg[0] == label, :] = color


        if with_labels:
            font = cv2.FONT_HERSHEY_SIMPLEX
            # (0,1] to change the size of the text relative to the image
            scale = 0.05
            fontScale = min(image.shape[0], image.shape[1]) / (25 / scale)
            fontColor = (255, 255, 255)

            if image.shape[0] < 300 or image.shape[1] < 300:
                thickness = 1
                rectangleThickness = 1
            else:
                thickness = 2
                rectangleThickness = 2
            lineType = 2


            if isinstance(sem_seg[0], torch.Tensor):
                masks = sem_seg[0].numpy() == labels[:, None, None]
            else:
                masks = sem_seg[0] == labels[:, None, None]
            masks = masks.astype(np.uint8)

            for mask_num in range(len(labels)):
                classes_id = labels[mask_num]
                classes_color = colors[mask_num]
                loc = self._get_center_loc(masks[mask_num])
                text = classes[classes_id]
                (label_width, label_height), baseline = cv2.getTextSize(
                    text, font, fontScale, thickness)
                mask = cv2.rectangle(mask, loc,
                                     (loc[0] + label_width + baseline,
                                      loc[1] + label_height + baseline),
                                     classes_color, -1)
                mask = cv2.rectangle(mask, loc,
                                     (loc[0] + label_width + baseline,
                                      loc[1] + label_height + baseline),
                                     (0, 0, 0), rectangleThickness)
                mask = cv2.putText(mask, text, (loc[0], loc[1] + label_height),
                                   font, fontScale, fontColor, thickness,
                                   lineType)

        color_seg = (image * (1 - self.alpha) + mask * self.alpha).astype(
            np.uint8)

        self.set_image(color_seg)
        return color_seg


    def _draw_depth_map(self, image: np.ndarray,
                        depth_map: PixelData) -> np.ndarray:
        """用途：
            将深度张量归一化着色后纵向拼接到原始图像下方。

        参数：
            image：用于绘制或叠加结果的 RGB 图像数组。 类型提示：`np.ndarray`。
            depth_map：待着色的单通道深度图数组。 类型提示：`PixelData`。

        返回：
            归一化并着色后的三通道深度图。

        主要流程：
            - 统一在 CPU 侧取得深度数据。
            - draw_featmap 接收张量，因此 NumPy 输入需先转换。
            - 二维深度图补充通道维，满足特征图绘制接口要求。
            - 将深度图着色并缩放到原图空间尺寸。
            - 上方保留原图，下方追加着色深度图。

        原有说明（保留）：
            Draws a depth map on a given image.

            This function takes an image and a depth map as input,
            renders the depth map, and concatenates it with the original image.
            Finally, it updates the internal image state of the visualizer with
            the concatenated result.

            Args:
                image (np.ndarray): The original image where the depth map will
                    be drawn. The array should be in the format HxWx3 where H is
                    the height, W is the width.

                depth_map (PixelData): Depth map to be drawn. The depth map
                    should be in the form of a PixelData object. It will be
                    converted to a torch tensor if it is a numpy array.

            Returns:
                np.ndarray: The concatenated image with the depth map drawn.

            Example:
                >>> depth_map_data = PixelData(data=torch.rand(1, 10, 10))
                >>> image = np.random.randint(0, 256,
                >>>                           size=(10, 10, 3)).astype('uint8')
                >>> visualizer = SegLocalVisualizer()
                >>> visualizer._draw_depth_map(image, depth_map_data)
        """

        depth_map = depth_map.cpu().data

        if isinstance(depth_map, np.ndarray):
            depth_map = torch.from_numpy(depth_map)

        if depth_map.ndim == 2:
            depth_map = depth_map[None]


        depth_map = self.draw_featmap(depth_map, resize_shape=image.shape[:2])

        out_image = np.concatenate((image, depth_map), axis=0)
        self.set_image(out_image)
        return out_image


    def set_dataset_meta(self,
                         classes: Optional[List] = None,
                         palette: Optional[List] = None,
                         dataset_name: Optional[str] = None) -> None:
        """用途：
            确定分割渲染所用类别名和 RGB 调色板。

        参数：
            classes：参与掩码生成或可视化的类别编号/类别名称集合。 类型提示：`Optional[List]`。 默认值：`None`。
            palette：每个类别对应的 RGB 颜色表。 类型提示：`Optional[List]`。 默认值：`None`。
            dataset_name：数据集名称，用于选择类别名称和调色板。 类型提示：`Optional[str]`。 默认值：`None`。

        返回：
            无显式返回值（Python 返回 `None`）；结果通过对象状态或传入容器体现。

        主要流程：
            - 没有指定元信息时沿用 MMSeg 的 Cityscapes 默认值。
            - 显式 classes/palette 的优先级高于 dataset_name 映射。
            - 每一类必须恰好有一个颜色，否则类别索引无法可靠映射。
            - 以 MMSeg 约定的 dataset_meta 结构保存元信息。

        原有说明（保留）：
            Set meta information to visualizer.

            Args:
                classes (list, optional): Input classes for result rendering, as
                    the prediction of segmentation model is a segment map with
                    label indices, `classes` is a list which includes items
                    responding to the label indices. If classes is not defined,
                    visualizer will take `cityscapes` classes by default.
                    Defaults to None.
                palette (list, optional): Input palette for result rendering, which
                    is a list of color palette responding to the classes.
                    Defaults to None.
                dataset_name (str, optional): `Dataset name or alias <https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/utils/class_names.py#L302-L317>`_
                    visulizer will use the meta information of the dataset i.e.
                    classes and palette, but the `classes` and `palette` have
                    higher priority. Defaults to None.
        """
        # Set default value. When calling
        # `SegLocalVisualizer().dataset_meta=xxx`,
        # it will override the default value.

        if dataset_name is None:
            dataset_name = 'cityscapes'

        classes = classes if classes else get_classes(dataset_name)
        palette = palette if palette else get_palette(dataset_name)

        assert len(classes) == len(
            palette), 'The length of classes should be equal to palette'

        self.dataset_meta: dict = {'classes': classes, 'palette': palette}


    @master_only
    def add_datasample(
            self,
            name: str,
            image: np.ndarray,
            data_sample: Optional[SegDataSample] = None,
            draw_gt: bool = False,
            draw_pred: bool = True,
            show: bool = False,
            wait_time: float = 0,
            # TODO: Supported in mmengine's Viusalizer.
            out_file: Optional[str] = None,
            step: int = 0,
            with_labels: Optional[bool] = False) -> None:
        """用途：
            分布式环境仅主进程绘制并输出一个样本，避免重复写文件。

        参数：
            name：模块、参数、样本或可视化结果的名称。 类型提示：`str`。
            image：用于绘制或叠加结果的 RGB 图像数组。 类型提示：`np.ndarray`。
            data_sample：单个 SegDataSample，保存标注、预测结果和图像元信息。 类型提示：`Optional[SegDataSample]`。 默认值：`None`。
            draw_gt：是否绘制真值结果。 类型提示：`bool`。 默认值：`False`。
            draw_pred：是否绘制模型预测结果。 类型提示：`bool`。 默认值：`True`。
            show：是否立即在窗口中显示可视化结果。 类型提示：`bool`。 默认值：`False`。
            wait_time：显示窗口等待时间，单位由可视化基类约定。 类型提示：`float`。 默认值：`0`。
            out_file：可选的直接输出文件路径。 类型提示：`Optional[str]`。 默认值：`None`。
            step：可视化后端记录使用的全局步数。 类型提示：`int`。 默认值：`0`。
            with_labels：是否在注意力可视化中保留标签相关信息。 类型提示：`Optional[bool]`。 默认值：`False`。

        返回：
            无显式返回值（Python 返回 `None`）；结果通过对象状态或传入容器体现。

        主要流程：
            - 从当前数据集元信息中取得类别名和颜色表。
            - 分别缓存真值与预测的绘制结果，最后再决定拼接方式。
            - 根据开关绘制语义真值和/或深度真值。
            - 已有语义可视化时把深度图追加到它，否则基于原图绘制。
            - 根据开关绘制语义预测和/或深度预测。
            - 深度预测可叠加在语义预测结果或原图之下。
            - 同时存在真值和预测时按“左真值、右预测”横向拼接。
            - show=True 时在本地图形窗口显示结果。

        原有说明（保留）：
            Draw datasample and save to all backends.

            - If GT and prediction are plotted at the same time, they are
            displayed in a stitched image where the left image is the
            ground truth and the right image is the prediction.
            - If ``show`` is True, all storage backends are ignored, and
            the images will be displayed in a local window.
            - If ``out_file`` is specified, the drawn image will be
            saved to ``out_file``. it is usually used when the display
            is not available.

            Args:
                name (str): The image identifier.
                image (np.ndarray): The image to draw.
                gt_sample (:obj:`SegDataSample`, optional): GT SegDataSample.
                    Defaults to None.
                pred_sample (:obj:`SegDataSample`, optional): Prediction
                    SegDataSample. Defaults to None.
                draw_gt (bool): Whether to draw GT SegDataSample. Default to True.
                draw_pred (bool): Whether to draw Prediction SegDataSample.
                    Defaults to True.
                show (bool): Whether to display the drawn image. Default to False.
                wait_time (float): The interval of show (s). Defaults to 0.
                out_file (str): Path to output file. Defaults to None.
                step (int): Global step value to record. Defaults to 0.
                with_labels(bool, optional): Add semantic labels in visualization
                    result, Defaults to True.
        """

        classes = self.dataset_meta.get('classes', None)
        palette = self.dataset_meta.get('palette', None)


        gt_img_data = None
        pred_img_data = None


        if draw_gt and data_sample is not None:
            if 'gt_sem_seg' in data_sample:
                assert classes is not None, 'class information is ' \
                                            'not provided when ' \
                                            'visualizing semantic ' \
                                            'segmentation results.'
                gt_img_data = self._draw_sem_seg(image, data_sample.gt_sem_seg,
                                                 classes, palette, with_labels)


            if 'gt_depth_map' in data_sample:
                gt_img_data = gt_img_data if gt_img_data is not None else image
                gt_img_data = self._draw_depth_map(gt_img_data,
                                                   data_sample.gt_depth_map)


        if draw_pred and data_sample is not None:

            if 'pred_sem_seg' in data_sample:

                assert classes is not None, 'class information is ' \
                                            'not provided when ' \
                                            'visualizing semantic ' \
                                            'segmentation results.'
                pred_img_data = self._draw_sem_seg(image,
                                                   data_sample.pred_sem_seg,
                                                   classes, palette,
                                                   with_labels)


            if 'pred_depth_map' in data_sample:
                pred_img_data = pred_img_data if pred_img_data is not None \
                    else image
                pred_img_data = self._draw_depth_map(
                    pred_img_data, data_sample.pred_depth_map)


        if gt_img_data is not None and pred_img_data is not None:
            drawn_img = np.concatenate((gt_img_data, pred_img_data), axis=1)
        elif gt_img_data is not None:
            drawn_img = gt_img_data
        else:
            drawn_img = pred_img_data


        if show:
            self.show(drawn_img, win_name=name, wait_time=wait_time)


        if out_file is not None:
            mmcv.imwrite(mmcv.rgb2bgr(drawn_img), out_file)

        else:
            self.add_image(name, drawn_img, step)
