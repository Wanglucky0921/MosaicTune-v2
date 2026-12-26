# 文件功能：导出并注册本工程的本地语义分割可视化器。
# 主要用途：让默认运行时配置能够绘制分割真值、预测、深度图和类别文字。
# 使用方式：在 visualizer 配置中设置 `type='custom_SegLocalVisualizer'` 并配置所需 vis_backends。
# Copyright (c) OpenMMLab. All rights reserved.

from .visualizer import custom_SegLocalVisualizer


__all__ = ['custom_SegLocalVisualizer']
