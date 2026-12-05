"""配准项目工具包（按职责分层，互不循环依赖）。

- :mod:`utils.device`       设备选择（GPU 优先，回退 CPU）与计时同步；
- :mod:`utils.checkpoints`  checkpoint 命名 / 查找 / 权重路径解析（纯标准库）；
- :mod:`utils.builders`     网络装配（build_pointnet / build_lk / 权重加载）；
- :mod:`utils.metrics`      评测指标（旋转/平移误差、Chamfer、Hausdorff）；
- :mod:`utils.transforms`   几何变换（SE(3) 随机真值、刚体变换施加）；
- :mod:`utils.data`         ModelNet40 数据集封装。

依赖方向：这些模块都不依赖 ``model``；只有 :mod:`utils.builders` 依赖 ``model``
（其余模块最多依赖 ``lie`` / ``torch`` / 标准库），因此不会出现「纯工具反向拉起模型」。
"""
