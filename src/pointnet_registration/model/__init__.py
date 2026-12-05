"""配准网络模型包：PointNet 特征网络、PointNetLK 配准网络及其变体。

- :mod:`model.pointnet_adapter`   统一 PointNet 编码器兼容层（自动适配 lk / yanx27 / pn2 / pn2_msg）
- :mod:`model.pointnet`           经典 PointNet 编码器子包（pointnet_lk_style / pointnet_yanx27_style）
- :mod:`model.pointnet2`          分层 PointNet++ 编码器子包（统一 PointNetPP，区分 SSG / MSG）
- :mod:`model.pointnetlk`         PointNetLK 配准网络（忠实复刻论文实现）
- :mod:`model.pointnetlk_v2`      PointNetLK V2 优化版（向量化雅可比 + 逐样本收敛）

本包只负责「网络定义」，网络的装配由 :mod:`utils.builders` 完成。
"""