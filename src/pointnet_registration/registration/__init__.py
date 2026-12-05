"""点云配准包：PointNetLK 粗配准 + pypose ICP 精细配准。

所有算法/计算已下沉到 :mod:`model`；本包只负责编排，并复用
:mod:`model.pointnet_adapter` 兼容层统一 lk / yanx27 / pn2 / pn2_msg
四种特征网络风格（后两者为 PointNet++）。

建议直接使用子模块导入：
    from registration.pipeline import (
        PointCloudRegistrationPipeline,   # 粗配准 + 精配准 一体化流程
        iterative_fine,                   # 独立 pypose ICP 精配准（batch）
    )
"""
