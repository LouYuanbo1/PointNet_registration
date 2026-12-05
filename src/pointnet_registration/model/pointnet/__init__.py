"""经典 PointNet 编码器子包。

收纳两种传统 PointNet 特征网络实现，供 :mod:`model.pointnet_adapter` 兼容层选用：

- :mod:`model.pointnet.pointnet_lk_style`  PointNet_features（PointNetLK 论文原实现风格）
- :mod:`model.pointnet.pointnet_yanx27_style` PointNetEncoder（第三方精简版风格）

（PointNet++ 分层实现见 :mod:`model.pointnet2`。）
"""