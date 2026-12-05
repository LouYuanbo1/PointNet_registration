"""PointNet++ 分层特征网络实现包。

- :mod:`model.pointnet2.pointnet2_utils`  底层算子（最远点采样、球查询、set abstraction）
- :mod:`model.pointnet2.pointnet2_cls_ssg` SSG 单尺度分类网络 + :class:`PointNetPP` 配准特征提取器
- :mod:`model.pointnet2.pointnet2_cls_msg` MSG 多尺度分类网络 + :class:`PointNetPPMsg` 配准特征提取器

配准所用类（供 :mod:`model.pointnet_adapter` 兼容层使用）：
- :class:`pointnet2_cls_ssg.PointNetPP`
- :class:`pointnet2_cls_msg.PointNetPPMsg`

.. note::
   [2026-11 描述修正] 上面两行是早期写法，为避免改动原始文档表述此处保留；
   这两个「配准专用类」因属引用的原始实现，已在各自文件中注释保留（未删除）。
   实际配准统一使用 :class:`model.pointnet2.pointnet2.PointNetPP`，
   由构造参数 ``msg`` 区分 SSG（False）/ MSG（True）。
"""