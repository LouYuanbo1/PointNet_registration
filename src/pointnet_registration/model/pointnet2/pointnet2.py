"""PointNet++ 统一配准全局特征提取器。

将 SSG（单尺度）与 MSG（多尺度）两套结构合并为一个类，由 ``msg`` 布尔参数
区分，供 :mod:`model.pointnet_adapter` 兼容层使用（契约：输入 [B, 3, N] -> 特征 [B, K]）。

原 :class:`pointnet2_cls_ssg.PointNetPP` 与 :class:`pointnet2_cls_msg.PointNetPPMsg`
的 ``forward`` 完全一致，仅 ``__init__`` 中选用的 set abstraction 算子及
``in_channel`` 约定不同，因此在此统一：
- ``msg=False``（SSG）：sa1/sa2 用 :class:`PointNetSetAbstraction`，
  ``in_channel`` 为「含坐标的总通道数」（无法线时为 3）。
- ``msg=True``（MSG）：sa1/sa2 用 :class:`PointNetSetAbstractionMsg`，
  ``in_channel`` 为「除坐标外的额外通道数」（无法线时为 0），算子内部自动 +3 拼接 xyz。
- 两路最终都用 group_all 的 :class:`PointNetSetAbstraction` 汇聚成全局特征，
  输出 [B, 1024]。

对 ``nsample`` 做安全下夹取，保证点数 N < nsample 时 query_ball_point 不会形状出错。
"""

from torch import nn

from .pointnet2_utils import PointNetSetAbstraction, PointNetSetAbstractionMsg


class PointNetPP(nn.Module):
    """统一 PointNet++ 配准全局特征提取器（SSG / MSG 两用）。

    - 输入：xyz [B, C, N]（C=3，坐标通道在前）；
    - 输出：全局特征 [B, K]（K=1024），直接供给 PointNetLK。

    Args:
        num_points: 输入点云预设点数，用于自适应收缩最远点采样规模。
        normal_channel: 是否带法线通道（配准只用 xyz，默认 False）。
        msg: True 使用 MSG 多尺度，False 使用 SSG 单尺度。
    """

    def __init__(self, num_points=1024, normal_channel=False, msg=False):
        super().__init__()
        self.normal_channel = normal_channel
        self.msg = msg

        # [2026-11 新增] 记录构造时的预设点数，供 forward 的「N < npoint」提示使用。
        # 它只是普通属性（不是 Parameter / buffer），不参与计算，也不进 state_dict。
        self.num_points = num_points
        self._small_n_warned = False

        # 自适应最远点采样规模：保证 npoint <= 实际输入点数。
        # [2026-11 修改] 原实现（保留备查）：
        #     n1 = min(512, num_points)
        # 问题：输入 512 点时 npoint 仍是 512（等于全部点都采），于是把
        #   --num_points 从 1024 降到 512 完全不减少 FPS 的迭代次数（FPS 是
        #   512 次串行迭代，launch-latency 受限），调参时表现为"降点数不提速"。
        # 改为按输入点数的一半采样（上限仍是 512），让 num_points 真正线性
        # 影响 FPS 规模：
        #     1024 -> 512（与官方 SSG 设置、修改前行为完全一致）
        #      512 -> 256    256 -> 128    128 -> 64
        n1 = min(512, max(1, num_points // 2))
        n2 = min(128, n1)

        if msg:
            # MSG：in_channel 为「除坐标外额外通道数」，内部会自动 +3 拼接 xyz。
            in_channel = 3 if normal_channel else 0
            # 各层查询点来自上一层采样结果，nsample 不得超过该层实际可用点数。
            sa1_nsample = [min(s, num_points) for s in (16, 32, 128)]
            sa2_nsample = [min(s, n1) for s in (32, 64, 128)]
            self.sa1 = PointNetSetAbstractionMsg(
                n1,
                [0.1, 0.2, 0.4],
                sa1_nsample,
                in_channel,
                [[32, 32, 64], [64, 64, 128], [64, 96, 128]],
            )
            self.sa2 = PointNetSetAbstractionMsg(
                n2,
                [0.2, 0.4, 0.8],
                sa2_nsample,
                320,
                [[64, 64, 128], [128, 128, 256], [128, 128, 256]],
            )
            sa3_in = 640 + 3
        else:
            # SSG：in_channel 为「含坐标的总通道数」（无法线时 3）。
            in_channel = 6 if normal_channel else 3
            # [2026-11 修复] 原有潜在缺陷：SSG 分支把 nsample 写死为 32/64，
            #   没有做「点数 < nsample」的下夹取（本文件顶部 docstring 声称做了，
            #   实际只对 MSG 分支做了）。当某层实际点数少于 nsample 时，
            #   query_ball_point 里 sort 后的张量长度不足 nsample，
            #   而 group_first 仍按 nsample 展开，触发：
            #     IndexError: The shape of the mask [B, S, K] at index 2 does not
            #     match the shape of the indexed tensor [B, S, nsample] at index 2
            #   过去 num_points>=128 时 n1/n2 都 >=64，恰好躲过；N<64 以及
            #   当前的 npoint=num_points//2 方案都会踩到。这里按「该层可用点数」
            #   夹取：sa1 作用在 N 点上，sa2 作用在 n1 点上。
            #   num_points=1024 时仍为 32/64，与官方 SSG 完全一致。
            self.sa1 = PointNetSetAbstraction(
                npoint=n1,
                radius=0.2,
                nsample=min(32, num_points),
                in_channel=in_channel,
                mlp=[64, 64, 128],
                group_all=False,
            )
            self.sa2 = PointNetSetAbstraction(
                npoint=n2,
                radius=0.4,
                nsample=min(64, n1),
                in_channel=128 + 3,
                mlp=[128, 128, 256],
                group_all=False,
            )
            sa3_in = 256 + 3

        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channel=sa3_in,
            mlp=[256, 512, 1024],
            group_all=True,
        )

    def forward(self, xyz):
        # ==================================================================
        # [2026-11 新增·结构提示] npoint 由构造参数 num_points 锁定，forward 不会
        # 随输入点数自适应。若实际 N < sa1.npoint，farthest_point_sample 会重复
        # 选点（不报错，但中心点重复、特征退化）。这里只打印一次提示，不改变计算。
        # 需要严格匹配时：PointNetPP(num_points=N) / build_pointnet(..., num_points=N)。
        # ==================================================================
        if not self._small_n_warned and xyz.shape[-1] < self.sa1.npoint:
            print(
                f"[警告] PointNet++ 输入点数 N={xyz.shape[-1]} < sa1.npoint="
                f"{self.sa1.npoint}：FPS 会重复选点。建议按实际点数构造"
                f"（PointNetPP(num_points={xyz.shape[-1]}) 或 "
                f"build_pointnet(..., num_points={xyz.shape[-1]})）。"
            )
            self._small_n_warned = True

        B, _C, _N = xyz.shape
        if self.normal_channel:
            norm = xyz[:, 3:, :]
            xyz = xyz[:, :3, :]
        else:
            norm = None
        l1_xyz, l1_points = self.sa1(xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        _l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        # l3_points: [B, 1024, 1] -> 全局特征 [B, 1024]
        return l3_points.view(B, l3_points.shape[1])
