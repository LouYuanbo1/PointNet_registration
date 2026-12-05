from torch import nn

from .pointnet2_utils import PointNetSetAbstraction


class get_model(nn.Module):
    def __init__(self, num_class, normal_channel=True):
        super().__init__()
        in_channel = 6 if normal_channel else 3
        self.normal_channel = normal_channel
        self.sa1 = PointNetSetAbstraction(
            npoint=512,
            radius=0.2,
            nsample=32,
            in_channel=in_channel,
            mlp=[64, 64, 128],
            group_all=False,
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128,
            radius=0.4,
            nsample=64,
            in_channel=128 + 3,
            mlp=[128, 128, 256],
            group_all=False,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channel=256 + 3,
            mlp=[256, 512, 1024],
            group_all=True,
        )
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.4)
        self.fc3 = nn.Linear(256, num_class)

    def forward(self, xyz):
        B, _, _ = xyz.shape
        if self.normal_channel:
            norm = xyz[:, 3:, :]
            xyz = xyz[:, :3, :]
        else:
            norm = None
        l1_xyz, l1_points = self.sa1(xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        _l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 1024)
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        x = self.fc3(x)
        x = F.log_softmax(x, -1)

        return x, l3_points


class get_loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, trans_feat):
        total_loss = F.nll_loss(pred, target)

        return total_loss


# ============================================================
# [已被 pointnet2.py 统一类取代]
#
# 下方这段「配准专用全局特征提取器（SSG）」已迁移合并到
# pointnet2.py 的统一类 :class:`PointNetPP`：
#   msg=False 即等价于此处的 SSG 单尺度版本。
# 原分类实现 get_model / get_loss 保留不动（保持原实现完整）。
# 这里不再需要分类头（fc1/bn1/fc2/bn2/fc3、log_softmax、num_class），
# 因此这段旧类已注释，配准现由 pointnet_adapter.py 兼容层统一接入
#   [2026-11 修正] 原句此处写作「pointnet.py」：该文件已重组为 model/pointnet/
#   子包 + model/pointnet_adapter.py 兼容层，实际入口是后者（行为不变，仅文件名更新）：
#   STYLE_PN2 -> pointnet2.PointNetPP(msg=False)
# ============================================================
# class PointNetPP(nn.Module):
#     """配准用 PointNet++ 全局特征提取器（SSG）。

#     - 输入：xyz  [B, C, N]（C=3，坐标通道在前）；
#     - 输出：全局特征 [B, K]（K=1024），直接供给 PointNetLK。
#     """

#     def __init__(self, num_points=1024, normal_channel=False):
#         super(PointNetPP, self).__init__()
#         self.normal_channel = normal_channel
#         in_channel = 6 if normal_channel else 3

#         # 自适应最远点采样规模：确保 npoint <= 实际输入点数
#         n1 = min(512, num_points)
#         n2 = min(128, n1)

#         self.sa1 = PointNetSetAbstraction(npoint=n1, radius=0.2, nsample=32, in_channel=in_channel, mlp=[64, 64, 128], group_all=False)
#         self.sa2 = PointNetSetAbstraction(npoint=n2, radius=0.4, nsample=64, in_channel=128 + 3, mlp=[128, 128, 256], group_all=False)
#         self.sa3 = PointNetSetAbstraction(npoint=None, radius=None, nsample=None, in_channel=256 + 3, mlp=[256, 512, 1024], group_all=True)

#     def forward(self, xyz):
#         B, C, N = xyz.shape
#         if self.normal_channel:
#             norm = xyz[:, 3:, :]
#             xyz = xyz[:, :3, :]
#         else:
#             norm = None
#         l1_xyz, l1_points = self.sa1(xyz, norm)
#         l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
#         l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
#         # l3_points: [B, 1024, 1] -> 全局特征 [B, 1024]
#         return l3_points.view(B, l3_points.shape[1])
