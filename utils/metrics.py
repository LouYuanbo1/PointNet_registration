"""配准评测指标：旋转/平移误差、Chamfer / Hausdorff 距离。

这些都是纯张量计算，与模型、脚本解耦；train / benchmark / example 共用同一份
实现（此前旋转误差在三个脚本里各写了一遍，且三份实现细节还不一致）。
"""

from __future__ import annotations

import torch
from torch import Tensor


def rotation_error(R_gt: Tensor, R_est: Tensor) -> Tensor:
    """旋转角误差（度）。

    Args:
        R_gt:  真值旋转，形状 (3, 3) 或 (B, 3, 3)。
        R_est: 估计旋转，形状与 R_gt 一致。

    Returns:
        角度误差（度）：输入为 (B, 3, 3) 时返回 (B,)，输入为 (3, 3) 时返回标量张量。
        用 ``rad2deg(arccos((tr(R_est @ R_gt.T) - 1) / 2))`` 计算，先 clamp 防越界。
    """
    M = R_est @ R_gt.transpose(-1, -2)
    cos = torch.clamp(
        (torch.diagonal(M, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) / 2.0, -1.0, 1.0)
    return torch.rad2deg(torch.acos(cos))


def translation_error(t_gt: Tensor, t_est: Tensor) -> Tensor:
    """平移误差 ``||t_gt - t_est||``，支持 (3,) 或 (B, 3)，输出标量 / (B,)。"""
    return (t_gt - t_est).norm(dim=-1)


def chamfer_distance(src: Tensor, tgt: Tensor) -> Tensor:
    """对称 Chamfer 距离（平均最近邻欧氏距离），支持批量。

    Args:
        src / tgt: (B, N, 3)。

    Returns:
        (B,) 的对称 Chamfer 距离（已开方）。
    """
    res = []
    for b in range(src.shape[0]):
        s, t = src[b], tgt[b]                     # (N, 3)
        d_ss = (s.unsqueeze(1) - t.unsqueeze(0)).pow(2).sum(-1)  # (N, N)
        min_st = d_ss.min(dim=1).values           # 每点在 t 最近邻平方距离
        min_ts = d_ss.min(dim=0).values           # 每点在 s 最近邻平方距离
        cham = (min_st.mean() + min_ts.mean()) / 2.0
        res.append(cham.clamp(min=0.0).sqrt())
    return torch.stack(res)


def hausdorff_distance(src: Tensor, tgt: Tensor) -> Tensor:
    """双向 Hausdorff 距离（各方向最大最近邻距离，取较大者），支持批量。

    Args:
        src / tgt: (B, N, 3)。

    Returns:
        (B,) 的 Hausdorff 距离（欧氏距离，已开方）。
    """
    res = []
    for b in range(src.shape[0]):
        s, t = src[b], tgt[b]
        d = (s.unsqueeze(1) - t.unsqueeze(0)).pow(2).sum(-1)
        h1 = d.min(dim=1).values.max()            # 从 s 到 t
        h2 = d.min(dim=0).values.max()            # 从 t 到 s
        res.append(torch.maximum(h1, h2).clamp(min=0.0).sqrt())
    return torch.stack(res)
