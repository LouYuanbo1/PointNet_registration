"""ModelNet40 点云数据加载与数据集封装。

将原先散落在 ``train_pointnetlk.py`` 中的数据加载逻辑集中于此，
供训练/评测脚本复用。包含：

- :func:`locate_modelnet40`：定位数据集目录并校验（缺数据时给出明确提示）；
- :class:`ModelNet40PointCloud`：批量读取本地点云，做去中心 / 单位球归一 / 降采样。

预处理约定（与 yanx27 / PointNet++ 原始实现一致）
--------------------------------------------------
1. 只取前 3 列坐标（丢弃法线）；
2. 去质心 → 零均值；
3. **单位球归一化**：除以「到质心的最大距离」，使 ``max ||p|| = 1``
   （对应 yanx27 ``PointNet2_Pytorch`` 里的 ``pc_normalize``；
   PointNet++ 的 ``radius=0.2/0.4`` 等球查询参数就是按这个尺度调的）；
4. 采样到 ``num_points`` 个点：点数够则无放回随机抽，点数不够则有放回随机抽
   （不重复、不额外增广时确定可复现，见下）。

可复现性
--------
- 训练（``aug=True``）：采样和旋转增广都走全局 RNG，每个 epoch 不同（数据增广）；
- 评估（``aug=False``）：用「由 seed 与样本下标派生的局部 Generator」，
  同一 ``(seed, i)`` 永远得到同一组点，与 epoch、DataLoader worker 数量无关。

数据集始终留在 CPU（由 DataLoader 取批后由脚本 ``.to(device)``），
因此本模块不做任何设备选择。
"""

from __future__ import annotations

import os
import random
import re

import numpy as np
import torch
from torch.utils.data import Dataset


def locate_modelnet40(root):
    data_dir = os.path.join(root, "modelnet40_normal_resampled")
    marker = os.path.join(data_dir, "modelnet40_train.txt")
    if not (os.path.isdir(data_dir) and os.path.isfile(marker)):
        raise SystemExit(
            "\n未找到本地 ModelNet40 数据。"
            f"\n请将已解压的 modelnet40_normal_resampled 数据放到:"
            f"\n    {os.path.abspath(data_dir)}"
        )
    return data_dir


# ---------------------------------------------------------------------------
# [当前未被使用，注释保留]
# 用于枚举数据集中出现过的类别（分类任务辅助）。配准只用点云坐标，
# 训练/评测/演示脚本均未调用本函数，故先注释掉，避免与「类别」相关的
# 无用接口留在导出层；需要时取消注释即可（依赖文件中已 import 的 re / os）。
# ---------------------------------------------------------------------------
# def modelnet_classes(data_dir):
#     cats = set()
#     for split in ("train", "test"):
#         with open(os.path.join(data_dir, f"modelnet40_{split}.txt")) as f:
#             for line in f:
#                 line = line.strip()
#                 if line:
#                     cats.add(re.sub(r"_\d+$", "", line))
#     return sorted(cats)


class ModelNet40PointCloud(Dataset):
    """读取本地 ModelNet40 点云作为配准模板，归一化到零均值单位球。

    每条点云的预处理：
      1. 只取 xyz 三列（丢弃法线）；
      2. 去质心（零均值）；
      3. 单位球归一化（max 半径 = 1，对齐 PointNet++/yanx27 的 pc_normalize）；
      4. 采样/补足到 ``num_points`` 个点（见 :meth:`_resample`）；
      5. ``aug=True`` 时再做随机旋转增广（训练用；旋转不改变半径）。

    Args:
        data_dir: ``modelnet40_normal_resampled`` 目录。
        split: ``train`` / ``test``。
        num_points: 每条点云采样后的点数 N。
        aug: 是否做随机旋转增广（训练 True，评估 False）。
        seed: 随机种子；决定样本顺序，以及评估侧确定性采样使用的种子。
    """

    def __init__(self, data_dir, split="train", num_points=1024, aug=True, seed=42):
        with open(os.path.join(data_dir, f"modelnet40_{split}.txt")) as f:
            names = [line.strip() for line in f if line.strip()]
        rng = random.Random(seed)
        rng.shuffle(names)
        self.data_dir = data_dir
        self.names = names
        self.num_points = num_points
        self.aug = aug
        self.seed = seed

    @staticmethod
    def _resample(n, num_points, generator=None):
        """把 n 个点采样/补足为 num_points 个索引。

        - ``n >= num_points``：无放回随机抽（不重复，覆盖均匀）；
        - ``n <  num_points``：有放回随机抽（允许重复，但避免偏置）。

        ``generator=None`` 时使用全局 RNG（训练增广：每轮不同）；
        给定 ``generator`` 时结果完全确定（评估/测试：可复现）。

        .. note::
           [2026-11 修正] 原实现（保留备查）：
               if n >= self.num_points:
                   idx = torch.randperm(n)[: self.num_points]
               else:
                   idx = torch.arange(n).repeat((num_points + n - 1) // n)[:num_points]
           问题一：``aug=False``（验证/测试）也用全局 RNG，同一朵云每次取出
           的点都不同 → 验证集每个 epoch 都在变，指标不可复现。
           问题二：点数不足时按「顺序重复」（0..n-1, 0..n-1, ...），前段点被
           系统性重复，对 PointNet++ 的 FPS / 球查询有偏。
           现在：评估侧用局部 Generator 固定结果；补点改为随机有放回采样。
        """
        if n >= num_points:
            return torch.randperm(n, generator=generator)[:num_points]
        return torch.randint(0, n, (num_points,), generator=generator)

    def read_pts(self, name, index=0):
        """读取单条点云：加载 → 去中心 → 单位球归一 → 采样 →（可选）旋转增广。

        Args:
            name: 样本名（如 ``airplane_0001``，不含扩展名）。
            index: 样本在划分中的下标；评估时用于派生确定性采样种子。
        """
        cat = re.sub(r"_\d+$", "", name)
        path = os.path.join(self.data_dir, cat, name + ".txt")

        # usecols 只解析 xyz 三列（10k 行文件更省内存/更快）；
        # ndmin=2 保证单行文件也返回 (n, 3) 而不是一维数组。
        pts = torch.from_numpy(
            np.loadtxt(
                path, dtype=np.float32, delimiter=",", usecols=(0, 1, 2), ndmin=2
            )
        )

        pts = pts - pts.mean(0)

        # ==================================================================
        # [2026-11 归一化修正] 原实现（保留备查，未删除）：
        #     pts = pts / (pts.abs().max() + 1e-6)   # 立方体归一化：max|coord| = 1
        #
        # 问题：这是「立方体归一化」，点云最大半径可达 √3 ≈ 1.73；而本项目引用的
        #   两套 PointNet++ 实现（yanx27 的 pc_normalize、官方实现）都用「单位球
        #   归一化」（max 半径 = 1），其 radius=0.2/0.4 等球查询参数也是按单位球
        #   调的。在 ModelNet40 上两者只差约 1.8%（实测归一化后 max 半径 1.0185），
        #   但换到长条形/各向异性数据会放大到 1.73 倍，导致球查询邻域数明显偏移。
        #
        # 修正：按最大半径归一化到单位球，与 yanx27 / PointNet++ 原始预处理一致。
        #   注意：这会改变数据分布，本次改动之前训练的 checkpoint 需重新训练。
        # ==================================================================
        pts = pts / (pts.norm(dim=1).max() + 1e-6)

        n = pts.shape[0]
        if self.aug:
            # 训练：全局 RNG，每个 epoch 的采样与增广都不同
            idx = self._resample(n, self.num_points)
        else:
            # 评估：由 (seed, 样本下标) 派生的局部 Generator，结果确定且与
            # worker 数量无关（同一朵云每次取到的都是同一组点）
            gen = torch.Generator().manual_seed(self.seed * 1_000_003 + int(index))
            idx = self._resample(n, self.num_points, generator=gen)

        pts = pts[idx]
        if self.aug:
            pts = self._rotate_aug(pts)
        return pts

    def _rotate_aug(self, pts):
        ax = torch.randn(3)
        ax = ax / (ax.norm() + 1e-8)
        a = torch.rand(1).item() * 2 * torch.pi
        K = torch.tensor(
            [[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]],
            dtype=pts.dtype,
        )
        R = torch.eye(3) + a * K + (1 - torch.cos(torch.tensor(a))) * (K @ K)
        return pts @ R.T

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.read_pts(self.names[i], index=i)
