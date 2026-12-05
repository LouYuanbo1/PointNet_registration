"""批量评测：粗配准（PointNetLK / PointNetLKV2）+ pypose ICP，对比三种策略。

一句话：在同一批点云、同一组真值变换上同时跑 A/B/C 三种配准策略，打印耗时、精度、
点云贴合度与收敛率，用来回答「粗配准到底有没有用、值不值得多花这份时间」。

三种策略（同一批数据、同一组真值 igt）
--------------------------------------
  A) 仅粗配准        只用 PointNetLK / PointNetLKV2 估计位姿（不接 ICP）
  B) 仅 ICP          单位阵初值，直接跑 pypose 的 batch ICP（批维并行）
  C) 粗配准 + ICP    先 A 得到初值，再交给 ICP 精配准（完整流水线）

数据与真值
----------
  - 数据：<root>/modelnet40_normal_resampled 下的真实点云（读盘后去中心/归一/
    降采样到 --num-points）。
  - 真值：对每个样本采样一个 SE(3) twist（幅度由 --mag 控制）得到 igt，
    目标点云 p1 = igt · p0。
  - 可复现：先 torch.manual_seed(42) 选样本，再一次性生成 n 个 igt 并按 batch 切片，
    因此同一批样本的真值与 --batch 大小无关。

输出指标（逐样本求值后取「均值 ± 标准差」）
--------------------------------------------
  耗时(s/样本)   整批 wall 时间 / B；CUDA 下计时前后都会 synchronize
  旋转误差(°)    arccos((tr(R_est · R_gtᵀ) − 1) / 2) 转成角度，越小越好
  平移误差       ||t_est − t_gt||；点云已去中心，该值通常很小，判别力弱
  RMSE           ICP 最终最近邻均方根误差；「仅粗配准」列恒为 0（无意义）
  Hausdorff      双向最大最近邻距离 max(max_a min_b d, max_b min_a d)
  Chamfer        对称平均最近邻距离（两个方向的均值）
  收敛率         A：LK 实际迭代轮数 < 上限（提前退出即视为收敛）；
                 B/C：pypose ICP 的 converged 标记（已是批级张量）
  Hausdorff / Chamfer 都是在「配准后的源点云 vs 目标点云」上算的，越小越贴合。

参数详解
--------
权重与模型
  --weights PATH
      默认 无（随机初始化，只能验证流程，数值没有参考价值）。
      支持通配符，如 "checkpoints/pointnetlkv2_pn2_*.pt"，规则：
        · 文件存在且不含 * → 直接加载；
        · 含 * 或路径不存在 → 按 --version/--style 在对应目录（没有目录则用
          <项目>/checkpoints）找最新的特征权重，优先非 _opt 的文件；
        · 不传 → 不加载（不会自动去找权重）。
      权重内若带 style 元信息，会与 --style 校验，不一致直接报错。
  --version {lk,v2}   默认 v2
      决定「粗配准网络」：v2 = PointNetLKV2（向量化雅可比），
      lk = PointNetLK（论文原实现复刻）。注意它不影响特征主干。
  --style {lk,yanx27,pn2,pn2_msg}   默认 lk
      特征主干：lk / yanx27 为经典 PointNet，pn2 / pn2_msg 为 PointNet++（SSG / MSG）。
      必须与权重文件的 style 一致；不同主干的结果不可直接横向比较。

数据
  --root PATH           默认 ./data    数据根目录（其下需有 modelnet40_normal_resampled）
  --split {train,test}  默认 test      用哪个划分做评测
  --num-samples INT     默认 64        参与评测的样本数（从划分内随机取，seed 固定）
  --num-points INT      默认 1024      每个点云的点数 N（PointNet++ 的采样规模也由它决定）
  --batch INT           默认 8         批大小；只影响显存与速度，不影响样本集合与真值

难度与迭代
  --mag FLOAT            默认 1.0    真值 twist 幅度（弧度）：0.3 简单、1.0 论文默认、≥1.5 很难
  --max-coarse-iter INT  默认 10     粗配准迭代上限（LK 前向次数 ≈ 该值 + 1）
  --max-icp-iter INT     默认 50     ICP 迭代上限
  --relative-rmse-thr    默认 5e-3   ICP 相对 RMSE 收敛阈值，越大越容易判为收敛

常用命令
--------
  # 第一次跑：不加载权重，只验证流程能通（数值无意义）
  python scripts/benchmark_registration.py --num-samples 16 --batch 4

  # 评测训练好的 v2 + lk 权重（自动取最新）
  python scripts/benchmark_registration.py --weights "checkpoints/pointnetlkv2_lk_*.pt"

  # 评测 v2 + PointNet++（SSG）权重
  python scripts/benchmark_registration.py --style pn2 \
      --weights "checkpoints/pointnetlkv2_pn2_*.pt" --num-samples 64

  # 更难的配准任务（更大扰动）
  python scripts/benchmark_registration.py --mag 1.5 --num-samples 64

  # 想更快：减少点数与样本数
  python scripts/benchmark_registration.py --num-points 512 --num-samples 32

注意事项
--------
1. 设备：自动 GPU 优先、无 GPU 回退 CPU；pypose ICP 为纯 torch 实现，直接运行在
   输入设备上，无需编译 CUDA 扩展。
2. Hausdorff / Chamfer 是逐样本 O(N²) 的暴力最近邻，--num-points 越大越慢；
   批量评测建议先用 512/1024 点、32~128 个样本。
3. 「仅粗配准」的 RMSE 恒为 0（它没有 ICP 的最近邻误差），请以旋转误差 /
   Hausdorff / Chamfer 判断好坏；「平移误差」因点云已去中心而普遍很小。
4. 收敛率只表示「迭代是否提前停止」，不代表精度；精度看误差列。
5. A 的收敛判定是「LK 迭代次数 < 上限」，不是严格的几何收敛判据。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pointnet_registration.registration.pipeline import (
    PointCloudRegistrationPipeline,
    iterative_fine,
)
from pointnet_registration.utils.builders import (
    STYLE_CHOICES,
    build_pointnet,
)
from pointnet_registration.utils.checkpoints import (
    resolve_weights,
    version_arg,
)
from pointnet_registration.utils.data import (
    ModelNet40PointCloud,
    locate_modelnet40,
)
from pointnet_registration.utils.device import (
    get_default_device,
    sync_device,
)
from pointnet_registration.utils.metrics import (
    chamfer_distance,
    hausdorff_distance,
    rotation_error,
    translation_error,
)
from pointnet_registration.utils.transforms import (
    apply_rt,
    random_igt_twist,
)


@torch.no_grad()
def evaluate_batch(
    pipe,
    data_dir: str,
    split: str,
    num_points: int,
    batch: int,
    num_samples: int,
    mag: float,
    max_icp_iter: int,
    relative_rmse_thr: float,
    device: str,
) -> tuple[dict, dict, dict]:
    """对一批随机生成的配准任务，同时跑 仅粗配准 / 仅ICP / 粗配准+ICP，汇总指标。"""
    ds = ModelNet40PointCloud(
        data_dir, split=split, num_points=num_points, aug=False, seed=42
    )
    n = min(num_samples, len(ds))
    idx = torch.randperm(len(ds))[:n]
    samples = torch.stack([ds[int(i)] for i in idx]).to(device)  # (n,N,3)

    # 统一探针：测量三种策略的时间、位姿误差、Hausdorff、Chamfer
    keys = ["time", "rot_err", "trans_err", "rmse", "haus", "cham"]
    agg_a = {k: [] for k in keys}  # 粗配准 + ICP
    agg_b = {k: [] for k in keys}  # 仅 ICP
    agg_lk = {k: [] for k in keys}  # 仅粗配准
    icp_b_conv = []
    icp_a_conv = []
    lk_conv = []

    # 一次性预生成全部 n 个随机扰动，再在循环内按 batch 切片，
    # 保证 samples[i] 始终配同一个 igt[i]，与 batch 大小无关（可复现）。
    igt_all = random_igt_twist(n, mag=mag, mag_randomly=True, device=device)  # (n,4,4)
    for st in range(0, n, batch):
        p0 = samples[st : st + batch]  # (B,N,3)
        B = p0.shape[0]
        # 原方法：每批重新随机生成扰动，结果依赖 batch（batch 越大越偏移随机流），已弃用以保可复现。
        # igt = random_igt_twist(B, mag=mag, mag_randomly=True, device=device)
        igt = igt_all[st : st + batch]  # (B,4,4) = 对应当前 batch 的扰动真值
        p1 = apply_rt(p0, igt)  # 目标点云

        R_gt = igt[:, :3, :3]
        t_gt = igt[:, :3, 3]

        # ---- A) 粗配准 + ICP 精配准 ----
        sync_device(device)
        t0 = time.perf_counter()
        out = pipe.register(
            p0,
            p1,
            max_icp_iter=max_icp_iter,
            relative_rmse_thr=relative_rmse_thr,
            estimate_scale=False,
            verbose=False,
        )
        sync_device(device)
        tA = time.perf_counter() - t0
        XtA = out["Xt"].to(p0.dtype)
        agg_a["time"].append(np.full(B, tA / B))
        agg_a["rot_err"].append(
            rotation_error(R_gt, out["R_fine"].float()).cpu().numpy()
        )
        agg_a["trans_err"].append(
            translation_error(t_gt, out["T_fine"].float()).cpu().numpy()
        )
        agg_a["rmse"].append(np.asarray(out["rmse"].cpu().numpy()).reshape(-1))
        agg_a["haus"].append(hausdorff_distance(XtA, p1).cpu().numpy())
        agg_a["cham"].append(chamfer_distance(XtA, p1).cpu().numpy())
        icp_a_conv.append(out["converged"])

        # ---- B) 仅 ICP（单位阵初值）----
        sync_device(device)
        t0 = time.perf_counter()
        sol = iterative_fine(
            p0,
            p1,
            max_iterations=max_icp_iter,
            relative_rmse_thr=relative_rmse_thr,
            estimate_scale=False,
            verbose=False,
        )
        sync_device(device)
        tB = time.perf_counter() - t0
        XtB = sol["Xt"].to(p0.dtype)
        agg_b["time"].append(np.full(B, tB / B))
        agg_b["rot_err"].append(rotation_error(R_gt, sol["R"].float()).cpu().numpy())
        agg_b["trans_err"].append(
            translation_error(t_gt, sol["T"].float()).cpu().numpy()
        )
        agg_b["rmse"].append(np.asarray(sol["rmse"].cpu().numpy()).reshape(-1))
        agg_b["haus"].append(hausdorff_distance(XtB, p1).cpu().numpy())
        agg_b["cham"].append(chamfer_distance(XtB, p1).cpu().numpy())
        icp_b_conv.append(sol["converged"])

        # ---- C) 仅粗配准 ----
        sync_device(device)
        t0 = time.perf_counter()
        R_lk, T_lk, _ = pipe._coarse(p0, p1)
        sync_device(device)
        tL = time.perf_counter() - t0
        XtL = torch.matmul(p0, R_lk.transpose(1, 2)) + T_lk.unsqueeze(1)
        agg_lk["time"].append(np.full(B, tL / B))
        agg_lk["rot_err"].append(rotation_error(R_gt, R_lk.float()).cpu().numpy())
        agg_lk["trans_err"].append(translation_error(t_gt, T_lk.float()).cpu().numpy())
        agg_lk["rmse"].append(np.zeros(B))
        agg_lk["haus"].append(hausdorff_distance(XtL, p1).cpu().numpy())
        agg_lk["cham"].append(chamfer_distance(XtL, p1).cpu().numpy())
        # 粗配准收敛判据：实际迭代轮数 < 上限（提前退出即视为收敛）
        lk_conv.append(bool(pipe.lk.itr < pipe.max_coarse_iter))

    def _finalize(agg):
        return {k: np.concatenate(v) for k, v in agg.items()}

    out_a = _finalize(agg_a)
    out_b = _finalize(agg_b)
    out_lk = _finalize(agg_lk)
    out_a["conv"] = icp_a_conv
    out_b["conv"] = icp_b_conv
    out_lk["conv"] = lk_conv
    return out_a, out_b, out_lk


def _match_conv(conv) -> list[bool]:
    """把 ICP converged 结果展开为逐样本 bool 列表。"""
    out = []
    for c in conv:
        if isinstance(c, torch.Tensor):
            out += c.flatten().tolist()
        elif isinstance(c, list):
            for x in c:
                out.append(bool(x))
    return [bool(x) for x in out]


def _mean_std(a: np.ndarray) -> str:
    return f"{a.mean():.4f}±{a.std():.4f}"


def main() -> None:
    p = argparse.ArgumentParser(description="批量评测 粗配准+ICP vs 仅ICP")
    p.add_argument(
        "--weights",
        default=None,
        help="训练好的特征权重 .pt（支持通配符）；给通配符或路径不存在时"
        "按 --version/--style 自动取最新匹配",
    )
    p.add_argument(
        "--version",
        type=version_arg,
        choices=["lk", "v2"],
        default="v2",
        help="粗配准网络版本：v2=PointNetLKV2（默认），lk=PointNetLK；"
        "也接受 pointnetlk / pointnetlkv2",
    )
    p.add_argument(
        "--style",
        choices=STYLE_CHOICES,
        default="lk",
        help="底层 PointNet 类型：lk/yanx27/pn2/pn2_msg（默认 lk，pn2 系列为 PointNet++）",
    )
    p.add_argument("--root", type=str, default="./data")
    p.add_argument("--split", choices=["train", "test"], default="test")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--num-samples", type=int, default=64)
    p.add_argument("--num-points", type=int, default=1024)
    p.add_argument("--mag", type=float, default=1.0, help="官方式 SE(3) 扰动幅度(弧度)")
    p.add_argument("--max-coarse-iter", type=int, default=10)
    p.add_argument("--max-icp-iter", type=int, default=50)
    p.add_argument("--relative-rmse-thr", type=float, default=5.0e-3)
    args = p.parse_args()

    torch.manual_seed(42)
    device = get_default_device()
    print(f"设备: {device}   配准模型: {args.version}    PointNet 类型: {args.style}")

    # 解析 --weights（支持通配符；路径不存在时按 version+style 取最新匹配）
    weights = resolve_weights(args.weights, args.version, args.style)
    print(f"权重: {weights or '（未加载，粗配准用随机初始化）'}")

    # 只构造特征主干；粗配准网络（lk / v2）由流水线按 --version 组装
    net = build_pointnet(
        style=args.style, pre_weights=weights, device=device, num_points=args.num_points
    )
    net.eval()
    pipe = PointCloudRegistrationPipeline(
        net,
        version=args.version,
        max_coarse_iter=args.max_coarse_iter,
        coarse_xtol=1.0e-7,
    )

    data_dir = locate_modelnet40(args.root)

    out_a, out_b, out_lk = evaluate_batch(
        pipe,
        data_dir,
        args.split,
        args.num_points,
        args.batch,
        args.num_samples,
        args.mag,
        args.max_icp_iter,
        args.relative_rmse_thr,
        device,
    )

    conv_a = _match_conv(out_a["conv"])  # 粗配准 + ICP 的 ICP 收敛
    conv_b = _match_conv(out_b["conv"])  # 仅 ICP 的收敛
    conv_lk = _match_conv(out_lk["conv"])  # 仅粗配准的收敛
    na, nb, nlk = len(out_a["rot_err"]), len(out_b["rot_err"]), len(out_lk["rot_err"])

    print("=" * 96)
    print("配准评测结果（数值格式: 均值 ± 标准差）")
    print("=" * 96)
    _keys = ["time", "rot_err", "trans_err", "haus", "cham"]
    _colnames = ["耗时(s/样本)", "旋转误差(°)", "平移误差", "Hausdorff", "Chamfer"]
    print(f"{'策略':<20}" + "\t".join(_colnames))
    coarse_name = "PointNetLKV2" if args.version == "v2" else "PointNetLK"
    for _label, _agg in (
        (f"A) 仅{coarse_name}", out_lk),
        ("B) 仅ICP", out_b),
        (f"C) {coarse_name}+ICP", out_a),
    ):
        print(f"{_label:<20}" + "\t".join(_mean_std(_agg[k]) for k in _keys))
    print(
        "总耗时(全部样本): "
        + "  |  ".join(
            f"{_label} = {_agg['time'].sum():.2f}s"
            for _label, _agg in (("A", out_lk), ("B", out_b), ("C", out_a))
        )
    )
    print("=" * 96)
    print(
        f"收敛率:  A = {sum(conv_lk)}/{nlk}    B = {sum(conv_b)}/{nb}    C = {sum(conv_a)}/{na}"
    )
    print(f"样本数: {na}（split={args.split}, batch={args.batch}）")
    print("=" * 96)
    print("说明:")
    print(f"  - A: 仅 {coarse_name} 粗配准（不接 ICP）")
    print("  - B: 单位阵初值直接跑 pypose ICP（跳过粗配准）")
    print(f"  - C: {coarse_name} 粗配准给出初值 → pypose ICP 精配准")
    print("  - Hausdorff / Chamfer 越小说明配准后点云与目标贴合越好")
    print("  - 点云已去中心：ICP 的质心对齐是解析精确解，平移误差通常很小且")
    print("    不含判别信息，请以旋转误差 / Hausdorff / Chamfer 判断配准好坏")


if __name__ == "__main__":
    main()
