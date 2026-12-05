"""端到端配准演示：在合成点云上对比「仅粗配准 / 粗配准+ICP / 仅 ICP」。

一句话：不需要数据集，用规则网格点云 + 随机的已知刚体变换构造配准任务，逐场景打印
三种策略的误差，直观展示「粗配准给 ICP 一个好初值」的价值。适合演示、快速自测。

和 benchmark_registration.py 的区别
------------------------------------
  example_pipeline.py        合成点云、固定 6 个难度场景、只看误差，轻量演示
  benchmark_registration.py  真实 ModelNet40、可调样本数、统计耗时与 Chamfer/Hausdorff，
                             适合出对比表

三种策略（同一组 src/tgt、同一真值）
-------------------------------------
  A) 仅粗配准        只用 PointNetLK / PointNetLKV2 估计位姿（--version 选择网络）
  B) 粗配准 + ICP    先 A 得到初值，再交给 Pypose 的 ICP 精修（完整流水线）
  C) 仅 ICP          单位阵初值直接跑 ICP（跳过粗配准）

6 个固定场景（mag 为真值 SE(3) twist 幅度；noise 为高斯噪声标准差）
--------------------------------------------------------------------
  小幅度SE3        n=800   mag=0.3   noise=0
  中幅度SE3        n=800   mag=1.0   noise=0
  大幅度SE3        n=800   mag=1.5   noise=0
  更大角度SE3      n=800   mag=2.0   noise=0
  稀疏点云         n=300   mag=1.0   noise=0
  带高斯噪声       n=1000  mag=1.0   noise=0.02

参数详解
--------
  --style, --model {lk,yanx27,pn2,pn2_msg}   默认 lk
      特征主干（PointNet 类型）。--model 是等价的旧写法别名；
      也接受已弃用的值 default（等价于 lk）。
      pn2 / pn2_msg 分别是 PointNet++ 的 SSG（单尺度）/ MSG（多尺度）。
  --version {lk,v2}   默认 v2
      粗配准网络版本：v2 = PointNetLKV2（向量化），lk = PointNetLK（论文复刻）。
      只影响「粗配准」这一步，特征主干仍由 --style 决定。
  --weights PATH      默认 无（随机初始化，结果没有参考价值，只验证流程）
      特征权重 .pt；支持通配符，如 "checkpoints/pointnetlkv2_pn2_*.pt"，
      会按 --version/--style 自动取最新匹配；文件里带 style 时会校验，
      与 --style 不一致直接报错。
  --num_points INT    默认 1024
      仅对 PointNet++ 生效：FPS 采样规模对应的点数。合成点云只有 300~1000 点，
      演示时设 64/128 可显著提速；对 lk/yanx27 无影响。

怎么看输出
----------
  真值变换(轴角)：真实旋转轴、旋转角（度）与平移，便于对照误差量级
  A.仅粗配准      ：旋转误差 / 平移误差
  B.粗配准+ICP    ：旋转误差 / 平移误差 / ICP 的 rmse / conv（迭代是否收敛）
  C.仅pyposeICP ：同上
  经验：扰动很大（mag≥1.5）时，C（局部 ICP）容易陷局部最优；B 借粗配准初值通常更好。

常用命令
--------
  # 默认：v2 + lk 特征主干（随机权重）
  python scripts/example_pipeline.py

  # v2 + PointNet++（SSG），加载训练好的权重并加速演示
  python scripts/example_pipeline.py --style pn2 \
      --weights "checkpoints/pointnetlkv2_pn2_*.pt" --num_points 64

  # 论文复刻版 PointNetLK 做对照
  python scripts/example_pipeline.py --version lk --style lk

注意事项
--------
1. 合成点云是 m×m×m 规则网格（m = round(n**(1/3))），因此「源点数 n=800」实际是
   729 点（m=9）。这样点云分布可控，不影响演示结论，但别把 n 当成精确点数。
   网格点会像数据集一样做去中心 + 单位球归一（max 半径=1），所以可直接加载训练权重。
2. 脚本会把特征网络切到 eval（BatchNorm 用 running stats）：否则 yanx27 的 STN 在
   单样本 batch=1 时，BatchNorm1d 会报 "Expected more than 1 value per channel"。
3. 设备自动选择（GPU 优先、无 GPU 回退 CPU）；点云、真值、网络都建在同一设备。
4. ICP 若缺 CUDA 内核会自动回退 CPU：速度变慢，但结果一致。
5. 权重与 --style 不匹配会直接报错（防止把 PointNet 权重装进 PointNet++）。
"""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pointnet_registration.model.pointnet_adapter import STYLE_LK, PointNet
from pointnet_registration.registration.pipeline import (
    PointCloudRegistrationPipeline,
    iterative_fine,
)
from pointnet_registration.utils.builders import STYLE_CHOICES, build_pointnet
from pointnet_registration.utils.checkpoints import resolve_weights, version_arg
from pointnet_registration.utils.device import module_device
from pointnet_registration.utils.metrics import rotation_error
from pointnet_registration.utils.transforms import apply_rt, random_igt_twist


def make_source_pointcloud(n: int = 1024, device: str = "cpu") -> torch.Tensor:
    """构造一个刚性点云（实心立方体规则网格采样）。

    取 m = round(n ** (1/3))，生成 m×m×m 个 [-1, 1] 内的格点；
    若点数超过 n 再随机抽 n 个。因此实际点数 ≤ n（例如 n=800 时 m=9，实际 729 点），
    这是为了得到分布可控、可复现的合成点云，不影响演示结论。

    最后与数据集预处理保持一致：去中心 + 单位球归一（max 半径 = 1），
    这样加载用 ModelNet40 训练的权重时输入尺度一致。
    """
    m = round(n ** (1.0 / 3.0))
    assert m >= 3, "n 太小，无法构建立方体网格"
    axis = torch.linspace(-1.0, 1.0, steps=m, device=device)
    gx, gy, gz = torch.meshgrid(axis, axis, axis, indexing="ij")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1)
    if pts.shape[0] > n:
        idx = torch.randperm(pts.shape[0], device=device)[:n]
        pts = pts[idx]
    # 与数据集预处理保持一致：去中心 + 单位球归一（max 半径 = 1）。
    # 这样加载用 ModelNet40 训练的权重时，输入尺度与训练时一致。
    pts = pts - pts.mean(0)
    pts = pts / (pts.norm(dim=1).max() + 1e-6)
    return pts  # (n, 3)


def axis_angle_from_rot(
    R: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """从旋转矩阵 R 精确提取 旋转轴(单位向量) + 旋转角(度)。

    返回 (axis, angle_deg)；angle_deg ∈ [0, 180]°。对 0° 与 180° 也能稳定给出轴。
    """
    cos = torch.clamp((torch.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = torch.acos(cos)
    angle_deg = torch.rad2deg(theta)

    if angle_deg.item() < 1e-3:  # 0°：轴无定义，给单位 z
        return torch.zeros(3, dtype=R.dtype, device=R.device), 0.0

    sin_theta = torch.sin(theta)
    if torch.abs(sin_theta) > 1e-4:  # 常规情形：用反对称部分
        axis = torch.stack(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
        ) / (2.0 * sin_theta)
    else:  # 接近 180°：用 R + I 恢复轴（vv^T 的比例）
        A = R + torch.eye(3, dtype=R.dtype, device=R.device)
        axis = A[A.norm(dim=1).argmax()]
        axis = axis / (axis.norm() + 1e-12)
    return axis, angle_deg


def _as_bool(x: object) -> bool:
    """把 converged 结果（bool / 0 维张量 / 单元素张量 / list）统一成 bool。"""
    if isinstance(x, torch.Tensor):
        return bool(x.reshape(-1)[0])
    if isinstance(x, list):
        return bool(x[0]) if x else False
    return bool(x)


def run_case(
    pipeline: PointCloudRegistrationPipeline,
    src: torch.Tensor,
    tgt: torch.Tensor,
    R_gt: torch.Tensor,
    t_gt: torch.Tensor,
    max_icp_iter: int = 80,
) -> dict[str, object]:
    """对同一组 src/tgt 跑三种策略，返回各自误差指标。"""
    out = {}

    # B) 完整流水线（粗配准 + ICP），返回里包含粗配准与精配准结果
    full = pipeline.register(
        src, tgt, max_icp_iter=max_icp_iter, estimate_scale=False, verbose=False
    )
    # A) 仅粗配准：直接取完整流程里保存的粗配准结果
    out["A_coarse_err"] = (
        rotation_error(R_gt, full["R_coarse"].to(torch.float32)).item(),
        torch.norm(full["T_coarse"].to(torch.float32) - t_gt).item(),
    )

    # C) 仅 pypose ICP：单位阵初值，不做粗配准
    sol = iterative_fine(
        src, tgt, max_iterations=max_icp_iter, estimate_scale=False, verbose=False
    )
    out["C_icp_err"] = (
        rotation_error(R_gt, sol["R"].to(torch.float32)).item(),
        torch.norm(sol["T"].to(torch.float32) - t_gt).item(),
        sol["rmse"].item(),
        _as_bool(sol["converged"]),
    )

    # B) 完整流程的精配准误差
    out["B_full_err"] = (
        rotation_error(R_gt, full["R_fine"].to(torch.float32)).item(),
        torch.norm(full["T_fine"].to(torch.float32) - t_gt).item(),
        full["rmse"].item(),
        _as_bool(full["converged"]),
    )
    return out


def run_suite(pointnet: PointNet, version: str = "v2", title: str = "") -> None:
    """用给定 PointNet 兼容网络跑完整的配准场景对比，并打印结果。

    网络设备由 ``pointnet`` 参数所在设备决定（build_pointnet 默认 GPU 优先），
    因此这里的点云与真值都会建在同一设备上。
    """
    device = module_device(pointnet)
    # 推理演示：显式切到 eval（BatchNorm 用 running stats）。
    # 对 yanx27 风格尤其必要——其 STN 里含 BatchNorm1d(512)，单样本 batch=1
    # 时训练态会报 "Expected more than 1 value per channel"，eval 则不受影响。
    pointnet.eval()
    print("=" * 100)
    print(f"特征模型: {type(pointnet.ptnet).__name__}   {title}")
    print(f"torch 设备: {device}")
    print("pypose: ICP 为纯 torch 实现，直接在输入设备上执行。")
    print("=" * 100)

    pipeline = PointCloudRegistrationPipeline(
        pointnet,
        version=version,
        max_coarse_iter=10,
        coarse_xtol=1.0e-7,
    )

    # 测试场景：真值变换统一用 random_igt_twist 采样（任意轴旋转 + 平移、按样本随机缩放）；
    # mag 控制 SE(3) twist 幅度（弧度），越大配准越难；n 为源点数、noise 为施加的高斯噪声。
    cases = [
        {"name": "小幅度SE3", "n": 800, "mag": 0.3, "noise": 0.0},
        {"name": "中幅度SE3", "n": 800, "mag": 1.0, "noise": 0.0},
        {"name": "大幅度SE3", "n": 800, "mag": 1.5, "noise": 0.0},
        {"name": "更大角度SE3", "n": 800, "mag": 2.0, "noise": 0.0},
        {"name": "稀疏点云 n=300", "n": 300, "mag": 1.0, "noise": 0.0},
        {"name": "带高斯噪声", "n": 1000, "mag": 1.0, "noise": 0.02},
    ]

    print("=" * 100)
    print(
        f"{'场景':<14}{'真值旋转':<12}{'A.仅粗配准':<16}{'B.粗+精':<16}{'C.仅ICP':<16}"
    )
    print(
        f"{'':<14}{'(度)':<12}{'(旋°|平)':<16}{'(旋°|平|rmse)':<24}{'(旋°|平|rmse|conv)':<28}"
    )

    for c in cases:
        print("-" * 100)
        print(
            f"场景: {c['name']}   源点数 n={c['n']}   噪声={c['noise']}   mag={c['mag']}"
        )
        igt = random_igt_twist(1, mag=c["mag"], mag_randomly=True, device=device)[
            0
        ]  # (4,4)
        R_gt = igt[:3, :3]  # (3,3)，SE(3) 指数映射得到的旋转矩阵
        t_gt = igt[:3, 3]  # (3,)，SE(3) 指数映射得到的平移

        src = make_source_pointcloud(n=c["n"], device=device).to(torch.float32)
        tgt = apply_rt(src, igt)  # igt 为 (4,4)：单样本刚体变换
        if c["noise"] > 0:
            tgt = tgt + torch.randn_like(tgt) * c["noise"]

        try:
            r = run_case(pipeline, src, tgt, R_gt, t_gt)
            a_rot, a_t = r["A_coarse_err"]
            b_rot, b_t, b_rmse, b_conv = r["B_full_err"]
            c_rot, c_t, c_rmse, c_conv = r["C_icp_err"]

            ax, ang_deg = axis_angle_from_rot(R_gt)
            tx, ty, tz = t_gt[0].item(), t_gt[1].item(), t_gt[2].item()
            print(
                f"  真值变换(轴角) : 轴=({ax[0]:+.3f},{ax[1]:+.3f},{ax[2]:+.3f})"
                f"  角={ang_deg:6.2f}°  平移=({tx:+.3f},{ty:+.3f},{tz:+.3f})"
            )
            print(f"  A.仅粗配准      : 旋误差 {a_rot:8.3f}°  平移误差 {a_t:.5f}")
            print(
                f"  B.粗配准+ICP    : 旋误差 {b_rot:8.3f}°  平移误差 {b_t:.5f}  "
                f"rmse {b_rmse:.2e}  conv={b_conv}"
            )
            print(
                f"  C.仅pyposeICP   : 旋误差 {c_rot:8.3f}°  平移误差 {c_t:.5f}  "
                f"rmse {c_rmse:.2e}  conv={c_conv}"
            )
        except Exception as e:  # noqa: BLE001
            print(f"  !! 该场景运行失败: {type(e).__name__}: {e}")
        sys.stdout.flush()

    print("=" * 100)
    print(
        "说明: 对同一点云, A=只用粗配准网络, B=粗配准+ICP精修, "
        "C=完全跳过粗配准、直接对单位阵初值做pypose ICP。"
    )
    print(
        "B 相比 C 的优势: 在旋转接近/超过 90°、或离初值很远时, "
        "ICP(局部方法)常陷入错误局部最优, 而粗配准先把它拉进收敛盆。"
    )


def _style_arg(value: str) -> str:
    """``--style`` 解析器：兼容旧写法 ``default``（等价于 ``lk``）。"""
    return STYLE_LK if value == "default" else value


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="端到端配准演示示例")
    p.add_argument(
        "--style",
        "--model",
        dest="style",
        type=_style_arg,
        choices=STYLE_CHOICES,
        default="lk",
        help="底层 PointNet 类型：lk/yanx27/pn2/pn2_msg"
        "（pn2 系列为 PointNet++）；--model 为等价旧写法",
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
        "--weights", default=None, help="特征权重 .pt（支持通配符）；缺省随机初始化"
    )
    p.add_argument(
        "--num_points",
        type=int,
        default=1024,
        help="PointNet++ 采样规模对应的输入点数（仅 pn2/pn2_msg 生效）",
    )
    args = p.parse_args()

    weights = resolve_weights(args.weights, args.version, args.style)
    print(f"特征权重: {weights or '（未指定，随机初始化）'}")
    net = build_pointnet(args.style, pre_weights=weights, num_points=args.num_points)
    run_suite(
        net,
        version=args.version,
        title=f"配准演示示例（version={args.version}, style={args.style}）",
    )


if __name__ == "__main__":
    main()
