"""PointNetLK / PointNetLKV2 端到端配准训练脚本。

一句话：用 ModelNet40 点云做数据，让「特征网络 + LK 迭代配准」端到端学习一个
「利于配准」的全局特征；产物是特征权重 .pt，可直接给评测 / 演示脚本加载。

训练目标（为什么这样训）
------------------------
对每个模板点云 p0，随机采样一个真值刚体变换 igt，得到配对点云 p1 = igt · p0；
网络用 LK 迭代估计位姿 g，使 g(p1) ≈ p0（于是 g ≈ igt⁻¹）。
损失 comp(g, igt) = |g · igt − I|² × 16 → 0（等价于「g 与 igt 互逆」）。
梯度经位姿 g 回传到特征网络，所以网络学到的是「让 LK 迭代收敛得更准」的表示，
而不是分类/分割用的特征。

数据从哪来
----------
  <root>/modelnet40_normal_resampled/
  ├── modelnet40_train.txt / modelnet40_test.txt   # 每行一个样本名，如 airplane_0001
  └── <类别>/<样本名>.txt                          # 每行 "x,y,z,nx,ny,nz"，只用前 3 列
读取后自动：去中心 → 单位球归一（max 半径 = 1，对齐 PointNet++/yanx27）→
采样到 --num_points（点数不足时有放回随机补点，评估侧采样结果确定可复现）。

每个 epoch 做什么
-----------------
  1. DataLoader 取 batch 个模板点云 p0（CPU 读盘，再 .to(device)）
  2. 在 device 上采样 igt，构造 p1 = igt · p0
  3. 前向：PointNetLK / LKV2 迭代 maxiter 次，得到位姿 g
  4. loss = comp(g, igt)，反向传播，Adam 更新特征网络
  5. 每个 epoch 末在测试集上评估：随机 igt 下 g 与 igt⁻¹ 的旋转/平移误差
  6. 旋转误差创新低 → 覆盖保存「特征权重」；每个 epoch 都保存「完整快照」供续训

参数详解
--------
模型选择（两个维度，互相独立）
  --version {lk,v2}                 默认 v2
      v2 = PointNetLKV2：向量化雅可比 + 逐样本收敛，更快，推荐默认使用
      lk = PointNetLK：论文原实现的忠实复刻（batch 级收敛、逐样本循环）
  --style {lk,yanx27,pn2,pn2_msg}   默认 lk（特征主干）
      lk       PointNetLK 论文原版 PointNet（1024 维全局特征）
      yanx27   yanx27 版 PointNet（带 STN 空间变换网络）
      pn2      PointNet++ SSG 单尺度（FPS + 球查询分层）
      pn2_msg  PointNet++ MSG 多尺度（更重，通常更强）
      不同 style 的权重互不通用；文件名带 style 段，加载时还会校验。

训练规模
  --epochs INT       默认 30    训练轮数；调参/验证流程可先 1~3 轮
  --batch INT        默认 8     批大小；显存不足就调小。
                                注意 yanx27 的 STN 含 BatchNorm1d(512)，batch=1 时
                                训练态会报 "Expected more than 1 value per channel"，
                                该风格请保证 batch >= 2。
  --num_points INT   默认 1024  每个点云点数 N。PointNet++（pn2/pn2_msg）的 FPS 采样
                                规模由它决定，训练与评测应保持一致。
  --accum_steps INT  默认 1     梯度累积步数：每 accum_steps 个微批才更新一次参数。
                                等效批大小 = --batch × --accum_steps，但峰值显存按
                                --batch 计算（显存不够时的首选方案）。
                                注意 BatchNorm 统计仍按微批（--batch）计算，
                                不等价于「真的用大 batch」。
  --num_workers INT  默认 min(4, CPU 核数)   DataLoader 进程数；Windows/小内存建议 0~4。
  --seed INT         默认 42    随机种子（数据打乱、增广、igt 采样等）。

优化相关
  --lr FLOAT         默认 1e-3  Adam 学习率。只要传了 --weights 就会自动降为 1e-4
                                （当作微调；即使该文件不存在也会降）。
  --maxiter INT      默认 10    LK 迭代上限；前向开销 ≈ (maxiter+1) 次特征提取。
  --log_every INT    默认 500   每训练多少个 step 打印一次进度日志（0 = 只在 epoch 末打印）。
                                一个 epoch 的步数 = 训练样本数 / --batch（drop_last=True）。
                                注意 pn2 单步在 T4 上约 1~3 s，500 步 ≈ 10~25 分钟。
  --learn_delta      开关       是否把 LK 的差分步长 dt 作为可学习参数（默认关）。
                                [2026-11 说明] 当前不可用：dt 没有被交给优化器
                                （只优化 model.ptnet.parameters()），且
                                lie/se3.py 的 ExpMap.backward 对 3 维输入会报
                                形状错误（正确实现已在该处注释给出）。
  --twist_mag FLOAT  默认 1.0   真值扰动幅度（弧度）：0.3 简单、1.0 论文默认、≥1.5 很难。

数据、权重与产物
  --root PATH        默认 ./data          ModelNet40 根目录（其下需有 modelnet40_normal_resampled）
  --weights PATH     默认 无             预训练特征权重（.pt），用于初始化；风格须与 --style 一致；
                                         路径不存在会打印警告并从随机初始化开始
  --save DIR         默认 ./checkpoints  产物目录（不存在自动创建）
  --resume           开关                从 --save 下「该 version + style」最新的 _opt 快照续训；
                                         找不到会提示并从头训练；可与 --weights 叠加
                                         （先加载权重，再由快照覆盖）

产物命名与用途
--------------
命名：`{版本前缀}_{style}_{YYYYMMDD}[_opt].pt`（lk→pointnetlk，v2→pointnetlkv2，日期精确到天）
  pointnetlk<v2>_<style>_<日期>.pt      特征权重：含 net_features + version/style/time/
                                        num_points/best_err，供评测/演示直接加载
  pointnetlk<v2>_<style>_<日期>_opt.pt  完整快照：含 ptnet + optimizer/scheduler/epoch/
                                        best_err 等，仅用于 --resume
每轮都会覆盖写这两个文件（同日同 version+style 会覆盖），请按需备份或换 --save。

常用命令
--------
  # 1) 默认配置（v2 + lk 特征主干），30 轮
  python scripts/train_pointnetlk.py --epochs 30

  # 2) v2 + PointNet++（SSG）：最常用的「换主干」实验
  python scripts/train_pointnetlk.py --style pn2 --epochs 30

  # 3) v2 + PointNet++（MSG）：更重，显存不够就配合小 batch
  python scripts/train_pointnetlk.py --style pn2_msg --batch 4 --epochs 30

  # 4) 4GB 显卡（如 RTX 2050）：pn2 用小 batch + 梯度累积，等效批大小仍为 8
  python scripts/train_pointnetlk.py --style pn2 --batch 2 --accum_steps 4 --epochs 30

  # 5) 论文复刻版 PointNetLK 做对照
  python scripts/train_pointnetlk.py --version lk --style lk --epochs 30

  # 6) 断点续训（自动找该 version+style 最新快照）
  python scripts/train_pointnetlk.py --style pn2 --epochs 60 --resume

  # 7) 用已有特征权重初始化，再在配准目标上微调（lr 自动 1e-4）
  python scripts/train_pointnetlk.py --weights checkpoints/pointnetlkv2_lk_20261026.pt

  # 8) 第一次使用：先用小规模跑 1 轮，确认数据/环境没问题
  python scripts/train_pointnetlk.py --epochs 1 --batch 2 --num_points 128

显存参考（RTX 2050 4GB 实测「单步训练」峰值，不含 CUDA 上下文约 0.3~0.5GB）
-----------------------------------------------------------------------------
  pn2      batch=2 N=1024 maxiter=10   ≈ 2.6 GB   ✅ 推荐
  pn2      batch=2 N=256  maxiter=10   ≈ 2.0 GB   ✅
  pn2      batch=2 N=1024 maxiter=6    ≈ 2.0 GB   ✅
  pn2      batch=4 N=1024 maxiter=10   ≈ 5.2 GB   ❌ 4GB 卡会 OOM
  pn2_msg  batch=1 N=256  maxiter=10   ≈ 4.2 GB   ❌
  pn2_msg  batch=1 N=128  maxiter=6    ≈ 2.6 GB   ✅
  pn2_msg  batch=1 N=64   maxiter=6    ≈ 0.9 GB   ✅
  说明：PN2 的显存主要随 batch 线性增长；maxiter 每 +1 就多保留一份迭代计算图；
  点数 N 只有在降到 512 以下时才会明显减小采样规模（npoint=min(512,N)）。

注意事项
--------
1. 设备：自动 GPU 优先、无 GPU 回退 CPU（utils/device.py）。数据集始终在 CPU 读盘，
   按 batch 搬到 device；模型与权重加载也自动跟随设备。
2. 显存：LK 的雅可比要构造 6 份扰动点云（≈6× 单次前向），且 maxiter 次迭代的
   计算图会全部保留到反向传播。4GB 卡上 pn2 + N=1024 + maxiter=10 的安全值是
   batch=2（≈2.6GB，见上面的「显存参考」）。显存不足时优先 `--accum_steps`
   （等效批大小不变、峰值按微批算），其次 `--maxiter`，最后 `--num_points`。
   pn2_msg 更重：4GB 卡建议 batch=1、num_points=64/128、maxiter<=6。
3. 训练日志每轮一行：loss、val_rot_err（度）、val_trans_err；只有旋转误差创新低
   才会更新「特征权重」，完整快照每轮都写。
4. 日期只精确到天：同一天、同 version+style 重复训练会覆盖同名产物（脚本会提示），
   需要保留请先备份或改 --save。
5. 本脚本不依赖 ICP（pypose）；ICP 只在 benchmark / example 里用。
6. 预处理为「去中心 + 单位球归一（max ||p|| = 1）」，与 yanx27 / PointNet++ 原始
   实现一致；在此之前的「max|coord| 立方体归一」训练的权重与当前预处理不匹配，
   建议重新训练后再评测。
"""

import argparse
import os
import random
import sys
import time

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pointnet_registration.utils.builders import STYLE_CHOICES, build_lk
from pointnet_registration.utils.checkpoints import (
    latest_ckpt,
    make_ckpt_path,
    timestamp_str,
    version_arg,
    version_prefix,
)
from pointnet_registration.utils.data import ModelNet40PointCloud, locate_modelnet40
from pointnet_registration.utils.device import get_default_device
from pointnet_registration.utils.metrics import rotation_error, translation_error
from pointnet_registration.utils.transforms import apply_rt, random_igt_twist


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader, device, maxiter, mag=1.0):
    model.eval()
    rot_errs = []
    trans_errs = []
    for p0 in loader:
        p0 = p0.to(device)
        B = p0.size(0)
        igt = random_igt_twist(B, mag=mag, mag_randomly=True, device=device)
        p1 = apply_rt(p0, igt)
        model(p0, p1, maxiter=maxiter, xtol=1.0e-7)  # 返回残差
        g = model.g
        # 方向约定:
        #   数据侧  igt 是「p0 -> p1」的正变换（p1 = igt * p0）;
        #   网络侧  g  在 iclk 中把 p1 变换回 p0，因此 g ≈ igt⁻¹。
        # 所以评测真值必须取 igt 的逆，否则即便 g 完美拟合，旋转误差也会被
        # 内部一个「正变换与逆变换之差」的恒定偏置抬高，永远无法降到接近 0。
        igt_inv = igt.inverse()
        rot_errs.append(rotation_error(igt_inv[:, 0:3, 0:3], g[:, 0:3, 0:3]))
        trans_errs.append(translation_error(igt_inv[:, 0:3, 3], g[:, 0:3, 3]))
    model.train()
    rot = torch.cat(rot_errs).mean().item()
    trans = torch.cat(trans_errs).mean().item()
    return rot, trans


def main():
    p = argparse.ArgumentParser(description="PointNetLK / PointNetLKV2 端到端配准训练")
    p.add_argument(
        "--version",
        type=version_arg,
        choices=["lk", "v2"],
        default="v2",
        help="模型版本：v2=PointNetLKV2（默认），lk=PointNetLK（论文复刻）；"
        "也接受 pointnetlk / pointnetlkv2",
    )
    p.add_argument(
        "--style",
        choices=STYLE_CHOICES,
        default="lk",
        help="底层 PointNet 类型：lk/yanx27/pn2/pn2_msg（pn2 系列为 PointNet++）",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument(
        "--accum_steps",
        type=int,
        default=1,
        help="梯度累积步数：等效批大小 = batch × accum_steps，"
        "但峰值显存按 batch 计算（显存不足时用）",
    )
    p.add_argument("--num_points", type=int, default=1024)
    p.add_argument("--num_workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--maxiter", type=int, default=10, help="LK 迭代上限")
    p.add_argument(
        "--log_every",
        type=int,
        default=500,
        help="每多少个训练 step 打印一次进度日志（0 = 只在 epoch 末打印）",
    )
    p.add_argument(
        "--twist_mag",
        type=float,
        default=1.0,
        help="官方式 SE(3) twist 幅度(弧度，默认1.0，对齐原论文)",
    )
    p.add_argument(
        "--learn_delta",
        action="store_true",
        help="将差分步长作为可学习参数（[2026-11 说明] 当前不可用：dt 不在"
        "优化器里，且 lie/se3.py 的 ExpMap.backward 对 3 维输入会报形状错误）",
    )
    p.add_argument(
        "--weights", default=None, help="预训练特征权重(可选，风格需与 --style 一致)"
    )
    p.add_argument("--root", type=str, default="./data")
    p.add_argument("--save", type=str, default="./checkpoints")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = get_default_device()
    print(f"设备: {device}    配准模型: {args.version}    PointNet 类型: {args.style}")
    if device == "cuda":
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        print(f"GPU: {props.name}   显存 {props.total_memory / 1024**3:.1f} GB")

    data_dir = locate_modelnet40(args.root)
    train_ds = ModelNet40PointCloud(
        data_dir, split="train", num_points=args.num_points, aug=True, seed=args.seed
    )
    val_ds = ModelNet40PointCloud(
        data_dir, split="test", num_points=args.num_points, aug=False, seed=args.seed
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers
    )
    print(f"训练样本: {len(train_ds)}   测试样本: {len(val_ds)}")

    # num_points 只对 PointNet++（pn2 / pn2_msg）有意义，build_lk 会自动只取需要的参数
    model = build_lk(
        args.version,
        args.weights,
        device,
        style=args.style,
        num_points=args.num_points,
        learn_delta=args.learn_delta,
    )
    # 若已给出预训练权重，则用较小的学习率在配准目标上微调
    lr = 1e-4 if args.weights else args.lr
    optimizer = torch.optim.Adam(model.ptnet.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    os.makedirs(args.save, exist_ok=True)
    # 本次训练的产物路径（日期精确到天），遵循
    # pointnetlk{v2}_{style}_{YYYYMMDD}[_opt].pt 规则。
    time_str = timestamp_str()
    ckpt_path = make_ckpt_path(args.save, args.version, args.style, time_str, opt=True)
    feat_path = make_ckpt_path(args.save, args.version, args.style, time_str)
    print(f"特征权重: {feat_path}")
    print(f"完整快照: {ckpt_path}")
    if os.path.exists(ckpt_path):
        print(
            "[提示] 同名 checkpoint 已存在：日期段精确到天，"
            "同一天重复训练同一 version/style 会覆盖已有产物，必要时请先备份或改名。"
        )

    start_epoch = 1
    best_err = float("inf")
    if args.resume:
        # 续训时取当前 version+style 下最新（按 mtime）的 _opt 快照继续训练。
        resume_path = latest_ckpt(args.save, args.version, args.style, opt=True)
        if resume_path is None:
            print(
                f"[提示] 未找到 {args.save} 下 "
                f"{version_prefix(args.version)}_{args.style}_<日期>_opt.pt，将从头训练。"
            )
        else:
            ckpt = torch.load(resume_path, map_location=device)
            resume_style = ckpt.get("style")
            if resume_style is not None and resume_style != args.style:
                raise SystemExit(
                    f"快照 {resume_path} 的 PointNet 类型为 {resume_style!r}，"
                    f"与 --style {args.style!r} 不一致，无法续训。"
                )
            resume_np = ckpt.get("num_points")
            if resume_np is not None and resume_np != args.num_points:
                print(
                    f"[警告] 快照的 num_points={resume_np} 与当前 --num_points="
                    f"{args.num_points} 不一致，PointNet++ 采样规模会随输入点数变化。"
                )
            model.ptnet.load_state_dict(ckpt["ptnet"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt["epoch"] + 1
            best_err = ckpt["best_err"]
            print(
                f"续训: 从 {resume_path} 继续, 起始 epoch {start_epoch}, "
                f"best_rot_err={best_err:.3f}°"
            )

    accum = max(1, args.accum_steps)
    if accum > 1:
        print(
            f"梯度累积: batch={args.batch} × accum_steps={accum} "
            f"= 等效批大小 {args.batch * accum}（BatchNorm 统计仍按微批 batch 计算）"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0
        count = 0
        # 梯度累积：每 accum 个微批才更新一次参数（等效批大小 = batch × accum，
        # 但峰值显存只按一个微批算）。accum=1 时与原逻辑完全一致。
        optimizer.zero_grad(set_to_none=True)

        # ==================================================================
        # [2026-11 新增] 步级进度日志
        # 原实现整轮训练没有任何输出，只在 epoch 末 + 全量验证后才打印一行；
        # 而 pn2 一个 epoch 是上千步、单步 1~3 s（T4），第一条日志要等
        # 40 分钟以上，现场看起来和"卡死"无法区分。这里按 --log_every 步
        # 输出窗口平均 loss、单步耗时与剩余时间估计（--log_every 0 关闭）。
        # ==================================================================
        log_every = max(0, args.log_every)
        total_steps = len(train_loader)
        win_loss = 0.0
        win_count = 0
        win_t0 = time.perf_counter()
        for step, p0 in enumerate(train_loader, start=1):
            p0 = p0.to(device)
            B = p0.size(0)
            igt = random_igt_twist(
                B, mag=args.twist_mag, mag_randomly=True, device=device
            )
            p1 = apply_rt(p0, igt)

            # 前向配准：返回残差 r，估计位姿存入 model.g
            try:
                model(p0, p1, maxiter=args.maxiter, xtol=1.0e-7)
                loss = model.comp(model.g, igt)  # |g * igt - I| -> 0
                (loss / accum).backward()
            except RuntimeError as err:
                # 注意：CUDA 的 OOM 既可能是 torch.cuda.OutOfMemoryError，也可能是
                # 异步上报的 "CUDA error: out of memory"（普通 RuntimeError），
                # 因此这里按消息判断；其他 RuntimeError 原样抛出。
                if "out of memory" not in str(err).lower():
                    raise
                raise SystemExit(
                    "\n[显存不足] 当前配置超出 GPU 容量："
                    f"batch={args.batch}, num_points={args.num_points}, "
                    f"maxiter={args.maxiter}, accum_steps={accum}\n"
                    "  建议（按见效速度排序）：\n"
                    "    1) --batch 2（4GB 卡上 pn2 + 1024 点的安全值）\n"
                    "    2) --batch 2 --accum_steps 4（等效批大小 8，峰值按 batch=2 算）\n"
                    "    3) --maxiter 6（少一次迭代就少保留一份计算图）\n"
                    "    4) --num_points 256（PointNet++ 采样规模随 N 下降）\n"
                    "  pn2_msg 更吃显存：4GB 卡建议 --num_points 64/128、--maxiter 6。"
                ) from err

            if step % accum == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running += loss.item() * B
            count += B

            # [2026-11 新增] 每 --log_every 步打印一次窗口平均 loss 与速度
            win_loss += loss.item() * B
            win_count += B
            if log_every and step % log_every == 0:
                now = time.perf_counter()
                s_per_step = (now - win_t0) / log_every
                eta_min = s_per_step * (total_steps - step) / 60.0
                print(
                    f"[{args.version}/{args.style}] epoch {epoch:03d}/{args.epochs} "
                    f"step {step}/{total_steps} ({100.0 * step / total_steps:5.1f}%) "
                    f"loss={win_loss / max(win_count, 1):.4f}  "
                    f"{s_per_step:.2f} s/step  剩余约 {eta_min:.1f} min",
                    flush=True,
                )
                win_loss = 0.0
                win_count = 0
                win_t0 = time.perf_counter()

        # 最后一个不足 accum 的窗口也要更新一次（否则末尾几个微批白算）
        if len(train_loader) % accum != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        # [2026-11 新增] 验证阶段原本也是全静默（全量 2468 个样本 × 完整 LK），
        # 这里至少把"开始验证"打出来，避免误判为卡死。
        print(
            f"[{args.version}/{args.style}] epoch {epoch:03d} 训练完成，开始验证"
            f"（{len(val_ds)} 个样本）…",
            flush=True,
        )
        rot, trans = evaluate(
            model, val_loader, device, args.maxiter, mag=args.twist_mag
        )
        print(
            f"[{args.version}/{args.style}] epoch {epoch:03d}/{args.epochs} "
            f"loss={running / max(count, 1):.4f} "
            f"val_rot_err={rot:.3f}°  val_trans_err={trans:.4f}"
        )

        if rot < best_err:
            best_err = rot
            # 额外写入 version/style/num_points 元信息，方便评测脚本校验风格是否匹配
            torch.save(
                {
                    "net_features": model.ptnet.state_dict(),
                    "version": args.version,
                    "style": args.style,
                    "time": time_str,
                    "num_points": args.num_points,
                    "best_err": best_err,
                },
                feat_path,
            )

        torch.save(
            {
                "ptnet": model.ptnet.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "version": args.version,
                "style": args.style,
                "time": time_str,
                "num_points": args.num_points,
                "best_err": best_err,
            },
            ckpt_path,
        )

    print(f"[{args.version}/{args.style}] 完成. 最优验证旋转误差 = {best_err:.3f}°")
    print(f"特征权重已保存: {feat_path}")


if __name__ == "__main__":
    main()
