"""查看 / 对比 checkpoint（.pt）的元信息与参数量。

一句话：不重建网络、不跑前向，只把 .pt 文件「解剖」成人类可读的信息，用来确认
「这个权重是什么版本、什么特征主干、哪天训练的、练到第几轮、多大、能不能用」。

能读出什么
----------
  - 键名        文件里保存了哪些字段（不同脚本/不同时期的产物字段略有差异）
  - epoch       训练轮次（只有 _opt 完整快照才有）
  - version     lk = PointNetLK（论文复刻） / v2 = PointNetLKV2（优化版）
  - style       特征主干：lk / yanx27 / pn2 / pn2_msg（后两者为 PointNet++）
  - time        训练开始日期（YYYYMMDD，精确到天）
  - num_points  训练时每个点云的点数 N
  - best_err    最优验证旋转误差（度）
  - 参数来源    参数字典来自 net_features（特征权重）还是 ptnet（完整快照）
  - 参数量      总参数量与「可训练约」数量
  - --detail 时逐个张量打印 名称 / shape / 元素个数
旧版本产物缺少某些字段时会显示「（未记录）」，属正常现象。

参数详解
--------
  --checkpoint PATH
      只看这一个 .pt 文件（优先级最高，与 --save 扫描互斥）。
  --save DIR          默认 ./checkpoints
      不传 --checkpoint 时扫描该目录下所有符合命名规则的权重。
  --version {lk,v2}   默认 None（两个版本都看）
      只看指定版本的文件。
  --style {lk,yanx27,pn2,pn2_msg}
      默认 None（四种主干都看）；只看指定特征主干的文件。
  --detail            额外打印每个权重张量的名字、shape、元素个数。

扫描规则
--------
按 `{版本前缀}_{style}_{YYYYMMDD}[_opt].pt` 匹配（lk→pointnetlk，v2→pointnetlkv2），
同时兼容旧命名 `pointnetlk_v2_lk_20261026-044542[_opt].pt`；
同一文件不会重复列出；结果按修改时间从新到旧排序。

常用命令
--------
  # 查看 checkpoints/ 下全部权重
  python scripts/view_checkpoint.py

  # 只看 v2 + PointNet++（SSG）的权重
  python scripts/view_checkpoint.py --version v2 --style pn2

  # 只看一个文件
  python scripts/view_checkpoint.py --checkpoint checkpoints/pointnetlkv2_lk_20261026.pt

  # 连每个张量的 shape 一起看（排查结构/权重是否匹配时有用）
  python scripts/view_checkpoint.py --detail

注意事项
--------
- 权重始终以 CPU 方式加载（map_location="cpu"）：不占显存，也不要求有 GPU。
- 本脚本只读：不修改、不移动、不重命名任何权重文件。
- 想看「加载权重跑配准」的效果，请用 benchmark_registration.py / example_pipeline.py。
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pointnet_registration.utils.builders import (
    STATE_KEYS,
    STYLE_CHOICES,
    extract_state_dict,
)
from pointnet_registration.utils.checkpoints import VERSIONS, find_ckpts, version_arg


def _count_params(state_dict: dict) -> tuple[int, int]:
    """统计总参数量与可训练参数量。"""
    total = int(sum(v.numel() for v in state_dict.values()))
    trainable = int(
        sum(
            v.numel()
            for k, v in state_dict.items()
            if not (
                k.endswith(("num_batches_tracked", ".running_mean", ".running_var"))
            )
        )
    )
    return total, trainable


def _print_checkpoint(path: str, detail: bool) -> None:
    if not os.path.isfile(path):
        print(f"[跳过] 不存在: {path}")
        return

    ck = torch.load(path, map_location="cpu", weights_only=False)
    print(f"{'=' * 72}")
    print(f"文件: {path}")
    if not isinstance(ck, dict):
        print(f"  - 类型: {type(ck).__name__}（非 dict，无法解析字段）")
        return

    keys = list(ck.keys())
    print(f"  - 键名: {keys}")

    # 元信息字段（完整快照才有 epoch / version / style / num_points）
    epoch = ck.get("epoch")
    version = ck.get("version")
    style = ck.get("style")
    time_str = ck.get("time")
    num_points = ck.get("num_points")
    best_err = ck.get("best_err")
    print(f"  - epoch     : {epoch if epoch is not None else '（未记录）'}")
    print(f"  - version   : {version if version is not None else '（未记录）'}")
    print(
        f"  - style     : {style if style is not None else '（未记录——旧版未存风格）'}"
    )
    print(f"  - time      : {time_str if time_str is not None else '（未记录）'}")
    print(f"  - num_points: {num_points if num_points is not None else '（未记录）'}")
    print(
        f"  - best_err  : {best_err:.4f}°"
        if best_err is not None
        else "  - best_err  : （未记录）"
    )

    # 网络参数字典：完整快照存于 "ptnet"，特征权重存于 "net_features"，
    # 裸 state_dict 也可识别。解析逻辑与权重加载共用 utils.builders 的实现。
    sd = extract_state_dict(ck)
    if sd is None:
        print("  - 未找到网络参数字典（net_features / ptnet / state_dict）。")
        return

    source = next((k for k in STATE_KEYS if isinstance(ck.get(k), dict)), "state_dict")
    total, trainable = _count_params(sd)
    print(f"  - 参数来源 : {source}")
    print(f"  - 参数量   : {total:,}（可训练约 {trainable:,}）")

    if detail:
        for k, v in sd.items():
            print(f"      {k:<40} shape={tuple(v.shape)}  numel={v.numel()}")


def _collect_targets(args) -> list[str]:
    """按参数组装要查看的文件列表。

    --checkpoint 指定时只看该文件；否则扫描 <save> 下按
    ``{版本前缀}_{style}_{日期}[_opt].pt`` 命名的全部文件。
    """
    if args.checkpoint:
        return [args.checkpoint]

    # 扫描 <save> 下所有命名的 checkpoint：
    #   pointnetlk{v2}_{style}_{YYYYMMDD}[_opt].pt（旧命名也能被找到）
    # --version/--style 指定时只扫对应组合，否则扫全部。
    versions = (args.version,) if args.version else VERSIONS
    styles = (args.style,) if args.style else STYLE_CHOICES
    targets: list[str] = []
    for v in versions:
        for s in styles:
            targets.extend(find_ckpts(args.save, v, s, opt=False))
            targets.extend(find_ckpts(args.save, v, s, opt=True))
    return targets


def main() -> None:
    p = argparse.ArgumentParser(
        description="查看 / 对比 PointNetLK / LKV2 checkpoint 的模型参数信息"
    )
    p.add_argument(
        "--checkpoint", default=None, help="指定单个 .pt 文件；不传则扫描 <save> 目录"
    )
    p.add_argument(
        "--save",
        type=str,
        default="./checkpoints",
        help="checkpoint 所在目录（默认 ./checkpoints）",
    )
    p.add_argument(
        "--version",
        type=version_arg,
        choices=VERSIONS,
        default=None,
        help="只看指定版本的文件（lk / v2，默认两个版本都看）",
    )
    p.add_argument(
        "--style",
        choices=STYLE_CHOICES,
        default=None,
        help="只看指定 PointNet 类型的文件（lk/yanx27/pn2/pn2_msg，默认全看）",
    )
    p.add_argument("--detail", action="store_true", help="额外打印每个权重张量的 shape")
    args = p.parse_args()

    if args.checkpoint:
        _print_checkpoint(os.path.abspath(args.checkpoint), args.detail)
        return

    if not os.path.isdir(args.save):
        raise SystemExit(f"未找到 checkpoint 目录: {args.save}")

    targets = _collect_targets(args)
    for t in targets:
        _print_checkpoint(os.path.abspath(t), args.detail)

    if not any(os.path.isfile(t) for t in targets):
        print(
            f"提示: 在目录 {args.save} 下未发现任何 "
            f"pointnetlk*_<style>_<YYYYMMDD>[_opt].pt 文件，"
            f"请先运行 train_pointnetlk.py 训练。"
        )


if __name__ == "__main__":
    main()
