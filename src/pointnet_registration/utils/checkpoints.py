"""checkpoint 命名、查找与权重路径解析（纯标准库，不依赖 torch）。

统一命名规则::

    {版本前缀}_{PointNet 风格}_{日期}[_opt].pt

- 版本前缀：``lk`` -> ``pointnetlk``，``v2`` -> ``pointnetlkv2``；
- PointNet 风格：``lk`` / ``yanx27`` / ``pn2`` / ``pn2_msg``；
- 日期：``YYYYMMDD``（精确到天），如 ``20261026``；
- ``_opt`` 表示完整快照（含 optimizer / scheduler / epoch，用于 ``--resume``）。

例：``pointnetlkv2_lk_20261026.pt``、``pointnetlk_pn2_20261026_opt.pt``。

本模块只关心「文件名」，网络装配见 :mod:`utils.builders`；不 import torch，
因此命名逻辑可以脱离深度学习环境单独测试。
"""

from __future__ import annotations

import argparse
import datetime
import glob
import os

# 项目根目录（utils/ 的上一级），用于解析默认的 checkpoints 目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 配准网络版本：lk = PointNetLK（论文复刻），v2 = PointNetLKV2（优化版）
VERSIONS = ("lk", "v2")

# 版本名 → checkpoint 文件名前缀：lk -> pointnetlk，v2 -> pointnetlkv2
VERSION_PREFIX = {"lk": "pointnetlk", "v2": "pointnetlkv2"}

# 允许的版本写法（含历史写法 pointnetlk_v2），统一归一化到 "lk" / "v2"
_VERSION_ALIASES = {
    "lk": "lk",
    "pointnetlk": "lk",
    "v2": "v2",
    "pointnetlkv2": "v2",
    "pointnetlk_v2": "v2",
}


def normalize_version(version: str) -> str:
    """把版本写法统一成 ``lk`` / ``v2``。

    接受 ``lk`` / ``v2`` 以及文件前缀写法 ``pointnetlk`` / ``pointnetlkv2``
    （兼容旧写法 ``pointnetlk_v2``）。

    Raises:
        ValueError: 无法识别的版本名。
    """
    key = str(version).strip().lower()
    if key not in _VERSION_ALIASES:
        raise ValueError(
            "未知模型版本: {!r}（可选: {}）".format(version, " / ".join(VERSIONS))
        )
    return _VERSION_ALIASES[key]


def version_prefix(version: str) -> str:
    """返回 checkpoint 文件名中的版本前缀：``lk`` -> ``pointnetlk``，``v2`` -> ``pointnetlkv2``。"""
    return VERSION_PREFIX[normalize_version(version)]


def version_arg(value: str) -> str:
    """``argparse`` 用的 ``--version`` 解析器（接受 ``lk`` / ``v2`` 及长写法）。"""
    try:
        return normalize_version(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from None


def timestamp_str(ts: datetime.datetime | None = None) -> str:
    """生成 checkpoint 文件名中的日期段（``YYYYMMDD``，精确到天，如 ``20261026``）。"""
    ts = ts or datetime.datetime.now()
    return ts.strftime("%Y%m%d")


def make_ckpt_name(
    version: str,
    style: str,
    time_str: str | None = None,
    opt: bool = False,
) -> str:
    """按 ``{版本前缀}_{PointNet 风格}_{日期}[_opt].pt`` 规则生成 checkpoint 文件名。

    Args:
        version:   模型版本（lk / v2，也接受 pointnetlk / pointnetlkv2）。
        style:     PointNet 类型（lk / yanx27 / pn2 / pn2_msg）。
        time_str:  日期段；缺省取当前日期（精确到天）。
        opt:       是否完整快照（带 optimizer/scheduler，用于 --resume 续训）。

    Examples:
        >>> make_ckpt_name("v2", "lk", "20261026")
        'pointnetlkv2_lk_20261026.pt'
        >>> make_ckpt_name("lk", "pn2", "20261026", opt=True)
        'pointnetlk_pn2_20261026_opt.pt'
    """
    if time_str is None:
        time_str = timestamp_str()
    suffix = "_opt" if opt else ""
    return f"{version_prefix(version)}_{style}_{time_str}{suffix}.pt"


def ckpt_glob_patterns(
    version: str,
    style: str,
    opt: bool = False,
) -> list[str]:
    """返回匹配指定 version/style 的 checkpoint glob 模式（含旧命名兼容）。

    新命名：``pointnetlkv2_lk_20261026[_opt].pt``；
    旧命名：``pointnetlk_v2_lk_20261026-044542[_opt].pt``（仍可被查找到，
    以免改动命名规则后旧权重「消失」）。
    """
    ver = normalize_version(version)
    suffix = "_opt" if opt else ""
    patterns = [f"{VERSION_PREFIX[ver]}_{style}_*{suffix}.pt"]
    legacy = f"pointnetlk_{ver}_{style}_*{suffix}.pt"
    if legacy not in patterns:
        patterns.append(legacy)
    return patterns


def make_ckpt_path(
    save: str,
    version: str,
    style: str,
    time_str: str | None = None,
    opt: bool = False,
) -> str:
    """返回 <save>/<文件名> 的完整路径，见 :func:`make_ckpt_name`。"""
    return os.path.join(save, make_ckpt_name(version, style, time_str, opt))


def find_ckpts(save: str, version: str, style: str, opt: bool = False) -> list[str]:
    """在 <save> 下查找符合命名规则的 checkpoint 文件。

    同时匹配新命名（``pointnetlkv2_lk_20261026.pt``）与旧命名
    （``pointnetlk_v2_lk_20261026-044542.pt``），按修改时间从新到旧返回
    绝对路径列表。

    Args:
        opt: False 只返回特征权重（排除 ``_opt`` 快照）；
             True 只返回 ``_opt`` 完整快照。
    """
    matches: list[str] = []
    for pattern in ckpt_glob_patterns(version, style, opt):
        matches.extend(glob.glob(os.path.join(save, pattern)))
    # 通配符 ``*`` 会同时匹配 ``*_opt.pt``，opt=False 时需显式排除
    if not opt:
        matches = [m for m in matches if not m.endswith("_opt.pt")]
    # 去重后按 mtime 排序（同日同风格多次训练时，最新落盘的文件排最前）
    matches = sorted(set(matches), key=os.path.getmtime, reverse=True)
    return [os.path.abspath(m) for m in matches]


def latest_ckpt(save: str, version: str, style: str, opt: bool = False) -> str | None:
    """返回最新匹配的 checkpoint 路径，无匹配返回 None。"""
    found = find_ckpts(save, version, style, opt)
    return found[0] if found else None


def resolve_weights(
    weights: str | None,
    version: str = "v2",
    style: str = "lk",
    save: str | None = None,
) -> str | None:
    """把 ``--weights`` 解析为真实存在的权重文件路径。

    规则：
    - 未指定（None / 空串）→ 返回 None（不加载权重）；
    - 明确存在且不含通配符的文件 → 原样返回；
    - 含通配符，或给出但文件不存在 → 按 ``version/style`` 取最新的特征权重
      （在该路径自己的目录里找；没有目录时用 ``save``，默认 <项目>/checkpoints）；
      优先未带 ``_opt`` 的特征权重，实在没有才退回 ``_opt`` 快照。

    Args:
        weights: 命令行给出的权重路径（可为通配符）。
        version: 模型版本（lk / v2）。
        style:   PointNet 类型（lk / yanx27 / pn2 / pn2_msg）。
        save:    checkpoint 目录；None 时用给定路径的目录，若也没有则用
                 <项目>/checkpoints。

    Returns:
        解析后的权重路径；没有匹配返回 None。
    """
    if not weights:
        return None
    if "*" not in weights and os.path.isfile(weights):
        return weights

    if "*" in weights:
        found = glob.glob(weights)
    else:
        # 给出但不存在：优先在它自己的目录里找，否则退回 save / <项目>/checkpoints
        if save is None:
            save = os.path.dirname(weights) or os.path.join(PROJECT_ROOT, "checkpoints")
        found = [
            m
            for pattern in ckpt_glob_patterns(version, style)
            for m in glob.glob(os.path.join(save, pattern))
        ]

    # 优先未带 _opt 的特征权重；只剩 _opt 快照时退回用快照里的特征权重
    found = [m for m in found if not m.endswith("_opt.pt")] or found
    found = sorted(set(found), key=os.path.getmtime, reverse=True)
    return found[0] if found else None
