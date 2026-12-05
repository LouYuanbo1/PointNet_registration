"""配准网络装配工厂：按 PointNet 风格构造编码器，并组装 PointNetLK / PointNetLKV2。

对外接口：
- :func:`build_pointnet`：只构造特征主干（:class:`model.pointnet_adapter.PointNet`
  兼容包装器），可选加载预训练特征权重；
- :func:`build_lk`：在特征主干上组装配准网络（``lk`` / ``v2``），供训练脚本使用；
- :func:`extract_state_dict`：从特征权重 / ``_opt`` 快照中取出特征网络参数字典。

职责边界：本模块只做「装配」。网络定义在 :mod:`model`；checkpoint 命名与查找在
:mod:`utils.checkpoints`；设备选择在 :mod:`utils.device`；评测指标在
:mod:`utils.metrics`。
"""

from __future__ import annotations

import os

import torch

from pointnet_registration.model.pointnet_adapter import (
    STYLE_LK,
    STYLE_PN2,
    STYLE_PN2_MSG,
    STYLE_YANX27,
    PointNet,
    create_pointnet,
)
from pointnet_registration.model.pointnetlk import PointNetLK
from pointnet_registration.model.pointnetlk_v2 import PointNetLKV2
from pointnet_registration.utils.checkpoints import normalize_version
from pointnet_registration.utils.device import get_default_device, module_device

# 底层 PointNet 类型（checkpoint 文件名中的风格段，与 pointnet_adapter 常量一致）
STYLE_CHOICES = (STYLE_LK, STYLE_YANX27, STYLE_PN2, STYLE_PN2_MSG)

# 属于「特征主干」的构造参数：按风格挑选，绝不能被误传给 PointNetLK / V2
_FEAT_KEYS = ("dim_k", "num_points", "normal_channel")

# 可能存放特征网络 state_dict 的顶层键（按优先级，view_checkpoint 也用它标注来源）
STATE_KEYS = ("net_features", "ptnet", "model", "state_dict")


def _check_style(style: str) -> None:
    """校验风格名，非法时给出可选值列表。"""
    if style not in STYLE_CHOICES:
        raise ValueError(
            "未知 PointNet 类型: {!r}（可选: {}）".format(
                style, " / ".join(STYLE_CHOICES)
            )
        )


def _feature_kwargs(style: str, kw: dict) -> dict:
    """从 ``kw`` 中挑出该风格特征主干真正支持的构造参数（其余忽略）。

    - ``lk``：``dim_k``（缺省 1024）；
    - ``pn2`` / ``pn2_msg``：``num_points`` / ``normal_channel``；
    - ``yanx27``：无（配准固定 3 通道）。
    """
    if style == STYLE_LK:
        dim_k = kw.get("dim_k")
        return {"dim_k": int(dim_k) if dim_k is not None else 1024}
    if style in (STYLE_PN2, STYLE_PN2_MSG):
        feat: dict = {}
        if kw.get("num_points") is not None:
            feat["num_points"] = int(kw["num_points"])
        if kw.get("normal_channel") is not None:
            feat["normal_channel"] = bool(kw["normal_channel"])
        return feat
    return {}


def _is_tensor_dict(value: object) -> bool:
    """判断是否为「非空的张量字典」（用于识别 checkpoint 里的 state_dict）。"""
    return (
        isinstance(value, dict)
        and bool(value)
        and all(isinstance(v, torch.Tensor) for v in value.values())
    )


def extract_state_dict(ckpt: object) -> dict | None:
    """从 checkpoint 中取出特征网络参数字典，找不到时返回 None。

    兼容三种产物：
    - 特征权重 ``{"net_features": <state_dict>, "version": ..., ...}``；
    - ``_opt`` 快照 ``{"ptnet": <state_dict>, "optimizer": ..., ...}``；
    - 直接保存的裸 state_dict（所有 value 都是张量）也会被识别。
    """
    if not isinstance(ckpt, dict):
        return None
    for key in STATE_KEYS:
        val = ckpt.get(key)
        if _is_tensor_dict(val):
            return val
    return ckpt if _is_tensor_dict(ckpt) else None


def _strip_ptnet_prefix(state: dict) -> dict:
    """去掉 PointNet 包装器 ``ptnet.`` 前缀，使权重可加载进内层特征网络。"""
    return {
        (k.removeprefix("ptnet.")): v
        for k, v in state.items()
    }


def _load_feature_weights(net: PointNet, path: str, style: str, device) -> None:
    """把预训练特征权重加载进 ``net.ptnet``（内层特征网络）。

    checkpoint 里的风格元信息与 ``style`` 不一致时直接报错，避免把 PointNet 权重
    误装进 PointNet++（或反之）；旧 checkpoint 没有风格字段时只做键名告警。
    """
    if not os.path.exists(path):
        print(f"[警告] 权重文件不存在，将从随机初始化开始: {path}")
        return

    ckpt = torch.load(path, map_location=device)
    ckpt_style = ckpt.get("style") if isinstance(ckpt, dict) else None
    if ckpt_style is not None and ckpt_style != style:
        raise ValueError(
            f"权重文件 {path} 的 PointNet 类型为 {ckpt_style!r}，"
            f"与本次 --style {style!r} 不一致；"
            f"请改用 --style {ckpt_style}，或换一个对应风格的权重文件。"
        )

    state = extract_state_dict(ckpt)
    if state is None:
        print(f"[警告] {path} 中未找到特征网络参数字典，跳过加载。")
        return

    # checkpoint 中的 feat 权重保存自 model.ptnet.state_dict()，键带包装器的
    # "ptnet." 前缀（如 ptnet.h1.*）；加载到内层特征网络时移除该前缀。
    missing, unexpected = net.ptnet.load_state_dict(
        _strip_ptnet_prefix(state), strict=False
    )
    if missing or unexpected:
        print(
            f"[警告] 权重与 style={style} 的网络结构不完全匹配："
            f"缺失 {len(missing)} 个键、多余 {len(unexpected)} 个键；"
            f"请确认权重文件是否由同一 style 训练得到。"
        )
    print(f"已加载特征权重: {path}（PointNet 类型: {style}）")


def build_pointnet(
    style: str = STYLE_LK,
    pre_weights: str | None = None,
    device: str | None = None,
    **feat_kwargs: object,
) -> PointNet:
    """构造特征主干（PointNet 兼容包装器），可选加载预训练特征权重。

    Args:
        style: ``lk`` / ``yanx27`` / ``pn2`` / ``pn2_msg``（后两者为 PointNet++）。
        pre_weights: 预训练特征权重路径（可选）；风格不一致会报错。
        device: 缺省时用 :func:`utils.device.get_default_device`（GPU 优先）。
        **feat_kwargs: 特征主干参数，按风格自动筛选（见 :func:`_feature_kwargs`）：
            ``lk`` 认 ``dim_k``；``pn2`` / ``pn2_msg`` 认 ``num_points`` /
            ``normal_channel``；不属于该风格的参数会被忽略。

    Returns:
        已放到目标设备的 :class:`model.pointnet_adapter.PointNet` 实例。
    """
    _check_style(style)
    if device is None:
        device = get_default_device()

    feat = _feature_kwargs(style, feat_kwargs)
    if style in (STYLE_PN2, STYLE_PN2_MSG) and "num_points" not in feat:
        # [2026-11 新增] npoint 由构造参数决定；不传就按 1024 点假设（npoint=512/128）。
        # 实际输入点数不同（尤其更少）时 FPS 会重复选点，这里提前提示。
        print(
            "[提示] 未指定 num_points：PointNet++ 将按默认 1024 点构造"
            "（sa1.npoint=512, sa2.npoint=128）。若实际输入点数不同，"
            "请显式传 num_points=N。"
        )
    net = create_pointnet(style=style, **feat).to(device)
    if pre_weights:
        _load_feature_weights(net, pre_weights, style, device)
    return net


def build_lk(version="v2", pre_weights=None, device=None, style=STYLE_LK, **kw):
    """构造 lk / v2 配准网络（特征主干 + LK 迭代器），可选加载预训练特征权重。

    Args:
        version: 模型版本，**缺省 ``v2``**（``lk`` 为论文复刻版；也接受
            ``pointnetlk`` / ``pointnetlkv2``）。
        pre_weights: 预训练特征权重路径（可选）。
        device: 缺省时自动取默认设备（GPU 优先，无则 CPU）。
        style: 底层特征网络风格（见 :func:`build_pointnet`）。
        **kw: 特征主干参数（``dim_k`` / ``num_points`` / ``normal_channel``）会被
            挑出并忽略不适用者；其余参数原样传给 ``PointNetLK`` / ``PointNetLKV2``
            （如 ``learn_delta``）。
    """
    version = normalize_version(version)
    _check_style(style)

    kw = dict(kw)
    feat_kwargs = _feature_kwargs(style, kw)
    for key in _FEAT_KEYS:
        kw.pop(key, None)

    net = build_pointnet(
        style=style, pre_weights=pre_weights, device=device, **feat_kwargs
    )
    cls = PointNetLK if version == "lk" else PointNetLKV2
    return cls(net, **kw).to(module_device(net))
