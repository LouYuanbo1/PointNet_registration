"""设备选择工具：能上 GPU 就用 GPU，否则回退 CPU。

单独成模块的原因：``utils.transforms`` / ``utils.metrics`` 等纯计算工具也需要
默认设备。若从 :mod:`utils.builders` 导入，会连带拉起整个 ``model`` 包，形成
"纯工具 -> 网络装配 -> 模型" 的逆向依赖（此前 ``import utils.transforms`` 会
加载全部 model 模块）。
"""

from __future__ import annotations

import torch
from torch import nn


def get_default_device() -> str:
    """返回默认设备：CUDA 可用则用 ``"cuda"``，否则回退 ``"cpu"``。"""
    return "cuda" if torch.cuda.is_available() else "cpu"


def module_device(module: nn.Module, default: str | None = None) -> torch.device:
    """返回模块参数所在设备；模块没有参数时回退 ``default`` / 默认设备。"""
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device(default or get_default_device())


def sync_device(device: object) -> None:
    """若目标是 CUDA 设备则同步（用于精确计时；CPU 上什么也不做）。

    兼容 ``"cuda"`` / ``"cuda:1"`` / ``torch.device`` 三种写法。
    """
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
