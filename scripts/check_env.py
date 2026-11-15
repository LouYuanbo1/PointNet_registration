"""环境自检脚本：确认本机能否跑通本项目的训练 / 评测 / 演示。

一句话：不训练、不改环境，只打印 Python / CUDA / PyTorch / PyTorch3D 的
可用性与最小运算自检结果，用来排查「脚本为什么跑不起来 / 跑得慢」。

本脚本**没有任何命令行参数**，直接运行：
    python scripts/check_env.py

检查项与阅读方式
----------------
1) Python
   版本与操作系统平台。后续脚本用到较新的类型标注语法，版本过旧可能直接报 SyntaxError。

2) CUDA
   - `CUDA 可用 : True`  → 后续脚本默认在 GPU 上建模型、搬数据（见 utils/device.py）。
   - `CUDA 可用 : False` → 仍能跑，但全部计算回退 CPU，会明显变慢。
   同时打印 CUDA 版本、GPU 数量、每张卡的显存与算力：
   - 显存小 → 训练时调小 --batch / --num_points；
   - 算力低 → PointNet++ 的 FPS、LK 的多次前向会更慢。
   若显示不可用但机器有 GPU，请先查驱动，再确认安装的不是 CPU-only 版 torch
   （下面 `CUDA 构建 : 否` 即 CPU 版）。

3) PyTorch
   版本、安装路径、是否 CUDA 构建、cuDNN 版本；并做两个最小自检：
   - 1024×1024 矩阵乘（GPU 版会做 device 计算并 synchronize）；
   - 自动求导（y = sum(x²) 的梯度是否正确）。
   这两项失败通常意味着 torch 安装损坏或与 CUDA 驱动不匹配。

4) PyTorch3D
   ICP 精配准依赖。若导入失败：
   - train_pointnetlk.py 不受影响（训练不需要 ICP）；
   - benchmark_registration.py / example_pipeline.py 的「仅 ICP」「粗配准 + ICP」
     两列会先尝试 CPU 回退，仍失败则报错。
   同时用 rotation_6d_to_matrix 做一次正交性验证，确认扩展算子可调用。

正常输出大致如下
----------------
    CUDA 可用      : True
    GPU 数量       : 1
    PyTorch 版本   : 2.7.1+cu118
    PyTorch3D 版本 : 0.7.9

注意事项
--------
- 本脚本只读检测：不安装依赖、不改任何配置、不写文件。
- GPU 自检会用少量显存（约 1024×1024 矩阵），不会影响后续训练。
- 依赖缺失请按 README 安装；pytorch3d 必须与 torch/CUDA 版本匹配。
"""

import platform
import sys


def print_header(title: str) -> None:
    print("=" * 60)
    print(title)
    print("=" * 60)


def check_python() -> None:
    print_header("Python")
    print(f"Python 版本     : {sys.version}")
    print(f"系统平台       : {platform.platform()}")
    print()


def check_cuda() -> None:
    print_header("CUDA")
    try:
        import torch

        print(f"CUDA 可用      : {torch.cuda.is_available()}")
        print(f"CUDA 版本      : {torch.version.cuda}")
        print(f"GPU 数量       : {torch.cuda.device_count()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                print(f"  - 设备 {i}: {torch.cuda.get_device_name(i)}")
                props = torch.cuda.get_device_properties(i)
                total_mem_gb = props.total_memory / (1024 ** 3)
                print(f"      显存(约)  : {total_mem_gb:.2f} GB")
                print(f"      算力      : {props.major}.{props.minor}")
        else:
            print("当前没有可用的 CUDA 设备（可能为 CPU-only 安装或因驱动问题不可用）。")
    except ImportError:
        print("未导入 torch，无法检测 CUDA。")
    print()


def check_pytorch() -> None:
    print_header("PyTorch")
    try:
        import torch

        print(f"PyTorch 版本   : {torch.__version__}")
        print(f"安装路径       : {torch.__file__}")
        cuda_built = torch.backends.cuda.is_built()
        print(f"CUDA 构建     : {'是' if cuda_built else '否'}")
        cudnn_ver = torch.backends.cudnn.version()
        print(f"cuDNN 版本    : {cudnn_ver if cudnn_ver else '未检测到'}")

        # 用 GPU 做一次简单张量运算验证（若可用）
        if torch.cuda.is_available():
            device = torch.device("cuda")
            a = torch.randn(1024, 1024, device=device)
            b = torch.randn(1024, 1024, device=device)
            c = a @ b
            torch.cuda.synchronize()
            print(f"GPU 矩阵乘法验证: OK, 结果 shape = {tuple(c.shape)}, "
                  f"sum = {c.sum().item():.4f}")
        else:
            a = torch.randn(1024, 1024)
            c = a @ a
            print(f"CPU 矩阵乘法验证: OK, 结果 shape = {tuple(c.shape)}")

        # 验证自动求导是否正常
        x = torch.randn(3, requires_grad=True)
        y = (x ** 2).sum()
        y.backward()
        print(f"自动求导验证   : OK, grad = {x.grad.tolist()}")
    except ImportError:
        print("PyTorch 未安装！请先安装：pip install torch")
    print()


def check_pytorch3d() -> None:
    print_header("PyTorch3D")
    try:
        import pytorch3d

        print(f"PyTorch3D 版本 : {pytorch3d.__version__}")
        print(f"安装路径       : {pytorch3d.__file__}")

        from pytorch3d.transforms import rotation_6d_to_matrix
        import torch

        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        print(f"PyTorch3D 测试设备: {device}")

        # 简单验证：6D 旋转 -> 旋转矩阵
        rot6d = torch.randn(2, 6, device=device)
        R = rotation_6d_to_matrix(rot6d)
        # 检查正交性：R^T @ R 应接近单位阵
        I = torch.eye(3, device=device)
        err = (R.transpose(1, 2) @ R - I).abs().max().item()
        print(f"rotation_6d_to_matrix 验证: OK, 正交误差 = {err:.2e}")
    except ImportError:
        print("PyTorch3D 未安装或导入失败。")
    print()


def main() -> None:
    print_header("环境检测开始")
    print()
    check_python()
    check_cuda()
    check_pytorch()
    check_pytorch3d()
    print_header("检测结束")


if __name__ == "__main__":
    main()