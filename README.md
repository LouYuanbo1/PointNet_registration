# PointNet_registration

基于 [PointNet](https://arxiv.org/abs/1612.00593) 的点云配准（Point Cloud Registration）研究项目，
实现了 **PointNetLK** 这一基于李群/李代数、通过特征空间最小化实现配准的深度网络，
并在此基础上进行优化与拓展，同时提供了与 **ICP 迭代最近点算法** 的完整对比。

本项目以**点云配准本身**为训练目标（而非分类/分割），通过端到端训练学习「利于 LK 迭代配准」的全局特征，
支持：
- **PointNetLK（忠实复刻论文）** 与 **PointNetLKV2（向量化优化版）** 两种配准网络；
- **可切换的特征主干**：经典 PointNet（`lk` / `yanx27` 风格）与分层 **PointNet++**（`pn2` 单尺度 SSG / `pn2_msg` 多尺度 MSG）；
- **PointNetLK 粗配准 + pypose ICP 精配准** 的完整流水线；
- 多种配准策略的批量评测与可视化对比（旋转/平移误差、RMSE、Hausdorff / Chamfer 距离等）。

---

## 目录结构

```
PointNet_registration/
├── src/                                     # 源码根目录（uv src-layout 管理）
│   └── pointnet_registration/               #   项目包
│       ├── model/                           #   网络定义（仅负责网络，装配由 utils.builders 完成）
│       │   ├── pointnet_adapter.py          #     PointNet 统一兼容层（自动适配 lk / yanx27 / pn2 / pn2_msg）
│       │   ├── pointnet/                    #     经典 PointNet 编码器子包
│       │   │   ├── pointnet_lk_style.py     #       PointNet_features（PointNetLK 论文原实现风格）
│       │   │   └── pointnet_yanx27_style.py #       PointNetEncoder（yanx27 风格）
│       │   ├── pointnet2/                   #     分层 PointNet++ 编码器子包（PointNetPP，SSG / MSG 两用）
│       │   ├── pointnetlk.py                #     PointNetLK（忠实复刻论文实现）
│       │   ├── pointnetlk_v2.py             #     PointNetLK V2（向量化雅可比 + 逐样本收敛）
│       │   └── __init__.py
│       ├── lie/                             #   李群 / 李代数算子（SE(3) / SO(3)）
│       │   ├── se3.py                       #     SE(3) 指数映射 / 李代数（twist）
│       │   ├── so3.py                       #     SO(3) 罗德里格斯旋转等
│       │   ├── invmat.py
│       │   └── sinc.py
│       ├── registration/                    #   配准编排（编排，不含算法复刻）
│       │   ├── pipeline.py                  #     PointNetLK/LKV2 粗配准 + pypose ICP 精配准流水线
│       │   └── __init__.py
│       ├── utils/                           #   工具（设备 / 命名 / 装配 / 指标 / 变换 / 数据）
│       │   ├── device.py                    #     设备选择（GPU 优先、回退 CPU）与计时同步
│       │   ├── checkpoints.py               #     checkpoint 命名 / 查找 / 权重路径解析（纯标准库）
│       │   ├── builders.py                  #     网络装配（build_pointnet / build_lk + 预训练权重加载）
│       │   ├── metrics.py                   #     评测指标（旋转/平移误差、Chamfer、Hausdorff）
│       │   ├── transforms.py                #     随机刚体真值生成、刚体变换施加
│       │   ├── data.py                      #     ModelNet40 点云数据加载与数据集封装
│       │   └── __init__.py
│       ├── scripts/                         #   可执行脚本（用 uv run python -m pointnet_registration.scripts.xxx 运行）
│       │   ├── check_env.py                 #     环境检测（Python / CUDA / PyTorch / pypose）
│       │   ├── train_pointnetlk.py          #     端到端配准训练
│       │   ├── example_pipeline.py          #     端到端配准演示（粗配准 + ICP 对比）
│       │   ├── benchmark_registration.py    #     批量评测（多种策略对比）
│       │   └── view_checkpoint.py           #     查看 / 对比 checkpoint 信息
│       └── __init__.py
├── pyproject.toml          # 项目元数据 + 依赖声明（uv 的构建与依赖入口）
├── uv.lock                 # 依赖锁文件（uv sync 据此精确还原环境）
├── .python-version         # 项目指定的 Python 版本（3.12）
├── data/                   # 数据集（仓库外维护，见 .gitignore）
│   └── modelnet40_normal_resampled/
├── checkpoints/            # 训练产物 .pt 权重（命名：pointnetlk<版本>_<PointNet类型>_<YYYYMMDD>[_opt].pt）
│   ├── pointnetlkv2_lk_20261026.pt
│   └── pointnetlkv2_lk_20261026_opt.pt
├── LICENSE
└── README.md
```

---

## 核心概念

### 配准网络：PointNetLK

[PointNetLK](https://arxiv.org/abs/1903.00311) 将点云配准建模为**点云全局特征空间的配准问题**：

1. 待求解的刚体变换被参数化为 SE(3) 的李代数 twist `(w₁,w₂,w₃,v₁,v₂,v₃)`（6 维）；
2. 用 PointNet 提取源点云与目标点云的全局特征 `f(p0)`、`f(p1)`；
3. 用**后向差分**近似特征关于该 6 维参数的一阶雅可比矩阵 `J`；
4. 通过伪逆求解线性化方程 `J·dx = -r`（`r` 为特征残差），迭代更新位姿直至收敛。

在本项目中实现了两个版本：

| 版本 | 文件 | 说明 |
| ---- | ---- | ---- |
| `PointNetLK` | `model/pointnetlk.py` | **论文原实现的忠实复刻**，保留 batch 级收敛门限、逐样本循环构造雅可比扰动等原始语义，便于复现论文实验。 |
| `PointNetLKV2` | `model/pointnetlk_v2.py` | **优化实现**：把雅可比扰动矩阵构造成负对角张量一次调用 `se3.Exp` 去掉逐样本循环（数学等价、批量更快）；引入逐样本收敛掩码 `active`，难样本不再拖慢全局，已收敛样本提前终止。 |

两种网络共用同一套李群/李代数算子（`lie/` 模块）。

### PointNet 特征网络兼容层

`model/pointnet_adapter.py` 提供统一的 `PointNet` 包装器，使任意一种 PointNet / PointNet++ 风格都能被 PointNetLK 直接使用（自动统一输入转置、元组取值与训练/推理切换）：

- `pointnet.pointnet_lk_style.PointNet_features` —— 输入 `[B, N, 3]`，输出 `[B, K]`（PointNetLK 论文约定）；
- `pointnet.pointnet_yanx27_style.PointNetEncoder` —— 输入 `[B, D, N]`（通道在前），返回 `(feat, trans)`；
- `pointnet2.PointNetPP` —— 分层 PointNet++，输入 `[B, 3, N]` 输出 `[B, 1024]`，`msg=False/True` 分别对应 SSG（单尺度）与 MSG（多尺度）。

对应的 `--style` 取值为 `lk` / `yanx27` / `pn2` / `pn2_msg`；`utils.builders.build_pointnet` 会按风格选择构造参数（`lk` 用 `dim_k`，PointNet++ 用 `num_points`），并在加载预训练权重时校验风格是否一致。

### 配准流水线

`registration/pipeline.py` 将算法全部下沉到 `model` 与 `lie`，仅做「编排」：

1. 用粗配准网络（`--version` 选择，默认 `v2`=PointNetLKV2，`lk`=PointNetLK）对 `src` 与 `tgt` 做粗配准，得到粗位姿；
2. 把粗位姿作为初值，交给 **pypose 的 batch ICP**（`pypose.module.ICP`，SVD + 最近邻，批维并行）精化；
3. pypose 直接返回含初值的完整 src→tgt 变换，无需手动组合两次变换。

设备策略：自建网络默认用 GPU（`utils.device.get_default_device`，无 GPU 自动回退 CPU），`register()` 会把输入点云搬到网络所在设备；传入现成网络时跟随其参数设备。

与「仅 ICP（单位阵初值）」相比，粗配准能把接近/超过 90° 或远离初值的目标先拉进收敛盆，从而显著提升局部方法 ICP 的鲁棒性。

---

## 安装与环境

本项目使用 [uv](https://docs.astral.sh/uv/) 管理 Python 版本与依赖：依赖声明在 `pyproject.toml`，精确版本锁定在 `uv.lock`，Python 版本由 `.python-version` 指定（3.12），虚拟环境位于项目内 `.venv/`。

### 一次性同步环境

```bash
# 项目根目录下执行：自动创建 .venv 并按 uv.lock 精确安装全部依赖（含项目本身，src-layout 可编辑安装）
uv sync
```

> **提示**：`pyproject.toml` 里 torch / torchvision / torchaudio 已通过 `[[tool.uv.index]]` 指定从 PyTorch 官方 `cu126` 索引下载，`uv sync` 会自动装好 CUDA 12.6 版 PyTorch，无需手动指定。

### 增删依赖（会同步更新 uv.lock 与 .venv）

```bash
uv add pypose            # 新增依赖
uv remove numpy          # 移除依赖
uv sync                  # 重新锁定时钟并同步虚拟环境
```

### 运行脚本

```bash
# uv run 自动使用 .venv 里的解释器（等效旧版 python scripts/xxx.py）
uv run python -m pointnet_registration.scripts.check_env
```

依赖一览（最终版本以 `uv.lock` 为准）：

| 包 | 说明 |
| ---- | ---- |
| `numpy` | 基础数值计算 |
| `torch` | 深度学习框架（含 torchvision / torchaudio，cu126 索引） |
| `pypose` | batch ICP 精配准（纯 torch 实现，批维并行） |

> **注意**：`pypose` 为纯 torch 实现，无需与 CUDA 版本强绑定；安装后可运行 `uv run python -m pointnet_registration.scripts.check_env` 做一次最小自检。

### 检查环境

```bash
uv run python -m pointnet_registration.scripts.check_env
```

该脚本会打印 Python、CUDA、PyTorch、pypose 是否可用及设备信息，并用一个最小 batch ICP 自检确认求解可用；支持 GPU 时自动用 GPU，无 GPU 自动回退 CPU。

---

## 数据准备

本项目使用 **ModelNet40 点云数据集**，约定数据目录结构如下：

```
data/
└── modelnet40_normal_resampled/
    ├── modelnet40_train.txt
    ├── modelnet40_test.txt
    └── <类别>/
        └── <类别>_打开编号.txt   # 每行一个点：x y z
```

可通过以下方式获取：

```bash
# 下载并解压后放到项目 data/ 目录下
wget https://shapenet.cs.stanford.edu/media/modelnet40_normal_resampled.zip
mkdir -p data
unzip modelnet40_normal_resampled.zip -d data/
```

数据集加载逻辑封装在 `utils/data.py`（`locate_modelnet40` / `ModelNet40PointCloud`），会自动做去中心、**单位球归一**（`max ||p|| = 1`，与 yanx27 / PointNet++ 原始预处理一致）与降采样。

> **注意**：归一化已从早期的「`max|coord|` 立方体归一」改为「单位球归一」。在该改动之前训练的 checkpoint 与当前预处理不一致，建议重新训练后再评测。

---

## 快速开始

### 1. 训练 PointNetLK 特征网络

训练直接以**配准本身**为优化目标：读取 ModelNet40 点云作为模板 `p0`，随机生成真值刚体变换 `igt` 得到配对点云 `p1 = igt * p0`，损失为使网络估计位姿 `g` 满足 `comp(g, igt) = |g·igt - I| → 0`。

```bash
cd PointNet_registration

# 默认训练：v2（PointNetLKV2）+ lk 特征主干，30 轮
uv run python -m pointnet_registration.scripts.train_pointnetlk --epochs 30

# 训练论文复刻版 PointNetLK + lk 特征主干
uv run python -m pointnet_registration.scripts.train_pointnetlk --version lk --epochs 30

# v2 + PointNet++（SSG）特征网络
uv run python -m pointnet_registration.scripts.train_pointnetlk --style pn2 --epochs 30

# 4GB 显卡（如 RTX 2050）：提高批大小会 OOM，用梯度累积保持等效批大小 8
uv run python -m pointnet_registration.scripts.train_pointnetlk --style pn2 --batch 2 --accum_steps 4 --epochs 30

# v2 + PointNet++（MSG）特征网络，并断点续训
uv run python -m pointnet_registration.scripts.train_pointnetlk --style pn2_msg --epochs 30 --resume

# 用预训练特征权重初始化（微调时学习率会自动降为 1e-4；风格须与 --style 一致）
uv run python -m pointnet_registration.scripts.train_pointnetlk --version lk --weights ./checkpoints/pointnetlk_lk_20261026.pt
```

常用参数（命令行参数，均有默认值）：

| 参数 | 默认值 | 说明 |
| ---- | ---- | ---- |
| `--version` | `v2` | 模型版本：`v2`=PointNetLKV2（默认）、`lk`=PointNetLK（论文复刻；也可写 `pointnetlk` / `pointnetlkv2`） |
| `--style` | `lk` | PointNet 类型：`lk` / `yanx27` / `pn2`（PointNet++ SSG）/ `pn2_msg`（PointNet++ MSG） |
| `--epochs` | `30` | 训练轮数 |
| `--batch` | `8` | 批大小；显存不足就调小 |
| `--accum_steps` | `1` | 梯度累积步数：等效批大小 = `batch × accum_steps`，峰值显存仍按 `batch` 算（4GB 卡推荐 `--batch 2 --accum_steps 4`） |
| `--num_points` | `1024` | 每个点云采样点数 |
| `--lr` | `1e-3` | 学习率（指定 `--weights` 时自动降为 `1e-4`） |
| `--maxiter` | `10` | LK 迭代上限 |
| `--learn_delta` | 关 | 是否将差分步长作为可学习参数 |
| `--twist_mag` | `1.0` | 官方式 SE(3) 随机扰动幅度（弧度，对齐原论文 `RandomTransformSE3`），越大配准越难 |
| `--weights` | 无 | 预训练特征权重路径（可选） |
| `--root` | `./data` | ModelNet40 数据目录 |
| `--save` | `./checkpoints` | 权重保存目录 |
| `--resume` | 关 | 从 `--save` 下该 `version+style` 最新的 `_opt.pt` 断点续训 |
| `--seed` | `42` | 随机种子 |

**产物**（命名遵循 `pointnetlk<版本>_<PointNet类型>_<日期>[_opt].pt`：版本前缀 `lk` → `pointnetlk`、`v2` → `pointnetlkv2`；`<日期>` 精确到天，如 `20261026`）：

- `<save>/pointnetlk<version>_<style>_<YYYYMMDD>.pt`：特征权重（`net_features` 字段 + version/style/num_points 元信息，用于评测）；
- `<save>/pointnetlk<version>_<style>_<YYYYMMDD>_opt.pt`：完整快照（含优化器/调度器/轮次，仅用于 `--resume` 续训）。

例如 `--version v2 --style pn2` 会得到 `checkpoints/pointnetlkv2_pn2_20261026.pt` 与 `checkpoints/pointnetlkv2_pn2_20261026_opt.pt`。注意日期只精确到天，同一天重复训练同一 version/style 会覆盖已有文件。

### 2. 端到端配准演示

```bash
# --version 默认 v2（PointNetLKV2），--style 默认 lk
uv run python -m pointnet_registration.scripts.example_pipeline [--style lk|yanx27|pn2|pn2_msg] [--version lk|v2] [--weights path.pt]
```

对配准场景，对比三种策略：

- **A. 仅粗配准（PointNetLK 特征）**
- **B. 完整流水线（PointNetLK 粗配准 + pypose ICP 精配准）**
- **C. 仅 pypose ICP（单位阵初值，跳过粗配准）**

### 3. 批量评测

```bash
# 未训练：未提供权重时仍可运行（PointNetLK 用随机初始化，仅体现流程图）
uv run python -m pointnet_registration.scripts.benchmark_registration --batch 8 --num-samples 64

# 加载训练权重（训练后推荐；支持通配符，自动取最新匹配）
uv run python -m pointnet_registration.scripts.benchmark_registration --weights checkpoints/pointnetlkv2_lk_*.pt --batch 8 --num-samples 64

# 用 PointNet++（SSG）特征网络评测
uv run python -m pointnet_registration.scripts.benchmark_registration --style pn2 --weights checkpoints/pointnetlkv2_pn2_*.pt --batch 8 --num-samples 64
```

对同一批点云 `(B, N, 3)`，逐策略打印：耗时、旋转误差（度）、平移误差、最终最近邻 RMSE、是否收敛，以及配准后点云 vs 目标的 **Hausdorff 距离**与 **Chamfer 距离**。

常用参数：

| 参数 | 默认值 | 说明 |
| ---- | ---- | ---- |
| `--weights` | 无 | 训练好的 PointNetLK 特征权重 `.pt`（默认按 version/style 自动取最新匹配） |
| `--version` | `v2` | 模型版本：`lk` 或 `v2`（也可写 `pointnetlk` / `pointnetlkv2`） |
| `--style` | `lk` | PointNet 类型：`lk` / `yanx27` / `pn2`（PointNet++ SSG）/ `pn2_msg`（PointNet++ MSG） |
| `--root` | `./data` | 数据根目录 |
| `--split` | `test` | 评测数据划分：`train` / `test` |
| `--batch` | `8` | 批大小（控制显存占用） |
| `--num-samples` | `64` | 参与评测的点云样本总数 |
| `--num-points` | `1024` | 每个点云采样点数 N |
| `--mag` | `1.0` | 官方式 SE(3) 扰动幅度（弧度），越大配准越难 |
| `--max-coarse-iter` | `10` | PointNetLK 粗配准迭代上限 |
| `--max-icp-iter` | `50` | ICP 精配准迭代上限 |
| `--relative-rmse-thr` | `5e-3` | ICP 相对 RMSE 收敛阈值 |

### 4. 查看 checkpoint

```bash
uv run python -m pointnet_registration.scripts.view_checkpoint                           # 查看 checkpoints/ 下全部文件
uv run python -m pointnet_registration.scripts.view_checkpoint --version v2 --style pn2  # 只看 v2 + PointNet++ 的文件
uv run python -m pointnet_registration.scripts.view_checkpoint --detail                  # 并打印每个权重张量 shape
uv run python -m pointnet_registration.scripts.view_checkpoint --checkpoint checkpoints/pointnetlkv2_lk_20261026.pt
```

---


## 参考文献

- Charles R. Qi, Hao Su, Kaichun Mo and Leonidas J. Guibas. *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation*. **CVPR 2017**.
- Yuki Aoki†, Hunter Goforth†, Rangaprasad Arun Srivatsan and Simon Lucey. *PointNetLK: Robust & Efficient Point Cloud Registration using PointNet*. **CVPR 2019**.
- Yue Wang, Justin Solomon. *PRNet: Self-Supervised Learning for Partial-to-Partial Registration*.
- pypose `module.ICP` 文档：https://pypose.org/docs/main/generated/pypose.module.ICP.html

---

## 致谢与引用

本项目在实现过程中参考并借鉴了以下开源项目（均为 **MIT 协议**）：

- **PointNetLK**（[github.com/hmgoforth/PointNetLK](https://github.com/hmgoforth/PointNetLK)）—— PointNetLK 点云配准网络的论文官方实现，本项目的 `PointNetLK` / `PointNetLKV2` 及李群李代数算子均以其为参考基准。
- **Pointnet_Pointnet2_pytorch**（[github.com/yanx27/Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch)）—— 第三方 PointNet / PointNet++ 的 PyTorch 实现，本项目的 `pointnet_yanx27_style.PointNetEncoder` 以其 `pointnet_utils.py` 为蓝本做了配准场景精简。

（两者均以 MIT 协议发布，本项目的参考与改写遵循其许可条款。）

---

## 许可

本项目基于 **MIT License** 发布，详见 [LICENSE](LICENSE)。