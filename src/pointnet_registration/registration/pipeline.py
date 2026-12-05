"""基于 :mod:`model` 的点云配准流水线：PointNetLK 粗配准 + pypose ICP 精配准。

设计说明：
- 算法/网络在 :mod:`model`，李群算子在 :mod:`lie`；本模块只做「编排」：
    1. 用粗配准网络（``version="v2"`` 默认，即 PointNetLKV2；``"lk"`` 为论文
       复刻的 PointNetLK）估计 ``src -> tgt`` 的位姿；
    2. 把粗位姿作为初值，交给 pypose 的 batch ICP 精化（``pypose.module.ICP``，
       SVD + 最近邻，批维并行）；
    3. pypose 直接返回含初值的完整变换，无需手动组合。
- 设备策略：自建特征网络时默认 GPU（``utils.device.get_default_device``，无 GPU
  自动回退 CPU）；传入现成网络时跟随其参数所在设备；:meth:`register` 会把输入
  点云搬到该设备，调用方无需自己保证 CPU/GPU 一致。

用法：
    >>> from registration.pipeline import PointCloudRegistrationPipeline
    >>> pipe = PointCloudRegistrationPipeline(style="pn2", num_points=1024)
    >>> out = pipe.register(src, tgt)          # src/tgt: (N,3) 或 (B,N,3)
    >>> R, t = out["R_fine"], out["T_fine"]
"""

from __future__ import annotations

import torch
from torch import Tensor

from pointnet_registration.model.pointnet_adapter import STYLE_LK
from pointnet_registration.model.pointnetlk import PointNetLK
from pointnet_registration.model.pointnetlk_v2 import PointNetLKV2
from pointnet_registration.utils.builders import build_pointnet
from pointnet_registration.utils.checkpoints import normalize_version
from pointnet_registration.utils.device import module_device


def _run_pypose_icp(
    src: Tensor,
    tgt: Tensor,
    init: Tensor,
    *,
    max_iterations: int,
    relative_rmse_thr: float,
    verbose: bool,
) -> tuple[Tensor, Tensor, Tensor, bool]:
    """调用 pypose 的 batch ICP（惰性导入以降低模块首载开销）。

    src / tgt: (B, N, 3)；init: (B, 4, 4) 初值变换（如粗配准结果）。
    ``pypose.module.ICP`` 在批维上并行做 KNN + SVD，传 init 后返回的即
    src -> tgt 的完整变换（初值已计入），无需再手动组合两次变换。

    Returns:
        (R, t, rmse, converged)：R (B,3,3)、t (B,3)；
        rmse (B,) 为最终最近邻 RMSE（最近邻平方距离取均值的平方根）；
        converged 为批级布尔（stepper 提前退出即视为收敛）。
    """
    import pypose as pp

    # 收敛语义：相对 RMSE 改善低于阈值时，patience=1 立即触发提前退出。
    # tol 设为极小的绝对损失容差，避免把「未完全对齐」误判为收敛。
    stepper = pp.utils.ReduceToBason(
        steps=max_iterations,
        patience=1,
        decreasing=relative_rmse_thr,
        tol=1.0e-10,
        verbose=verbose,
    )
    solver = pp.module.ICP(stepper=stepper)
    T_est = solver(src, tgt, init=pp.mat2SE3(init))

    mat = T_est.matrix()  # (B, 4, 4)
    R = mat[:, :3, :3].contiguous()
    t = mat[:, :3, 3].contiguous()

    # 用 pypose 的最近邻求最终 RMSE（knn 返回平方距离，取 sqrt 还原 RMSE）
    Xt = torch.matmul(src, R.transpose(1, 2)) + t.unsqueeze(1)
    dist, _ = pp.knn(Xt, tgt, k=1)
    rmse = dist.squeeze(-1).sqrt().mean(dim=-1)
    converged = stepper.steps < max_iterations  # 提前退出 = 已经收敛
    return R, t, rmse, bool(converged)


def iterative_fine(
    src: Tensor,
    tgt: Tensor,
    R: Tensor | None = None,
    T: Tensor | None = None,
    *,
    max_iterations: int = 50,
    relative_rmse_thr: float = 5.0e-3,
    estimate_scale: bool = False,
    verbose: bool = False,
) -> dict:
    """独立的 pypose ICP 精配准（可先用粗位姿初始化，批量并行）。

    Args:
        src: 待配准（移动）点云，形状 (N, 3) 或 (B, N, 3)。
        tgt: 模板（固定）点云，形状 (N, 3) 或 (B, N, 3)。
        R:   初值旋转，形状 (3, 3) 或 (B, 3, 3)；None 表示单位阵。
        T:   初值平移，形状 (3,) 或 (B, 3)；None 表示零平移。
        max_iterations:   ICP 最大迭代次数（pypose stepper 的 steps）。
        relative_rmse_thr: 相对 RMSE 收敛阈值（改善低于该值时提前退出）。
        estimate_scale:     是否估计相似变换缩放。pypose 的 ICP 仅支持刚体（SE3），
                            因此 True 不受支持，会直接报错。
        verbose:            是否打印每轮迭代信息。

    Returns:
        dict，键为：
            ``R`` / ``T``：  最终的旋转/平移（维度与输入一致，单样本已压平）；
            ``s``：           缩放（恒为 1，pypose 只做刚体变换）；
            ``rmse``：         最终最近邻 RMSE；
            ``converged``：    是否收敛（批样本为逐样本 bool 张量，单样本为 bool）；
            ``Xt``：           施加最终变换后的源点云。
    """
    single = src.dim() == 2
    S = src.unsqueeze(0) if single else src  # (B, N, 3)
    Tg = tgt.unsqueeze(0) if single else tgt
    batch = S.shape[0]
    device, dtype = S.device, S.dtype

    if estimate_scale:
        raise NotImplementedError(
            "pypose 的 ICP 仅支持刚体变换（SE3），estimate_scale=True 不受支持。"
        )

    # 初值（粗位姿）：(B, 3, 3) 旋转、(B, 3) 平移，组装成 (B, 4, 4) 交给 pypose。
    if R is None:
        R0 = torch.eye(3, device=device, dtype=dtype).expand(batch, 3, 3).clone()
    else:
        R0 = R.unsqueeze(0) if single else R
    if T is None:
        T0 = torch.zeros(batch, 3, device=device, dtype=dtype)
    else:
        T0 = T.unsqueeze(0) if T.dim() == 1 else T
    R0 = R0.to(device=device, dtype=dtype)
    T0 = T0.to(device=device, dtype=dtype)
    init = torch.eye(4, device=device, dtype=dtype).expand(batch, 4, 4).clone()
    init[:, :3, :3] = R0
    init[:, :3, 3] = T0

    # pypose 的 ICP 以 init 为初值并直接返回 src -> tgt 的完整变换（已含粗位姿）。
    R_fin, T_fin, rmse, conv = _run_pypose_icp(
        S,
        Tg,
        init,
        max_iterations=max_iterations,
        relative_rmse_thr=relative_rmse_thr,
        verbose=verbose,
    )
    R_fin = R_fin.to(device=device, dtype=dtype)
    T_fin = T_fin.to(device=device, dtype=dtype)
    rmse = rmse.to(device=device, dtype=dtype)
    Xt = torch.matmul(S, R_fin.transpose(1, 2)) + T_fin.unsqueeze(1)

    s = torch.ones(batch, device=device, dtype=dtype)
    conv_out: object = (
        bool(conv)
        if single
        else torch.full((batch,), conv, device=device, dtype=torch.bool)
    )

    def _sq(x) -> object:
        """单样本输入时去掉批维；对标量（如 bool / float）原样返回。"""
        if not single:
            return x
        try:
            return x[0]
        except TypeError:
            return x

    return {
        "R": _sq(R_fin),
        "T": _sq(T_fin),
        "s": _sq(s),
        "rmse": _sq(rmse),
        "converged": conv_out,
        "Xt": _sq(Xt),
    }


def _first(x: object) -> object:
    """取批维的第 0 个样本；标量（bool / 0 维张量）原样返回。

    ``PointCloudRegistrationPipeline.register`` 在单样本输入时，会把外部补过批维
    的 (1, N, 3) 交给 :func:`iterative_fine`，后者不会再压平，因此这里统一按
    「单样本」契约压平精配准结果。
    """
    if isinstance(x, torch.Tensor) and x.dim() > 0:
        return x[0]
    if isinstance(x, list):
        return x[0] if x else None
    return x


class PointCloudRegistrationPipeline:
    """粗配准（PointNetLK / PointNetLKV2）+ 精配准（pypose ICP）一体化流程。

    特征主干通过 :func:`utils.builders.build_pointnet` 统一构造（兼容
    ``lk`` / ``yanx27`` / ``pn2`` / ``pn2_msg`` 四种风格，后两者为 PointNet++）。

    Attributes:
        pointnet: 特征网络（:class:`model.pointnet_adapter.PointNet`）。
        lk:       粗配准网络（PointNetLK 或 PointNetLKV2，由 ``version`` 决定）。
        device:   网络所在设备；``register`` 会把输入点云搬到该设备。
        version:  粗配准网络版本（``lk`` / ``v2``）。
    """

    def __init__(
        self,
        pointnet: object | None = None,
        *,
        version: str = "v2",
        style: str = STYLE_LK,
        dim_k: int = 1024,
        device: str | None = None,
        max_coarse_iter: int = 10,
        coarse_xtol: float = 1.0e-7,
        **pointnet_kwargs: object,
    ) -> None:
        """构造流水线。

        Args:
            pointnet: 现成的特征网络（PointNet 兼容包装器）。为 None 时按
                style/device 自动构造。
            version: 粗配准网络版本：``v2`` = PointNetLKV2（默认），``lk`` = PointNetLK
                （也接受 ``pointnetlk`` / ``pointnetlkv2``）。
            style: 自建特征网络时使用的编码器风格（lk / yanx27 / pn2 / pn2_msg）。
            dim_k: 全局特征维度（默认 1024，仅 ``lk`` 风格使用）。
            device: 自建网络时的目标设备；None 表示 GPU 优先、无 GPU 回退 CPU。
                传入现成 ``pointnet`` 时忽略此参数（跟随网络参数所在设备）。
            max_coarse_iter: 粗配准最大迭代次数。
            coarse_xtol: 粗配准收敛阈值（twist 增量范数）。
            **pointnet_kwargs: 传给 :func:`utils.builders.build_pointnet` 的其余参数
                （PointNet++ 可传 ``num_points`` / ``normal_channel``）。
        """
        version = normalize_version(version)

        if pointnet is None:
            pointnet = build_pointnet(
                style=style, device=device, dim_k=dim_k, **pointnet_kwargs
            )
        self.pointnet = pointnet
        self.device = module_device(pointnet)
        self.version = version
        cls = PointNetLKV2 if version == "v2" else PointNetLK
        self.lk = cls(pointnet).to(self.device)
        self.max_coarse_iter = max_coarse_iter
        self.coarse_xtol = coarse_xtol

    def _coarse(self, src: Tensor, tgt: Tensor):
        """用粗配准网络求映射 src→tgt 的位姿。

        ``PointNetLK.forward(p0, p1)`` 估计使 ``g(p1) ≈ p0`` 的位姿 g，
        因此把 ``p0=tgt``、``p1=src`` 传入，得到把 src 对齐到 tgt 的变换。

        Returns:
            (R, t, history)：R (B,3,3)、t (B,3)、history (M,B,4,4)。
        """
        self.lk(tgt, src, maxiter=self.max_coarse_iter, xtol=self.coarse_xtol)
        g = self.lk.g  # (B, 4, 4)
        R = g[:, :3, :3].contiguous()  # (B, 3, 3)
        t = g[:, :3, 3].contiguous()  # (B, 3)
        return R, t, self.lk.g_series

    def register(
        self,
        src: Tensor,
        tgt: Tensor,
        *,
        max_icp_iter: int = 50,
        relative_rmse_thr: float = 5.0e-3,
        estimate_scale: bool = False,
        verbose: bool = False,
    ) -> dict:
        """对 src 到 tgt 执行完整配准：先粗后精。

        Args:
            src: 待配准（移动）点云，形状 (N, 3) 或 (B, N, 3)。
            tgt: 模板（固定）点云，形状 (N, 3) 或 (B, N, 3)。
            max_icp_iter:     ICP 最大迭代次数。
            relative_rmse_thr: ICP 相对 RMSE 收敛阈值。
            estimate_scale:    是否估计缩放。
            verbose:           是否打印 ICP 细节。

        Note:
            输入会在本方法内被搬到 ``self.device``（GPU 默认），调用方不必保证
            与网络同设备。

        Returns:
            dict：
                ``R_coarse`` / ``T_coarse``：粗配准旋转/平移；
                ``R_fine`` / ``T_fine``：    精配准（组合后）旋转/平移；
                ``s_fine``：                 精配准缩放；
                ``rmse``：                   精配准最终 RMSE；
                ``converged``：              精配准是否收敛；
                ``Xt``：                     施加最终变换后的源点云；
                ``history``：                PointNetLK 的位姿序列 (M, B, 4, 4)。
            单样本输入时各张量压平（不带批维）。
        """
        src = src.detach().to(device=self.device, dtype=torch.float32)
        tgt = tgt.detach().to(device=self.device, dtype=torch.float32)
        single = src.dim() == 2
        S = src.unsqueeze(0) if single else src
        Tg = tgt.unsqueeze(0) if single else tgt

        # 1. 粗配准
        R_c, T_c, history = self._coarse(S, Tg)

        # 2. 精配准（pypose ICP，以粗位姿为初值）
        fine = iterative_fine(
            S,
            Tg,
            R_c,
            T_c,
            max_iterations=max_icp_iter,
            relative_rmse_thr=relative_rmse_thr,
            estimate_scale=estimate_scale,
            verbose=verbose,
        )

        return {
            "R_coarse": R_c[0] if single else R_c,
            "T_coarse": T_c[0] if single else T_c,
            "R_fine": fine["R"] if not single else _first(fine["R"]),
            "T_fine": fine["T"] if not single else _first(fine["T"]),
            "s_fine": fine["s"] if not single else _first(fine["s"]),
            "rmse": fine["rmse"] if not single else _first(fine["rmse"]),
            "converged": fine["converged"] if not single else _first(fine["converged"]),
            "Xt": fine["Xt"] if not single else _first(fine["Xt"]),
            "history": history,
        }
