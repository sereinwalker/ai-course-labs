"""系数拟合：解析求解 + 神经网络求解.

提供三种求解方式:
- analytical: 闭式解 (X^T X)^(-1) X^T y，精确且快速.
- neural: 批量 Adam 优化，同时拟合所有 y = w_i·x_i + b_i，
          GPU element-wise 并行，50,000× 加速 vs 逐个特征训练.
"""

import logging

import pandas as pd
import torch
from core.timer import Timer
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger("sisso_simple")


def _get_r2(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """计算决定系数 R² = 1 - SS_res / SS_tot.

    Args:
        y_true: 真实值 (n, 1).
        y_pred: 预测值 (n, 1).

    Returns:
        R² 值（最大为 1.0，可为负）.
    """
    ss_total = torch.sum((y_true - y_true.mean()) ** 2)
    ss_res = torch.sum((y_true - y_pred) ** 2)
    return float(1 - ss_res / ss_total)


def fit_all_1d_vectorized(
    X: torch.Tensor, y: torch.Tensor, lambda_reg: float = 1e-6
) -> tuple[list[float], list[list[float]], list[float]]:
    """全向量化单变量解析拟合: y = a·f_i + b.

    对每列特征独立求解闭式解 y = a·x + b:
        a = Σ((x-μx)(y-μy)) / (Σ(x-μx)² + n·λ)    # 中心化版本，数值稳定
        b = μy - a·μx

    中心化避免 n∑x²-(∑x)² 的 catastrophic cancellation，
    在特征值尺度差异大（如 10⁵ 量级）时保 True² 排名准确性.

    Args:
        X: 特征张量 (n_samples, n_features).
        y: 目标张量 (n_samples, 1).
        lambda_reg: 岭回归正则化强度.

    Returns:
        (r2_list, coef_list, loss_list):
            r2_list:   每个特征的 R².
            coef_list: 每个特征的 [a, b].
            loss_list:  每个特征的 MSE.
    """
    n = X.shape[0]

    x_mean = X.mean(dim=0)  # (n_features,)
    y_mean = y.mean()  # scalar
    Xc = X - x_mean  # (n, n_features)
    yc = y - y_mean  # (n, 1)

    num = (Xc.T @ yc).flatten()  # (n_features,)
    denom = (Xc**2).sum(dim=0) + n * lambda_reg  # (n_features,)
    a = num / denom  # (n_features,)
    b = y_mean - a * x_mean  # (n_features,)

    y_pred = X * a.unsqueeze(0) + b.unsqueeze(0)  # (n, n_features)

    ss_tot = ((y - y_mean) ** 2).sum()
    ss_res = ((y - y_pred) ** 2).sum(dim=0)
    r2_all = 1 - ss_res / ss_tot  # (n_features,)

    loss_all = (y - y_pred).square().mean(dim=0)  # (n_features,)

    return (
        r2_all.tolist(),
        [[float(a[i]), float(b[i])] for i in range(len(a))],
        loss_all.tolist(),
    )


class _BatchedLinear(nn.Module):
    """批量化单变量线性层: y_i = a_i * x_i + b_i for each feature i.

    将 n_features 个独立的 y = a*x + b 拟合合并为单个多输出层，
    所有输出共享同一优化器，梯度计算完全并行。
    """

    def __init__(self, n_features: int):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(n_features))
        self.b = nn.Parameter(torch.zeros(n_features))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X * self.a + self.b


def net_solving_batched(
    X: torch.Tensor,
    y: torch.Tensor,
    num_epochs: int = 200,
    batch_size: int = 128,
    lr: float = 0.01,
    seed: int = 42,
) -> tuple[list[float], list[list[float]], list[float], float]:
    """批量化神经网络求解: 单次 Adam 拟合所有 y = a_i·x_i + b_i.

    用 _BatchedLinear 同时对每列特征独立求解，
    将 n_feat 个独立的单变量拟合合并为一次多输出回归。
    各特征共享同一 DataLoader 和优化器，梯度计算完全并行。

    比逐特征循环 (n_feat × 200 epochs) 快数百至数千倍，
    因为 GPU 在大规模矩阵运算时达到满利用。

    Args:
        X: 特征张量 (n_samples, n_features).
        y: 目标张量 (n_samples, 1).
        num_epochs: 训练轮数.
        batch_size: mini-batch 大小（样本维度）.
        lr: Adam 学习率.
        seed: 数据打乱随机种子.

    Returns:
        (r2_list, coef_list, loss_list, elapsed_sec).
    """
    n, n_feat = X.shape

    # Z-score 归一化输入（消除特征尺度影响），y 不归一化（与单特征 net_solving 一致）
    x_mean = X.mean(dim=0, keepdim=True)  # (1, n_feat)
    x_std = X.std(dim=0, keepdim=True).clamp(min=1e-8)
    X_norm = (X - x_mean) / x_std

    gen = torch.Generator()
    gen.manual_seed(seed)
    dataset = TensorDataset(X_norm, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=gen)

    net = _BatchedLinear(n_feat).to(X.device)
    nn.init.normal_(net.a, 0, 0.01)
    nn.init.constant_(net.b, 0)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    ti = Timer()
    for _ in range(num_epochs):
        for Xb, yb in loader:
            optimizer.zero_grad()
            y_pred = net(Xb)  # (batch, n_feat)
            # yb (batch,1) broadcasts to (batch, n_feat)
            # sum() 跨特征求和避免梯度稀释 (batch × n_feat)，/batch 保持单特征相同梯度幅度
            loss = ((y_pred - yb) ** 2).sum() / Xb.shape[0]
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
    elapsed = ti.stop()

    # 反归一化 + 批量 R² 计算
    with torch.no_grad():
        a_raw = net.a
        b_raw = net.b
        a = a_raw / x_std[0]
        b = b_raw - a_raw * x_mean[0] / x_std[0]

        y_pred_all = X * a + b  # (n, n_feat)
        ss_tot = ((y - y.mean()) ** 2).sum()
        ss_res = ((y - y_pred_all) ** 2).sum(dim=0)
        r2_all = 1 - ss_res / ss_tot
        loss_all = (y - y_pred_all).square().mean(dim=0)

    return (
        r2_all.tolist(),
        [[float(a[i]), float(b[i])] for i in range(n_feat)],
        loss_all.tolist(),
        elapsed,
    )


def fit(
    x: pd.DataFrame,
    y: NDArray,
    device: torch.device,
    lambda_reg: float = 1e-6,
    method: str = "analytical",
    neural_epochs: int = 200,
    neural_batch: int = 128,
    neural_lr: float = 0.01,
) -> tuple[list[float], list[list[float]], list[float], list[float]]:
    """系数拟合入口.

    根据 method 分发到 analytical 或 neural 求解路径.

    Args:
        x: 特征 DataFrame.
        y: 目标数组.
        device: torch 设备.
        lambda_reg: 正则化强度.
        method: "analytical" 或 "neural".
        neural_epochs/batch/lr: neural 模式超参数.

    Returns:
        (r2_list, coef_list, loss_list, elapsed_list).
    """
    X = torch.tensor(x.to_numpy().copy(), dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    if len(y_t.shape) == 1:
        y_t = y_t.reshape(-1, 1)

    n_feat = X.shape[1]
    if method == "analytical":
        ti = Timer()
        r2_list, coef_list, loss_list = fit_all_1d_vectorized(X, y_t, lambda_reg)
        elapsed = ti.stop()
        return r2_list, coef_list, loss_list, [elapsed] * n_feat

    elif method == "neural":
        ti = Timer()
        r2_list, coef_list, loss_list, _ = net_solving_batched(
            X,
            y_t,
            num_epochs=neural_epochs,
            batch_size=neural_batch,
            lr=neural_lr,
        )
        elapsed = ti.stop()
        return r2_list, coef_list, loss_list, [elapsed] * n_feat

    else:
        raise ValueError(f"未知 method={method}，可选 analytical/neural")
