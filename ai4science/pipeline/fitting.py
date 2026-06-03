"""系数拟合：向量化单变量 + 多变量解析解 + NeuralFitter — FeatureSpace 版."""

import logging
from typing import cast

import numpy as np
import pandas as pd
import torch
from core.timer import Timer
from numpy.typing import NDArray
from sklearn.linear_model import Lasso as _SkLasso
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils import data
from tqdm import tqdm

logger = logging.getLogger("sisso")


def get_r2(y_true, y_pred):
    y_true_mean = torch.mean(y_true)
    ss_total = torch.sum((y_true - y_true_mean) ** 2)
    ss_residual = torch.sum((y_true - y_pred) ** 2)
    return float(1 - (ss_residual / ss_total))


def get_loss(y_true, y_pred):
    return float(torch.mean((y_true - y_pred) ** 2))


# ===================================================================
# 向量化单变量拟合 — 一次性拟合所有特征
# ===================================================================
def fit_all_1d_vectorized(
    X: torch.Tensor,
    y: torch.Tensor,
    lambda_reg: float = 1e-6,
    reg_type: str = "ridge",
) -> tuple[list[float], list[list[float]], list[float]]:
    """对 X 的所有列做一元线性回归，返回每列的 (r2, [w, bias], loss).

    X: [N, M], y: [N, 1].
    reg_type='ridge' 使用向量化封闭解；'lasso' 使用 sklearn Lasso 逐列拟合.
    """
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    if reg_type == "lasso":
        # L1 无封闭解，逐列调用 sklearn Lasso
        # StandardScaler 标准化至零均值单位方差，消除尺度差异导致的坐标下降收敛问题
        y_np = y.cpu().numpy().ravel()
        X_np = X.cpu().numpy()
        r2_list: list[float] = []
        w_list: list[list[float]] = []
        loss_list: list[float] = []
        y_mean_np = y_np.mean()
        ss_tot_np = ((y_np - y_mean_np) ** 2).sum()
        for i in range(X_np.shape[1]):
            x = X_np[:, i].reshape(-1, 1)
            scaler = StandardScaler()
            x_scaled = scaler.fit_transform(x).ravel()
            lasso = _SkLasso(alpha=lambda_reg, fit_intercept=True, max_iter=20000)
            lasso.fit(x_scaled.reshape(-1, 1), y_np)
            scale_arr = scaler.scale_
            mean_arr = scaler.mean_
            std = float(scale_arr[0]) if scale_arr is not None else 1.0
            mean = float(mean_arr[0]) if mean_arr is not None else 0.0
            w = float(lasso.coef_[0]) / std
            b = float(lasso.intercept_) - w * mean
            y_pred = x.ravel() * w + b
            ss_res = ((y_np - y_pred) ** 2).sum()
            r2 = 1.0 - ss_res / ss_tot_np if ss_tot_np > 1e-12 else 0.0
            loss = float(np.mean((y_np - y_pred) ** 2))
            r2_list.append(r2)
            w_list.append([w, b])
            loss_list.append(loss)
        return r2_list, w_list, loss_list

    # Ridge: w = (XᵀX + λI)⁻¹Xᵀy 的封闭解
    # 对每列求解 2×2 系统 [Σxᵢ²+λ, Σxᵢ; Σxᵢ, N]·[w; b] = [Σxᵢyᵢ; Σyᵢ]
    y_mean = y.mean()
    X2 = (X**2).sum(dim=0)  # [M]
    Xy = (X * y).sum(dim=0)  # [M]
    Sx = X.sum(dim=0)  # [M]
    Sy = y.sum()  # scalar
    N = X.shape[0]

    det = (X2 + lambda_reg) * N - Sx * Sx  # [M]
    w = (Xy * N - Sx * Sy) / det  # [M]
    b = ((X2 + lambda_reg) * Sy - Sx * Xy) / det  # [M]

    # 单次张量计算所有列的 y_pred + R²
    y_pred = X * w + b  # [N, M]
    ss_res = ((y - y_pred) ** 2).sum(dim=0)  # [M]
    ss_tot = ((y - y_mean) ** 2).sum()
    r2 = 1.0 - (ss_res / ss_tot)  # [M]

    r2_list = r2.tolist()
    w_list = [[float(w[i]), float(b[i])] for i in range(X.shape[1])]
    loss_list = (ss_res / X.shape[0]).tolist()

    return r2_list, w_list, loss_list


# ===================================================================
# 单特征解析解
# ===================================================================
def analytical_solving(X: torch.Tensor, y: torch.Tensor, lambda_reg: float = 1e-6):
    """解析解: θ = (XᵀX + λI)⁻¹Xᵀy，返回 (r2, coefficients, loss, elapsed_sec)."""
    if len(X.shape) == 1:
        X = X.reshape(-1, 1)
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    ones = torch.ones((X.shape[0], 1), device=X.device, dtype=X.dtype)
    X_aug = torch.hstack((X, ones))

    ti = Timer()
    XTX = X_aug.T @ X_aug
    XTy = X_aug.T @ y
    a = XTX[0, 0] + lambda_reg
    b_sym = XTX[0, 1]
    c = XTX[1, 0]
    d_diag = XTX[1, 1]  # 不对偏置项加正则化（与其他求解器一致）
    det = a * d_diag - b_sym * c
    p = torch.stack(
        [
            (d_diag * XTy[0] - b_sym * XTy[1]) / det,
            (-c * XTy[0] + a * XTy[1]) / det,
        ]
    ).reshape(-1, 1)
    ti.stop()

    r2 = get_r2(y, X_aug @ p)
    loss = get_loss(y, X_aug @ p)
    p_list = p.flatten().tolist()
    elapsed = ti.sum()
    return r2, p_list, loss, elapsed


# ===================================================================
# 多变量解析解
# ===================================================================
def analytical_solving_multi(
    X: torch.Tensor,
    y: torch.Tensor,
    lambda_reg: float = 1e-6,
    reg_type: str = "ridge",
):
    """多变量解析解/数值解，支持 Ridge 和 Lasso.

    Ridge: w = (XᵀX + λI)⁻¹Xᵀy（封闭解）.
    Lasso: 使用 sklearn Lasso（坐标下降）.

    返回 (r2, [w1, ..., wn, bias], loss, elapsed_sec).
    """
    if len(X.shape) == 1:
        X = X.reshape(-1, 1)
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    ones = torch.ones((X.shape[0], 1), device=X.device, dtype=X.dtype)
    X_aug = torch.hstack((X, ones))
    n_cols = X_aug.shape[1]

    ti = Timer()
    if reg_type == "lasso":
        y_np = y.cpu().numpy().ravel()
        X_np = X_aug.cpu().numpy()
        # 标准化特征列（不标准化 bias 列），消除尺度差异
        scaler = StandardScaler()
        X_feat_scaled = scaler.fit_transform(X_np[:, :-1])
        X_scaled = np.column_stack([X_feat_scaled, X_np[:, -1:]])  # bias 列原样保留
        lasso = _SkLasso(alpha=lambda_reg, fit_intercept=False, max_iter=20000)
        lasso.fit(X_scaled, y_np)
        # 反标准化系数：bias 列未缩放原样保留，特征系数除以 std 回到原始尺度
        w_feat_scaled = lasso.coef_[:-1]
        bias = lasso.coef_[-1]
        w_np = np.append(w_feat_scaled / scaler.scale_, bias)
        w_t = torch.tensor(w_np, dtype=X.dtype, device=X.device).reshape(-1, 1)
    else:
        XTX = X_aug.T @ X_aug
        XTy = X_aug.T @ y
        I_reg = torch.eye(n_cols, device=X.device, dtype=X.dtype) * lambda_reg
        I_reg[-1, -1] = 0.0
        w_t = torch.linalg.solve(XTX + I_reg, XTy)
    ti.stop()

    y_pred = X_aug @ w_t
    r2 = get_r2(y, y_pred)
    loss = get_loss(y, y_pred)
    w_list = w_t.flatten().tolist()
    elapsed = ti.cumsum()[-1]
    return r2, w_list, loss, elapsed


# ===================================================================
# NeuralFitter
# ===================================================================
def net_solving(
    X: torch.Tensor,
    y: torch.Tensor,
    num_epochs: int = 40,
    batch_size: int = 100,
    lr: float = 0.1,
    generator_seed: int = 42,
):
    """神经网络求解: SGD on nn.Linear(1,1)，返回 (r2, coefficients, loss, elapsed_sec)."""
    if len(X.shape) == 1:
        X = X.reshape(-1, 1)
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    features = X.float()
    labels = y.float()

    gen = torch.Generator()
    gen.manual_seed(generator_seed)
    dataset = data.TensorDataset(features, labels)
    data_iter = data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=gen
    )

    device = X.device
    init_std = 0.01
    net = nn.Sequential(nn.Linear(1, 1)).to(device)
    linear = cast(nn.Linear, net[0])
    nn.init.normal_(linear.weight, 0, init_std)
    nn.init.constant_(linear.bias, 0)
    loss_fn = nn.MSELoss()
    trainer = torch.optim.SGD(net.parameters(), lr=lr)

    ti = Timer()
    for _epoch in tqdm(
        range(num_epochs),
        desc="neural 训练",
        leave=False,
        unit="epoch",
        mininterval=0.5,
    ):
        for X_iter, y_iter in data_iter:
            loss_val = loss_fn(net(X_iter), y_iter)
            trainer.zero_grad()
            loss_val.backward()
            trainer.step()
    ti.stop()

    w = linear.weight.detach().cpu().numpy()
    b = linear.bias.detach().cpu().numpy()
    p_list = [float(w[0][0]), float(b[0])]

    X_cpu = X.cpu().numpy()
    X_aug = np.hstack((X_cpu, np.ones((X_cpu.shape[0], 1))))
    y_np = y.cpu().numpy()
    y_pred = X_aug @ np.array(p_list).reshape(-1, 1)
    r2 = get_r2(torch.tensor(y_np), torch.tensor(y_pred))
    with torch.no_grad():
        final_loss = float(loss_fn(net(features), labels))

    elapsed = ti.cumsum()[-1]
    return r2, p_list, final_loss, elapsed


# ===================================================================
# fit() dispatcher — 使用向量化 1D 拟合
# ===================================================================
def fit(
    x: pd.DataFrame,
    y: NDArray,
    device: torch.device,
    method: str = "analytical",
    lambda_reg: float = 1e-6,
    reg_type: str = "ridge",
    neural_num_epochs: int = 40,
    neural_batch_size: int = 100,
    neural_lr: float = 0.1,
    neural_generator_seed: int = 42,
) -> tuple[list, list, list, list]:
    """对筛选后的特征拟合，返回 (r2_list, coef_list, loss_list, elapsed_list).

    使用向量化 fit_all_1d_vectorized 替代逐列循环.
    """
    X = torch.tensor(x.to_numpy().copy(), device=device)
    y_t = torch.tensor(y, device=device)

    if len(X.shape) == 1:
        X = X.reshape(-1, 1)
    if len(y_t.shape) == 1:
        y_t = y_t.reshape(-1, 1)

    if method == "analytical":
        # 向量化一次性拟合所有列
        r2_list, coef_list, loss_list = fit_all_1d_vectorized(
            X, y_t, lambda_reg, reg_type=reg_type
        )
        t_out = [0.0] * len(r2_list)
        return r2_list, coef_list, loss_list, t_out

    elif method == "neural":
        # neural 仍需逐列（每列训练一个小网络）
        r2_out = [0.0] * X.shape[1]
        p_out = [[] for _ in range(X.shape[1])]
        loss_out = [0.0] * X.shape[1]
        t_out = [0.0] * X.shape[1]
        log_interval = max(1, X.shape[1] // 20)  # 约 20 条日志
        for i in tqdm(
            range(X.shape[1]),
            desc="neural 逐列拟合",
            leave=False,
            unit="col",
            mininterval=0.5,
        ):
            r2, p, loss, t_elapsed = net_solving(
                X[:, i],
                y_t[:],
                num_epochs=neural_num_epochs,
                batch_size=neural_batch_size,
                lr=neural_lr,
                generator_seed=neural_generator_seed,
            )
            r2_out[i] = r2
            p_out[i] = p
            loss_out[i] = loss
            t_out[i] = t_elapsed
            if i % log_interval == 0:
                logger.info(f"  neural [{i}/{X.shape[1]}] R²={r2:.4f}")
        return r2_out, p_out, loss_out, t_out

    elif method == "both":
        # 向量化 analytical + 逐列 neural 对比
        r2_a_list, coef_a_list, loss_a_list = fit_all_1d_vectorized(
            X, y_t, lambda_reg, reg_type=reg_type
        )
        total_t_n = 0.0
        for i in tqdm(
            range(X.shape[1]),
            desc="both 逐列拟合",
            leave=False,
            unit="col",
            mininterval=0.5,
        ):
            r2_n, p_n, loss_n, t_n = net_solving(
                X[:, i],
                y_t[:],
                num_epochs=neural_num_epochs,
                batch_size=neural_batch_size,
                lr=neural_lr,
                generator_seed=neural_generator_seed,
            )
            total_t_n += t_n
            col_name = x.columns[i]
            logger.info(
                f"  [{col_name}] analytical R²={r2_a_list[i]:.4f} | "
                f"neural R²={r2_n:.4f} | "
                f"ΔR²={r2_n - r2_a_list[i]:+.4f}"
            )
        return r2_a_list, coef_a_list, loss_a_list, [0.0] * len(r2_a_list)

    else:
        raise ValueError(f"不支持 method={method}，可选：analytical/neural/both")
