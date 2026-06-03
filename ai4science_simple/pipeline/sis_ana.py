"""确定性独立筛选（SIS）：Pearson 相关系数 + 可选共线性过滤.

SIS 通过计算标准化后 X^T @ y 的绝对值，筛选与目标变量线性相关最强的特征。
可选共线性过滤（collinearity_filter）剔除彼此高度相关的冗余特征。
"""

import logging

import numpy as np
import pandas as pd
from numpy.typing import NDArray

logger = logging.getLogger("sisso_simple")


def _collinearity_filter(
    X: np.ndarray,
    corr: np.ndarray,
    threshold: float,
    top_n: int,
) -> list[int]:
    """贪婪共线性过滤：按 |corr| 降序选特征.

    每选一个特征后，跳过与已选特征 Pearson 相关性超过 threshold 的候选特征.
    预计算全相关矩阵以避免逐对 np.corrcoef 调用.

    Args:
        X: 特征数据 (n_samples, n_features).
        corr: 各特征与目标变量的相关系数 (n_features,).
        threshold: 相关性阈值.
        top_n: 最多保留的特征数.

    Returns:
        被选中的特征索引列表.
    """
    # 预计算全相关矩阵 — 一次向量化运算替代逐对 np.corrcoef
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    corr_matrix = (X_std.T @ X_std) / X.shape[0]

    order = np.argsort(np.abs(corr))[::-1]
    selected: list[int] = []
    for idx in order:
        if len(selected) >= top_n:
            break
        is_redundant = any(abs(corr_matrix[idx, sidx]) > threshold for sidx in selected)
        if not is_redundant:
            selected.append(idx)
    return selected


def sis(
    x: pd.DataFrame,
    y: NDArray,
    top_n: int,
    collinearity_threshold: float = 0.0,
) -> pd.DataFrame:
    """确定性独立筛选：标准化后 Pearson 相关系数取 top-n.

    流程:
    1. 标准化 X 和 y（减去均值，除以标准差）.
    2. 计算 Pearson 向量: corr = |X_std^T @ y_std|.
    3. 取 |corr| 最大的 top_n 个特征.
    4. 若 collinearity_threshold > 0，先取更多候选再做共线性过滤.

    全程 numpy 操作，避免对大 DataFrame 做 pandas 列选择.

    Args:
        x: 特征 DataFrame.
        y: 目标变量 (n_samples,) 或 (n_samples, 1).
        top_n: 保留的特征数.
        collinearity_threshold: 共线性过滤阈值（0=关闭）.

    Returns:
        筛选后的 DataFrame（列数 ≤ top_n）.
    """
    cols = list(x.columns)
    X = x.to_numpy()
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    # 标准化（np.errstate 在 C 层屏蔽溢出，比 Python warnings 层快得多）
    with np.errstate(all="ignore"):
        x_mean = X.mean(axis=0)
        x_std = X.std(axis=0) + 1e-8

    # 剔除溢出列（标准差非有限值或过大）
    valid_mask = np.isfinite(x_std) & (x_std < 1e10)
    if not valid_mask.all():
        X = X[:, valid_mask]
        cols = [c for c, v in zip(cols, valid_mask) if v]
        x_mean = x_mean[valid_mask]
        x_std = x_std[valid_mask]
        logger.info(f"  SIS 数值稳定性过滤: 保留 {len(cols)}/{len(valid_mask)} 列")
        if X.shape[1] == 0:
            logger.warning("  SIS: 所有列均因数值不稳定被过滤")
            return pd.DataFrame()

    x_s = (X - x_mean) / x_std

    y_mean_val = y.mean()
    y_std_val = y.std() + 1e-8
    y_s = (y - y_mean_val) / y_std_val

    # Pearson 相关系数 = 标准化后的 X^T @ y
    # 分块计算避免 x_s.T 产生巨大中间数组 (n_features × n_samples)
    n_feat = x_s.shape[1]
    corr = np.empty(n_feat, dtype=np.float64)
    chunk = min(100_000, max(10_000, n_feat // 10))
    for start in range(0, n_feat, chunk):
        end = min(start + chunk, n_feat)
        corr[start:end] = np.abs((x_s[:, start:end].T @ y_s).flatten())

    if collinearity_threshold > 0:
        n_extra = min(top_n * 3, X.shape[1])
        top_idx_corr = np.argsort(corr)[::-1][:n_extra]
        X_cand = X[:, top_idx_corr]
        corr_cand = corr[top_idx_corr]
        selected = _collinearity_filter(
            X_cand, corr_cand, collinearity_threshold, top_n
        )
        top_idx = top_idx_corr[selected]
        logger.info(
            f"  SIS 共线性过滤: {n_extra}候选 → {len(selected)}特征 "
            f"(阈值={collinearity_threshold})"
        )
    else:
        top_idx = np.argsort(corr)[::-1][:top_n]

    # 仅在最后用 top_n 列创建 DataFrame，避免中间 pandas 列选择开销
    col_names = [cols[i] for i in top_idx]
    return pd.DataFrame(X[:, top_idx], columns=col_names)
