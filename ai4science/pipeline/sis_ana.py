"""确定性独立筛选 (SIS)：Pearson 相关系数筛选 — 支持 FeatureSpace.

提供量纲守卫、共线性过滤（§9.6.5 特征多样性保障）.
"""

import logging

import numpy as np
import pandas as pd
import torch
from core.dimension import Dimension, dim_is_zero, dim_sub
from core.feature_space import FeatureSpace
from numpy.typing import NDArray

logger = logging.getLogger("sisso")


def _collinearity_filter(
    x: pd.DataFrame,
    corr_values: NDArray,
    threshold: float,
    target_n: int,
) -> list[int]:
    """按 |corr| 降序迭代选取特征，跳过与已选特征相关性超过 threshold 的冗余特征。"""
    n = x.shape[1]
    if n <= 1 or threshold <= 0:
        return list(range(min(n, target_n)))

    x_np = x.to_numpy()
    order = np.argsort(np.abs(corr_values))[::-1]

    selected: list[int] = []
    for idx in order:
        if len(selected) >= target_n:
            break
        is_redundant = False
        for sidx in selected:
            c = np.corrcoef(x_np[:, idx], x_np[:, sidx])[0, 1]
            if abs(c) > threshold:
                is_redundant = True
                break
        if not is_redundant:
            selected.append(idx)
    return selected


def _sis_tensor(
    X: torch.Tensor,
    y: torch.Tensor,
    top_n: int,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, NDArray, torch.Tensor]:
    """基于标准化 Pearson 相关系数的 SIS 筛选（纯张量实现）.

    Returns
    -------
    (X_selected, corr_selected, top_idx)
        X_selected: [N, top_n] — 选中的特征张量
        corr_selected: [top_n] — 对应的相关系数值
        top_idx: [top_n] — 选中特征在原始张量中的列索引
    """
    X_mean = X.mean(dim=0)
    X_std = X.std(dim=0) + epsilon
    X_s = (X - X_mean) / X_std

    y_mean = y.mean()
    y_std = y.std() + epsilon
    y_s = (y - y_mean) / y_std

    corr = (X_s.T @ y_s).flatten()  # [M]
    top_idx = torch.argsort(corr.abs(), descending=True)[:top_n]

    return X[:, top_idx].contiguous(), corr[top_idx].cpu().numpy(), top_idx


def sis(
    x: "pd.DataFrame | FeatureSpace",
    y: NDArray,
    top_n: int,
    epsilon: float = 1e-8,
    dims: dict[str, Dimension] | None = None,
    target_dim: list[float] | None = None,
    collinearity_threshold: float = 0.0,
    dim_boost: float = 1.0,
) -> "pd.DataFrame | FeatureSpace":
    """对特征空间做 Pearson 相关性筛选，返回 top-N 特征.

    dim_boost: >1 时无量纲特征的相关性乘以此系数（软偏好，不排除非无量纲中间体）.
    当 dim_boost=1.0 且传入了 dims/target_dim 时，走原版硬量纲守卫（向后兼容）.

    类型与输入一致：输入 FeatureSpace 则返回 FeatureSpace，输入 DataFrame 则返回 DataFrame.
    """
    # 硬量纲守卫：仅当 dim_boost==1.0 且传入了 dims/target_dim 时触发（向后兼容）
    use_hard_guard = dim_boost <= 1.0 and dims is not None and target_dim is not None
    if use_hard_guard:
        if (
            dims is None or target_dim is None
        ):  # pragma: no cover — narrowed from use_hard_guard
            raise TypeError("sis(): dims and target_dim required for dim_filter guard")
        if isinstance(x, FeatureSpace):
            keep_indices = [
                i
                for i, name in enumerate(x.names)
                if name in dims and dim_is_zero(dim_sub(dims[name], target_dim))
            ]
            if not keep_indices:
                raise ValueError("SIS 量纲守卫: 无特征与目标量纲匹配")
            if len(keep_indices) < x.num_features:
                logger.info(
                    f"SIS 量纲守卫: 移除 {x.num_features - len(keep_indices)}/{x.num_features} 个量纲不匹配特征"
                )
            x = x.select(keep_indices)
        else:
            if (
                dims is None or target_dim is None
            ):  # pragma: no cover — narrowed from use_hard_guard
                raise TypeError(
                    "sis(): dims and target_dim required for dim_filter guard"
                )
            keep = []
            for c in x.columns:
                feat_dim = dims.get(c)
                if feat_dim is not None and dim_is_zero(dim_sub(feat_dim, target_dim)):
                    keep.append(c)
            if len(keep) < len(x.columns):
                dropped = len(x.columns) - len(keep)
                logger.info(
                    f"SIS 量纲守卫: 移除 {dropped}/{len(x.columns)} 个量纲不匹配特征"
                )
            x = x[keep]
            if x.shape[1] == 0:
                raise ValueError("SIS 量纲守卫: 无特征与目标量纲匹配")

    # dim_boost 软偏好：无量纲特征 |corr| × dim_boost
    use_boost = dim_boost > 1.0 and dims is not None and target_dim is not None

    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    if isinstance(x, FeatureSpace):
        # 张量路径
        y_t = torch.tensor(y, dtype=x.tensor.dtype, device=x.tensor.device)

        if use_boost:
            # 先取更多候选，应用 boost，再重排
            n_extra = min(top_n * 2, x.num_features)
            X_cand, corr, cand_idx = _sis_tensor(x.tensor, y_t, n_extra, epsilon)
            if (
                dims is None or target_dim is None
            ):  # pragma: no cover — narrowed from use_boost
                raise TypeError("sis(): dims and target_dim required for dim_boost")
            for k in range(n_extra):
                name = x.names[int(cand_idx[k])]
                if name in dims and dim_is_zero(dim_sub(dims[name], target_dim)):
                    corr[k] *= dim_boost
            if collinearity_threshold > 0:
                selected_pos = _collinearity_filter(
                    pd.DataFrame(X_cand.cpu().numpy()),
                    corr,
                    collinearity_threshold,
                    top_n,
                )
                X_sel = X_cand[:, selected_pos]
                sel_names = [x.names[int(cand_idx[p])] for p in selected_pos]
            else:
                re_order = np.argsort(np.abs(corr))[::-1][:top_n]
                X_sel = X_cand[:, re_order]
                sel_names = [x.names[int(cand_idx[k])] for k in re_order]
        elif collinearity_threshold > 0:
            n_candidates = min(top_n * 3, x.num_features)
            X_cand, corr_cand, cand_idx = _sis_tensor(
                x.tensor, y_t, n_candidates, epsilon
            )
            selected_pos = _collinearity_filter(
                pd.DataFrame(X_cand.cpu().numpy()),
                corr_cand,
                collinearity_threshold,
                top_n,
            )
            X_sel = X_cand[:, selected_pos]
            sel_names = [x.names[int(cand_idx[p])] for p in selected_pos]
        else:
            X_sel, _, top_idx = _sis_tensor(x.tensor, y_t, top_n, epsilon)
            sel_names = [x.names[int(i)] for i in top_idx]

        return FeatureSpace(X_sel[:, : min(top_n, X_sel.shape[1])], sel_names, x.dims)
    else:
        # DataFrame 路径：转为张量复用 _sis_tensor
        x_t = torch.tensor(x.to_numpy(), dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        if use_boost:
            n_extra = min(top_n * 2, x.shape[1])
            X_cand, corr, cand_idx = _sis_tensor(x_t, y_t, n_extra, epsilon)
            if (
                dims is None or target_dim is None
            ):  # pragma: no cover — narrowed from use_boost
                raise TypeError("sis(): dims and target_dim required for dim_boost")
            for k in range(n_extra):
                name = x.columns[int(cand_idx[k])]
                if name in dims and dim_is_zero(dim_sub(dims[name], target_dim)):
                    corr[k] *= dim_boost
            if collinearity_threshold > 0:
                selected_pos = _collinearity_filter(
                    pd.DataFrame(X_cand.cpu().numpy()),
                    corr,
                    collinearity_threshold,
                    top_n,
                )
                top_indices = [int(cand_idx[p]) for p in selected_pos]
            else:
                re_order = np.argsort(np.abs(corr))[::-1][:top_n]
                top_indices = [int(cand_idx[k]) for k in re_order]
        elif collinearity_threshold > 0:
            n_candidates = min(top_n * 3, x.shape[1])
            X_cand, corr_cand, cand_idx = _sis_tensor(x_t, y_t, n_candidates, epsilon)
            selected_pos = _collinearity_filter(
                pd.DataFrame(X_cand.cpu().numpy()),
                corr_cand,
                collinearity_threshold,
                top_n,
            )
            top_indices = [int(cand_idx[p]) for p in selected_pos]
        else:
            _, _, top_idx = _sis_tensor(x_t, y_t, top_n, epsilon)
            top_indices = top_idx.cpu().numpy()

        return x.iloc[:, top_indices]
