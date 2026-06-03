"""SO — Sparsifying Operator: ℓ₀ 贪心稀疏回归 + 残差驱动.

在 SIS→fit→sort 之后，SO 从 SIS 保留的特征池中进一步做 ℓ₀ 稀疏选择：

流程:
1. 选与 y 相关性最强的特征 → 最小二乘拟合 → 1-term 模型.
2. 计算残差 r₁ = y - ŷ₁ → 选与 r₁ 相关性最强的特征加入 → 整体重估 → 2-term 模型.
3. 递推直至 max_n_terms 或 R² 提升不足.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from core.simplify_str import simplify
from tqdm import tqdm

from pipeline.coefficients_fitting import _get_r2

logger = logging.getLogger("sisso_simple")


def _so_result(history: list[dict]) -> dict:
    """从 history 最后一帧构建 SO 返回 dict."""
    prev = history[-1]
    return {
        "r2": prev["r2"],
        "selected": [simplify(s) for s in prev["selected"]],
        "coef": prev.get("coef", []),
        "n_params": prev["n_params"],
        "history": history,
    }


def find_sparse_model(
    data_sis: pd.DataFrame,
    y: np.ndarray,
    device: torch.device,
    max_n_terms: int = 3,
    min_r2_improvement: float = 1e-6,
) -> dict:
    """ℓ₀ 稀疏回归：残差驱动的贪心逐项添加.

    用 R² 评估模型（与主流程 sort_result 一致），
    新增项 R² 提升不足 min_r2_improvement 时回退。

    Args:
        data_sis: SIS 筛选后的特征 DataFrame.
        y: 目标变量.
        device: torch 设备.
        max_n_terms: 最大项数（含常数项，实际返回 n+1 项）.
        min_r2_improvement: 新增一项的最小 R² 提升阈值.

    Returns:
        dict 包含:
            - r2: 最终 R².
            - selected: 被选中的特征名称列表.
            - coef: 系数字典 {"a": [...], "b": float} 或列表.
            - n_params: 参数数量.
            - history: 每步记录列表.
    """
    X = torch.tensor(data_sis.to_numpy(), dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device).reshape(-1, 1)

    columns = list(data_sis.columns)

    # 标准化 X 和 y（用于初始相关度排序）
    X_mean = X.mean(dim=0, keepdim=True)
    X_std = X.std(dim=0, keepdim=True).clamp(min=1e-8)
    X_s = (X - X_mean) / X_std

    y_mean = y_t.mean()
    y_std = y_t.std()
    y_s = (y_t - y_mean) / y_std

    selected: list[str] = []
    history = []
    residual = y_t.clone()

    for dim_n in tqdm(range(1, max_n_terms + 1), desc="SO 搜索", unit="项"):
        # 残差驱动：选与当前残差相关性最强的特征
        if dim_n == 1:
            corr = (X_s.T @ y_s).abs().flatten()
        else:
            r_s = (residual - residual.mean()) / residual.std().clamp(min=1e-8)
            corr = (X_s.T @ r_s).abs().flatten()

        # 跳过已选特征
        candidate_indices = [
            i for i in range(len(columns)) if columns[i] not in selected
        ]
        if not candidate_indices:
            break

        # 从候选特征中选与残差最相关的
        cand_t = torch.tensor(candidate_indices, dtype=torch.long, device=device)
        best_idx = candidate_indices[int(corr[cand_t].argmax(dim=0).item())]
        selected.append(columns[best_idx])

        # 最小二乘重估全部已选特征
        sel_t = torch.stack([X[:, columns.index(c)] for c in selected], dim=1)
        ones = torch.ones((sel_t.shape[0], 1), device=device)
        X_aug = torch.cat([sel_t, ones], dim=1)
        coef = torch.linalg.lstsq(X_aug, y_t).solution.squeeze()

        y_pred = (X_aug @ coef).reshape(-1, 1)
        r2 = _get_r2(y_t, y_pred)
        residual = y_t - y_pred

        k = dim_n + 1  # terms + bias

        coef_list_snap = {"a": coef[:-1].tolist(), "b": coef[-1].item()}

        history.append(
            {
                "n_params": k,
                "r2": r2,
                "selected": list(selected),
                "coef": coef_list_snap,
            }
        )

        # R² 未改善（或提升不足）→ 回退到上一项
        if dim_n > 1:
            if r2 <= history[-2]["r2"]:
                logger.info(
                    f"  SO: {k}-term R² {r2:.6f} ≤ {history[-2]['r2']:.6f}，"
                    f"回退到 {dim_n - 1}-term  {[simplify(s) for s in selected]}"
                )
                history.pop()
                return _so_result(history)
            elif r2 - history[-2]["r2"] < min_r2_improvement:
                logger.info(
                    f"  SO: {k}-term R² 提升 {r2 - history[-2]['r2']:.6f} < {min_r2_improvement}，回退到 {dim_n - 1}-term  {[simplify(s) for s in selected]}"
                )
                history.pop()
                return _so_result(history)

        logger.info(
            f"  SO: {k}-term  R²={r2:.6f}  {[simplify(s) for s in selected]}"
        )

    if not history:
        return {
            "r2": 0.0,
            "selected": [],
            "coef": [],
            "n_params": 0,
            "history": [],
        }

    return _so_result(history)
