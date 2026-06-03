"""稀疏算子 (SO)：全局穷举组合搜索 — 批量化求解版.

对 SIS 输出的候选特征集执行 1D/2D/3D 全局穷举组合（C(M,1)+C(M,2)+C(M,3)），
使用批处理 torch.linalg.solve 一次性求所有组合的系数，避免 OMP 局部最优.
"""

import logging
import math as _math
from collections.abc import Sequence
from itertools import combinations
from math import comb as _comb
from typing import Literal

import numpy as np
import pandas as pd
import torch
from core.dimension import Dimension, dim_is_zero, dim_sub
from core.timer import Timer
from tqdm import tqdm

logger = logging.getLogger("sisso")

_EMPTY_RESULT: dict = {
    "r2": -1e9,
    "loss": float("inf"),
    "coef": [],
    "selected": [],
    "n_params": 0,
    "dim_n": 0,
    "history": [],
}
_MAX_COMB = 500000


def _dim_key(d: Sequence[float]) -> tuple[float, ...]:
    """将量纲向量转为可用于分组的规范化 key（四舍五入到 12 位以避免浮点误差）."""
    return tuple(round(v, 12) for v in d)


def _batch_combinatorial_solve(
    X_candidates: torch.Tensor,
    y: torch.Tensor,
    dim_n: int,
    lambda_reg: float = 1e-6,
) -> tuple[list[int], torch.Tensor, list[float], float]:
    """对指定 dim_n 的所有组合执行批量最小二乘求解.

    Parameters
    ----------
    X_candidates : [N, M] — SIS 筛选后的候选特征.
    y : [N, 1] — 目标变量.
    dim_n : int — 组合维度 (1, 2, 3).
    lambda_reg : float — Ridge 正则化系数.

    Returns
    -------
    (idxs_list, w_best, coef_best, best_r2)
        idxs_list: 最佳组合的特征索引列表 [i, j, ...]
        w_best: 最佳组合的系数张量 [dim_n+1, 1]
        coef_best: 最佳组合的系数列表 [w1, w2, ..., bias]
        best_r2: 最佳组合的 R²
    """
    N, M = X_candidates.shape

    # 构建所有组合
    if dim_n == 1:
        idx_list = [[i, M] for i in range(M)]  # [i, M] = 特征 i + bias
    else:
        idx_list = [list(comb) + [M] for comb in combinations(range(M), dim_n)]

    num_combs = len(idx_list)
    if num_combs == 0:
        return [], torch.tensor([], device=X_candidates.device), [], -1e9

    # 单次预计算 X_aug 协方差矩阵
    ones = torch.ones((N, 1), device=X_candidates.device, dtype=X_candidates.dtype)
    X_aug = torch.cat([X_candidates, ones], dim=1)  # [N, M+1]
    XTX = X_aug.T @ X_aug  # [M+1, M+1]
    XTy = X_aug.T @ y  # [M+1, 1]

    # 批量子矩阵提取
    idxs = torch.tensor(idx_list, device=X_candidates.device, dtype=torch.long)
    matrix_size = dim_n + 1  # dim_n 特征 + bias

    # XTX[idxs[:, :, None], idxs[:, None, :]] → [num_combs, matrix_size, matrix_size]
    batch_XTX = XTX[idxs[:, :, None], idxs[:, None, :]]
    batch_XTy = XTy[idxs]  # [num_combs, matrix_size, 1]

    # Ridge 正则化（不对 bias 惩罚）
    I_reg = torch.eye(matrix_size, device=X_candidates.device) * lambda_reg
    I_reg[-1, -1] = 0.0
    batch_XTX += I_reg

    # 一次性求解所有组合（lstsq 容错奇异矩阵，与 TorchSISSO 一致）
    w = torch.linalg.lstsq(batch_XTX, batch_XTy).solution  # [num_combs, matrix_size, 1]

    # 计算 R²（分块避免 [N, C(M,n), n] 内存爆炸）
    feat_idxs = idxs[:, :-1]  # [num_combs, dim_n]
    w_feat = w[:, :-1, 0]  # [num_combs, dim_n]
    bias = w[:, -1, 0]  # [num_combs]
    ss_tot = ((y - y.mean()) ** 2).sum()

    CHUNK = 50000  # 每块最多 50000 组合 → [N, 50000, 3] ≈ 12MB @ N=1000
    best_idx = -1
    best_r2 = -1e9
    for start in tqdm(
        range(0, num_combs, CHUNK),
        desc="SO 批求解",
        leave=False,
        unit="chunk",
        mininterval=0.5,
    ):
        end = min(start + CHUNK, num_combs)
        X_chunk = X_candidates[:, feat_idxs[start:end]]  # [N, chunk, dim_n]
        w_chunk = w_feat[start:end]  # [chunk, dim_n]
        bias_chunk = bias[start:end]  # [chunk]
        y_pred = torch.einsum("ncd,cd->nc", X_chunk, w_chunk) + bias_chunk.unsqueeze(0)
        ss_res = ((y - y_pred) ** 2).sum(dim=0)  # [chunk]
        r2_chunk = 1.0 - (ss_res / ss_tot)
        chunk_best = r2_chunk.argmax().item()
        if r2_chunk[chunk_best] > best_r2:
            best_r2 = r2_chunk[chunk_best].item()
            best_idx = start + chunk_best

    if best_idx < 0:
        return [], torch.tensor([], device=X_candidates.device), [], -1e9
    return idx_list[best_idx], w[best_idx], w[best_idx, :, 0].tolist(), best_r2


class SparsifyingOperator:
    """全局穷举组合 SO：在候选特征集中搜索最优组合表达式.

    对 C(M,1), C(M,2), C(M,3) 所有组合做批量最小二乘求解，
    选出 R² 最高的表达式。避免贪婪 OMP 的局部最优问题.
    """

    def __init__(
        self,
        max_n_terms: int = 3,
        min_r2_improvement: float = 1e-6,
        device: torch.device | None = None,
        dim_mode: Literal["strict", "lenient", "intra_term"] = "strict",
        n_select: int = 15,
    ):
        # max_n_terms 实际表示最大特征数（dim_n），结果 dict 中 n_params ≤ max_n_terms + 1
        self.max_n_terms = max_n_terms
        self.min_r2_improvement = min_r2_improvement
        self.device = device or torch.device("cpu")
        self.dim_mode = dim_mode
        self.n_select = n_select

    def find_sparse_model(
        self,
        features: pd.DataFrame,
        y: np.ndarray,
        lambda_reg: float = 1e-6,
        feature_dims: dict[str, Dimension] | None = None,
        target_dim: list[float] | None = None,
        full_features: pd.DataFrame | None = None,
        n_select: int | None = None,
    ) -> dict:
        """在候选特征集中搜索最优组合表达式.

        Parameters
        ----------
        features : pd.DataFrame — SIS 筛选后的候选特征 (N × M).
        y : NDArray — 目标变量 (N,).
        lambda_reg : float — Ridge/Lasso 正则化系数.
        feature_dims : dict — 候选特征的量纲（用于终极量纲守卫）.
        target_dim : list[float] — 目标量纲.
        full_features : pd.DataFrame | None — 完整特征空间（用于残差驱动筛选）.
        n_select : int — 残差驱动筛选每轮最多新增候选数.

        Returns
        -------
        dict:
            r2, loss, coef, selected, n_params, dim_n, history, score
        """
        ns = n_select if n_select is not None else self.n_select

        M = features.shape[1]
        N_samples = features.shape[0]
        if M == 0:
            return dict(_EMPTY_RESULT)

        feature_np = features.to_numpy(dtype=float)
        feature_names = list(features.columns)
        y_t = torch.tensor(y, dtype=torch.float32, device=self.device).reshape(-1, 1)
        _ss_tot = ((y_t - y_t.mean()) ** 2).sum().item()

        def _score(r2_val: float, p: int) -> float:
            """BIC 衍生得分：-N·ln(1-R²) - p·ln(N)，越大越好.

            标准 BIC = N·ln(RSS/N) + p·ln(N)（越小越好），
            取负并丢弃常数项得到此形式。R² → 1 时得分无限大，p 每增加 1 需要
            R² 有实质提升才能抵消惩罚。
            """
            r2_clamped = min(r2_val, 1.0 - 1e-12)
            return -N_samples * _math.log(
                max(1.0 - r2_clamped, 1e-300)
            ) - p * _math.log(N_samples)

        # ---- dim_mode: SO 量纲过滤 ----
        dim_to_idxs: dict[tuple, list[int]] | None = None

        if (
            self.dim_mode == "strict"
            and feature_dims is not None
            and target_dim is not None
        ):
            valid = [
                i
                for i, name in enumerate(feature_names)
                if name in feature_dims
                and dim_is_zero(dim_sub(feature_dims[name], target_dim))
            ]
            if not valid:
                logger.warning("SO [strict]: 无候选特征量纲与目标一致，跳过 SO")
                return dict(_EMPTY_RESULT)
            feature_np = feature_np[:, valid]
            feature_names = [feature_names[i] for i in valid]
            M = len(feature_names)
            logger.info(f"SO [strict]: 量纲过滤后 {M} 个候选特征")
        elif self.dim_mode == "intra_term" and feature_dims is not None:
            dim_to_idxs = {}
            for i, name in enumerate(feature_names):
                d = feature_dims.get(name)
                if d is None:
                    continue
                dim_to_idxs.setdefault(_dim_key(d), []).append(i)
            logger.info(
                f"SO [intra_term]: {M} 候选 → {len(dim_to_idxs)} 个量纲组, "
                f"组大小={[len(v) for v in dim_to_idxs.values()]}"
            )

        ti = Timer()
        best_overall = dict(_EMPTY_RESULT)
        best_score_val = -1e9  # 复杂度惩罚后的得分，用于模型选择
        prev_best_score = -1e9
        history: list[dict] = []

        # ---- 对 dim_n = 1, 2, 3 分别做批处理搜索 ----
        for dim_n in range(1, min(self.max_n_terms, M) + 1):
            if dim_to_idxs is not None:
                # intra_term: 在每个量纲组内独立搜索
                for group_idxs in dim_to_idxs.values():
                    if len(group_idxs) < dim_n:
                        continue
                    n_combs = _comb(len(group_idxs), dim_n)
                    if n_combs > _MAX_COMB:
                        logger.warning(
                            f"  SO [intra_term]: C({len(group_idxs)},{dim_n}) 跳过"
                        )
                        continue
                    sub_np = feature_np[:, group_idxs]
                    sub_names = [feature_names[i] for i in group_idxs]
                    indices_best, w_best, coef_best, r2_val = (
                        _batch_combinatorial_solve(
                            X_candidates=torch.tensor(
                                sub_np, dtype=torch.float32, device=self.device
                            ),
                            y=y_t,
                            dim_n=dim_n,
                            lambda_reg=lambda_reg,
                        )
                    )
                    if not indices_best:
                        continue
                    selected_indices = indices_best[:-1]
                    loss_val = float(((1.0 - r2_val) * _ss_tot) / y_t.shape[0])
                    selected_names = [sub_names[i] for i in selected_indices]
                    logger.info(
                        f"    Best {dim_n}-term [intra_term]: R²={r2_val:.6f}, feat={selected_names}"
                    )
                    _score_val = _score(r2_val, dim_n + 1)
                    if _score_val > best_score_val:
                        best_score_val = _score_val
                        best_overall = {
                            "r2": r2_val,
                            "loss": loss_val,
                            "coef": coef_best,
                            "selected": selected_names,
                            "n_params": dim_n + 1,
                            "dim_n": dim_n,
                            "score": _score_val,
                        }
            else:
                # strict（已预过滤）/ lenient（不过滤）
                n_combs = _comb(M, dim_n)
                if n_combs > _MAX_COMB:
                    logger.warning(f"  SO: C({M},{dim_n}) = {n_combs} 组合，跳过")
                    continue

                logger.info(
                    f"  SO: 搜索 {dim_n}-term 组合 (C({M},{dim_n}) = {n_combs})"
                )

                indices_best, w_best, coef_best, r2_val = _batch_combinatorial_solve(
                    X_candidates=torch.tensor(
                        feature_np, dtype=torch.float32, device=self.device
                    ),
                    y=y_t,
                    dim_n=dim_n,
                    lambda_reg=lambda_reg,
                )

                if not indices_best:
                    continue

                selected_names = [feature_names[i] for i in indices_best[:-1]]
                loss_val = float(((1.0 - r2_val) * _ss_tot) / y_t.shape[0])

                logger.info(
                    f"    Best {dim_n}-term: R²={r2_val:.6f}, feat={selected_names}"
                )

                _score_val = _score(r2_val, dim_n + 1)
                if _score_val > best_score_val:
                    best_score_val = _score_val
                    best_overall = {
                        "r2": r2_val,
                        "loss": loss_val,
                        "coef": coef_best,
                        "selected": selected_names,
                        "n_params": dim_n + 1,
                        "dim_n": dim_n,
                        "score": _score_val,
                    }

            # 记录本 dim_n 最佳到 history
            history.append(
                {
                    "n_params": dim_n + 1,
                    "r2": r2_val,
                    "selected": selected_names,
                }
            )

            # min_r2_improvement：dim_n 相比上一轮提升不足则提前终止（基于 penalized score）
            if dim_n > 1:
                improvement = best_score_val - prev_best_score
                if improvement < self.min_r2_improvement:
                    logger.info(
                        f"  SO: dim_n={dim_n}, 得分提升 {improvement:.6f} < "
                        f"min_r2_improvement={self.min_r2_improvement:.2e}, 停止高阶搜索"
                    )
                    break

            prev_best_score = best_score_val

            # 残差驱动迭代筛选（§2.1）：用残差重扫完整特征空间，补充候选
            if (
                full_features is not None
                and dim_n < min(self.max_n_terms, M)
                and dim_to_idxs is None  # intra_term 不支持
                and best_overall["n_params"] > 0  # 确保已有有效模型
            ):
                # 1. 用最佳模型的系数和特征计算残差
                best_w = torch.tensor(
                    best_overall["coef"], dtype=torch.float32, device=self.device
                ).reshape(-1, 1)  # [n_params, 1]，保持 2D 避免广播成 (N, N)
                best_feat_idx = [
                    feature_names.index(f) for f in best_overall["selected"]
                ]
                best_feat_t = torch.tensor(
                    feature_np[:, best_feat_idx],
                    dtype=torch.float32,
                    device=self.device,
                )
                ones = torch.ones((best_feat_t.shape[0], 1), device=self.device)
                X_aug = torch.cat([best_feat_t, ones], dim=1)
                residual = y_t - X_aug @ best_w

                # 2. 残差与完整特征空间做 Pearson 相关
                full_np = full_features.to_numpy(dtype=float)
                r_mean = residual.mean()
                r_std = residual.std() + 1e-8
                r_s = (residual - r_mean) / r_std
                full_mean = full_np.mean(axis=0)
                full_std = full_np.std(axis=0) + 1e-8
                full_s = (full_np - full_mean) / full_std
                corr = full_s.T @ r_s.squeeze(-1).cpu().numpy()
                new_cand_idx = np.argsort(np.abs(corr))[::-1][:M]

                # 3. 共线性过滤：仅添加与当前候选集低相关的新特征
                existing_set = set(feature_names)
                new_names_added: list[str] = []
                new_data_added: list[np.ndarray] = []
                _COLL_THRESH = 0.95
                for idx in new_cand_idx:
                    name = str(full_features.columns[idx])
                    if name in existing_set or name in new_names_added:
                        continue
                    vals = full_np[:, idx]
                    if np.std(vals) < 1e-12:
                        continue
                    is_redundant = False
                    for j in range(feature_np.shape[1]):
                        c = np.corrcoef(vals, feature_np[:, j])[0, 1]
                        if np.isnan(c) or abs(c) > _COLL_THRESH:
                            is_redundant = True
                            break
                    if not is_redundant:
                        new_names_added.append(name)
                        new_data_added.append(vals)
                    if len(new_names_added) >= min(ns, M // 4):
                        break

                if new_names_added:
                    feature_np = np.column_stack(
                        [feature_np, np.column_stack(new_data_added)]
                    )
                    feature_names.extend(new_names_added)
                    M = feature_np.shape[1]
                    logger.info(
                        f"  SO: 残差驱动筛选新增 {len(new_names_added)} 候选特征 "
                        f"(总候选 {M})"
                    )

        ti.stop()
        best_overall["elapsed"] = ti.sum()
        best_overall["history"] = history

        if best_overall["n_params"] > 0:
            logger.info(
                f"SO 完成: {best_overall['n_params']} term(s) ({best_overall['dim_n']}-feature) → "
                f"R²={best_overall['r2']:.4f}, loss={best_overall['loss']:.6f}, "
                f"features={best_overall['selected']}, "
                f"elapsed={best_overall['elapsed'] * 1000:.1f}ms"
            )
        else:
            logger.warning("SO 未找到有效组合（候选特征数可能为零）")

        return best_overall
