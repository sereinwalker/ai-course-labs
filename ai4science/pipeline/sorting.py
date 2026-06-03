"""结果排序：R² + BIC 复杂度惩罚排名 → FeatureInformation 包装."""

import logging
import math

import pandas as pd
from core.feature_information import FeatureInformation
from core.simplify_str import expression_complexity, simplify
from numpy.typing import NDArray

logger = logging.getLogger("sisso")


def sort_result(
    X: NDArray,
    col_names: NDArray,
    r2: list,
    coef: list,
    loss: list,
    top_n: int,
    offset_id: int = 0,
    complexity_penalty: float = 0.0,
) -> list[FeatureInformation]:
    """按 BIC 调整得分排序: score = -N·ln(1-R²) - λ·p·ln(N), 越高越好.

    complexity_penalty 缩放 BIC 惩罚项, 设为 0 等价于纯 R² 排序.
    加权复杂度 p = expression_complexity(expr).
    """
    n = min(top_n, len(r2))
    n_samples = X.shape[0]

    if complexity_penalty > 0 and n_samples > 1:
        ln_n = math.log(n_samples)

        def _bic_score(r2_val: float, p: float) -> float:
            r2_c = min(r2_val, 1.0 - 1e-12)
            return (
                -n_samples * math.log(max(1.0 - r2_c, 1e-300))
                - complexity_penalty * p * ln_n
            )

        sorted_indices = sorted(
            range(len(r2)),
            key=lambda i: _bic_score(r2[i], expression_complexity(str(col_names[i]))),
            reverse=True,
        )[:n]
    else:
        sorted_indices = sorted(
            range(len(r2)),
            key=lambda i: r2[i],
            reverse=True,
        )[:n]

    results = []
    seen_simplified: set[str] = set()
    unique_count = 0
    for sort_idx in sorted_indices:
        raw_name = str(col_names[sort_idx])
        simplified = simplify(raw_name)
        logger.debug(f"SymPy: {raw_name} → {simplified}")

        if simplified in seen_simplified:
            logger.debug(f"  └─ 跳过重复项: {simplified}")
            continue
        seen_simplified.add(simplified)
        unique_count += 1

        fi = FeatureInformation(
            offset_id + unique_count,
            pd.DataFrame(X[:, sort_idx], columns=[simplified]),
            coef[sort_idx],
            r2[sort_idx],
            loss[sort_idx],
        )
        results.append(fi)

    return results
