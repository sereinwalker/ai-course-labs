"""二元组合算子：两两相乘 + 两两相除."""

from __future__ import annotations

import torch
from core.feature_space import FeatureSpace
from core.operators import BaseOperator, drop_invalid_cols_mask


class BinaryOperator(BaseOperator):
    """二元组合算子：对输入特征两两组合生成乘积和商.

    包含两个阶段:
    1. 乘法: 所有无序对 (i, j) 满足 i ≤ j（含自乘）.
    2. 除法: 所有有序对 (i, j) 满足 i ≠ j.
    """

    name = "binary"

    def apply(self, space: FeatureSpace) -> FeatureSpace:
        cols = space.names
        n = len(cols)
        new_tensors: list[torch.Tensor] = []
        new_names: list[str] = []
        new_names_set: set[str] = set()

        space_names_set: set[str] = set(space.names)

        # ── 阶段 1: 乘法 (全张量化计算，逐列存储) ────────────────────────────
        i_idx, j_idx = torch.triu_indices(n, n)
        mul_matrix = space.tensor[:, i_idx] * space.tensor[:, j_idx]  # (n, n_triu)
        for k, (i, j) in enumerate(zip(i_idx.tolist(), j_idx.tolist())):
            name = f"({cols[i]}*{cols[j]})"
            if name in space_names_set or name in new_names_set:
                continue
            new_tensors.append(mul_matrix[:, k])
            new_names.append(name)
            new_names_set.add(name)

        # ── 阶段 2: 除法 (全张量化计算，逐列存储) ────────────────────────────
        div_mask = torch.ones(n, n, dtype=torch.bool, device=space.tensor.device)
        div_mask.fill_diagonal_(0)
        i_div, j_div = torch.where(div_mask)
        div_matrix = space.tensor[:, i_div] / space.tensor[:, j_div]  # (n, n*(n-1))
        for k, (i, j) in enumerate(zip(i_div.tolist(), j_div.tolist())):
            name = f"({cols[i]}/{cols[j]})"
            if name in space_names_set or name in new_names_set:
                continue
            new_tensors.append(div_matrix[:, k])
            new_names.append(name)
            new_names_set.add(name)

        if not new_tensors:
            return space

        new_data = torch.stack(new_tensors, dim=1)
        result = space.add_features(new_data, new_names)
        mask = drop_invalid_cols_mask(result.tensor)
        return result.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())

    def complexity_estimate(self, n_input_features: int) -> int:
        """C(n,2) 乘法 + n×(n-1) 除法 ≈ 2n²."""
        n = n_input_features
        return n * (n - 1) // 2 + n * (n - 1)
