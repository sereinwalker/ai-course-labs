"""三元组合算子：C(n,3) 无量纲乘积组合.

从 n 个输入特征中选 3 个相乘，生成组合特征 f_i * f_j * f_k.
"""

from __future__ import annotations

import torch
from core.feature_space import FeatureSpace
from core.operators import BaseOperator, drop_invalid_cols_mask


class TernaryOperator(BaseOperator):
    """三元组合算子：所有三特征乘积组合.

    C(n,3) 个组合，每组合生成一个三因子乘积特征.
    仅做乘法（不做除法），避免组合爆炸.
    """

    name = "ternary"

    def apply(self, space: FeatureSpace) -> FeatureSpace:
        cols = space.names
        n = len(cols)
        if n < 3:
            return space

        space_names_set: set[str] = set(cols)

        # 全张量化: 一次 torch.combinations + 广播乘法
        idx = torch.combinations(torch.arange(n, device=space.tensor.device), r=3)
        all_products = (
            space.tensor[:, idx[:, 0]]
            * space.tensor[:, idx[:, 1]]
            * space.tensor[:, idx[:, 2]]
        )  # (n_samples, C(n,3))

        # 字符串去重 (仅遍历组合数，无张量计算)
        keep: list[int] = []
        new_names: list[str] = []
        new_names_set: set[str] = set()
        for t in range(idx.shape[0]):
            name = f"({cols[idx[t, 0]]}*{cols[idx[t, 1]]}*{cols[idx[t, 2]]})"
            if name not in space_names_set and name not in new_names_set:
                new_names_set.add(name)
                new_names.append(name)
                keep.append(t)

        if not keep:
            return space

        new_data = all_products[:, keep]
        result = space.add_features(new_data, new_names)
        mask = drop_invalid_cols_mask(result.tensor)
        return result.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())

    def complexity_estimate(self, n_input_features: int) -> int:
        """C(n,3) = n(n-1)(n-2)/6."""
        if n_input_features < 3:
            return 0
        return n_input_features * (n_input_features - 1) * (n_input_features - 2) // 6
