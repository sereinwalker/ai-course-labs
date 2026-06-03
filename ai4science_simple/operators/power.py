"""幂次算子：对每个输入特征施加多种幂变换.

支持的幂次: x¹, x², x³, √x, ∛x, 1/x, 1/x².
"""

from __future__ import annotations

import torch
from core.feature_space import FeatureSpace
from core.operators import BaseOperator, drop_invalid_cols_mask


class PowerOperator(BaseOperator):
    """幂次算子：对每个输入特征生成多种幂变体.

    工程细节:
    - sqrt 定义域守卫: 输入含负值时跳过该特征（避免 NaN）.
    - 1/x 零值守卫: 输入含零值时跳过.
    - 立方根/奇次根: sign(x)·|x|^(1/n) 避免负数开奇次根产生 NaN.
    - 分母 clamp(min=1e-10): 避免除零溢出.
    """

    name = "power"

    # (指数, 标签后缀) 列表
    POWERS: list[tuple[float, str]] = [
        (1, "1"),
        (2, "2"),
        (3, "3"),
        (1 / 2, "(1/2)"),  # sqrt
        (1 / 3, "(1/3)"),  # cbrt
        (-1, "-1"),  # 1/x
        (-2, "-2"),  # 1/x²
    ]

    def apply(self, space: FeatureSpace) -> FeatureSpace:
        X = space.tensor  # (n_samples, n_features)
        cols = space.names
        space_names_set: set[str] = set(cols)

        # 预计算定义域守卫: 所有列的负/零检测（单次 kernel 完成）
        has_neg = (X < 0).any(dim=0)  # (n_features,)
        has_zero = (X == 0).any(dim=0)

        new_tensors: list[torch.Tensor] = []
        new_names: list[str] = []
        new_names_set: set[str] = set()

        for exponent, label in self.POWERS:
            # ── 名称去重（Python 字符串，遍历轻量） ────────────────────────────
            candidate_names = [f"({col}**{label})" for col in cols]
            keep = torch.tensor(
                [
                    n not in space_names_set and n not in new_names_set
                    for n in candidate_names
                ],
                device=X.device,
                dtype=torch.bool,
            )

            # ── 定义域守卫（bool 掩码，无 Python 分支） ────────────────────────
            if exponent == 0.5:
                keep = keep & ~has_neg
            elif exponent in (-1, -2):
                keep = keep & ~has_zero

            if not keep.any().item():
                continue

            # ── 全列向量化计算（单次 kernel 完成所有列） ───────────────────────
            if exponent == 1 / 3:
                # 奇次根: sign(x)·|x|^exponent 避免负数的分数幂 → NaN
                raw = torch.sign(X) * torch.abs(X) ** exponent
            elif exponent == -1:
                raw = 1.0 / X.clamp(min=1e-10)
            elif exponent == -2:
                raw = 1.0 / (X.clamp(min=1e-10) ** 2)
            else:
                raw = X**exponent  # broadcasting: 一次操作所有列

            idx = keep.nonzero(as_tuple=False).squeeze(1)
            new_tensors.append(raw[:, idx])
            for i in idx.tolist():
                new_names.append(candidate_names[i])
                new_names_set.add(candidate_names[i])

        if not new_tensors:
            return space

        new_data = torch.cat(new_tensors, dim=1)
        result = space.add_features(new_data, new_names)
        mask = drop_invalid_cols_mask(result.tensor)
        return result.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())

    def complexity_estimate(self, n_input_features: int) -> int:
        """每个输入特征最多生成 len(POWERS) 个新特征."""
        return n_input_features * len(self.POWERS)
