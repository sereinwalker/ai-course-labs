"""超越函数算子：log, exp, sin, cos.

每个算子对每个输入特征施加对应的单变量函数变换。
超越函数算子通常产生无量纲输出，在量纲分析中视为无量纲化操作。
"""

from __future__ import annotations

import torch
from core.feature_space import FeatureSpace
from core.operators import BaseOperator, drop_invalid_cols_mask


class LogOperator(BaseOperator):
    """自然对数：ln(x). 全张量化 batch 计算."""

    name = "log"

    def apply(self, space: FeatureSpace) -> FeatureSpace:
        return _apply_unary(space, "log", torch.log, clamp_kw={"min": 1e-10})

    def complexity_estimate(self, n: int) -> int:
        return n


class ExpOperator(BaseOperator):
    """指数函数：exp(x). 全张量化 batch 计算."""

    name = "exp"

    def apply(self, space: FeatureSpace) -> FeatureSpace:
        return _apply_unary(space, "exp", torch.exp, clamp_kw={"max": 50})

    def complexity_estimate(self, n: int) -> int:
        return n


class SinOperator(BaseOperator):
    """正弦函数：sin(x). 全张量化 batch 计算."""

    name = "sin"

    def apply(self, space: FeatureSpace) -> FeatureSpace:
        return _apply_unary(space, "sin", torch.sin)

    def complexity_estimate(self, n: int) -> int:
        return n


class CosOperator(BaseOperator):
    """余弦函数：cos(x). 全张量化 batch 计算."""

    name = "cos"

    def apply(self, space: FeatureSpace) -> FeatureSpace:
        return _apply_unary(space, "cos", torch.cos)

    def complexity_estimate(self, n: int) -> int:
        return n


def _apply_unary(
    space: FeatureSpace,
    prefix: str,
    func,
    clamp_kw: dict | None = None,
) -> FeatureSpace:
    """全张量化单变量算子：一次 func(space.tensor) 计算所有列."""
    space_names_set = set(space.names)

    # 选出尚不存在于空间中的新特征名
    keep = [
        i for i, name in enumerate(space.names)
        if f"{prefix}({name})" not in space_names_set
    ]
    if not keep:
        return space

    new_names = [f"{prefix}({space.names[i]})" for i in keep]
    data = space.tensor.clamp(**clamp_kw) if clamp_kw else space.tensor
    transformed = func(data)  # (n, n_features) — 单次 kernel launch

    result_space = space.add_features(transformed[:, keep], new_names)
    mask = drop_invalid_cols_mask(result_space.tensor)
    return result_space.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())
