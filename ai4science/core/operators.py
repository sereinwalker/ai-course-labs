"""SISSO 算子抽象基类与全局注册表."""

from abc import ABC, abstractmethod

import torch

from core.dimension import Dimension
from core.feature_space import FeatureSpace

__all__ = [
    "BaseOperator",
    "OperatorRegistry",
    "Dimension",
    "drop_invalid_cols_mask",
]


def drop_invalid_cols_mask(tensor: torch.Tensor) -> torch.Tensor:
    """返回布尔 mask：True 表示该列无 NaN/Inf."""
    return ~(torch.isnan(tensor).any(dim=0) | torch.isinf(tensor).any(dim=0))


class BaseOperator(ABC):
    """特征扩展算子的抽象基类."""

    name: str

    @abstractmethod
    def apply(
        self, data: "FeatureSpace", dims: dict[str, Dimension] | None = None
    ) -> "FeatureSpace":  # noqa: F821
        """对输入特征空间应用算子，返回 (扩展后数据, 扩展后量纲)."""
        ...

    @abstractmethod
    def complexity_estimate(self, n_input_features: int) -> int:
        """估算算子将产生的特征数（用于内存守卫）."""
        ...


class OperatorRegistry:
    """全局算子注册表，通过名称调度算子."""

    def __init__(self):
        self._operators: dict[str, BaseOperator] = {}

    def register(self, op: BaseOperator):
        self._operators[op.name] = op

    def get(self, name: str) -> BaseOperator:
        if name not in self._operators:
            raise KeyError(f"未知算子: {name}")
        return self._operators[name]

    def list_names(self) -> list[str]:
        return list(self._operators.keys())
