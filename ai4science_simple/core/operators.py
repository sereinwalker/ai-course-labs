"""算子基类和注册表.

算子（Operator）是特征扩展的基本单元：
接收 FeatureSpace → 应用数学变换 → 返回扩展后的 FeatureSpace。

所有自定义算子需继承 BaseOperator，实现 apply() 和 complexity_estimate()。
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from core.feature_space import FeatureSpace


class BaseOperator(abc.ABC):
    """算子基类：将 FeatureSpace 映射为新的 FeatureSpace.

    子类必须定义:
    - name: str           — 算子的唯一标识（用于配置引用）
    - apply():            — 特征扩展的具体逻辑
    - complexity_estimate(): — 预估输出特征数（用于爆炸守卫）
    """

    name: str = ""

    @abc.abstractmethod
    def apply(self, space: FeatureSpace) -> FeatureSpace:
        """对特征空间应用算子，返回扩展后的新特征空间."""

    def complexity_estimate(self, n_input_features: int) -> int:
        """预估输出特征数，用于 max_features 爆炸守卫."""
        return 0


class OperatorRegistry:
    """算子注册表：管理所有可用算子的名称→实例映射."""

    def __init__(self):
        self._ops: dict[str, BaseOperator] = {}

    def register(self, op: BaseOperator):
        """注册一个算子实例."""
        self._ops[op.name] = op

    def get(self, name: str) -> BaseOperator:
        """按名称获取算子实例."""
        return self._ops[name]

    def names(self) -> list[str]:
        """返回所有已注册算子名称列表."""
        return list(self._ops.keys())


def drop_invalid_cols_mask(tensor: torch.Tensor) -> torch.Tensor:
    """返回有效列的布尔掩码（排除含 NaN 或 inf 的列）.

    Args:
        tensor: 形状 (n_samples, n_features) 的张量.

    Returns:
        布尔掩码，True 表示该列所有值均有效.
    """
    return ~(torch.isnan(tensor).any(dim=0) | torch.isinf(tensor).any(dim=0))
