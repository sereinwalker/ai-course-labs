"""结果排序：R² 降序排列 + SymPy 化简.

对 SIS→fit 后的所有特征按 R² 降序排列，
使用 SymPy 化简表达式字符串，同时计算量纲距离。
"""

from dataclasses import dataclass

from core.dimensions import expression_dimension_distance
from core.simplify_str import simplify
from numpy.typing import NDArray


@dataclass
class FeatureInfo:
    """单个特征的完整信息（排序结果表中的一行）."""

    rank: int  # 排名
    expression: str  # 原始表达式字符串
    simplified: str  # SymPy 化简后的表达式
    r2: float  # 决定系数
    coefficients: list[float]  # [a, b] = y = a·f + b
    loss: float  # 均方误差 MSE
    dim_distance: float = 0.0  # 量纲 L∞ 距离目标（无量纲）的偏差

    def get_formula(self) -> str:
        """返回完整公式: c1*simplified + c2."""
        c1, *rest = self.coefficients
        b = rest[0] if rest else 0.0
        return f"{c1:.6f}*({self.simplified}) + {b:.6f}"


def sort_result(
    str_in: NDArray,
    r2: list[float],
    coef: list,
    loss: list[float],
    top_n: int,
) -> list[FeatureInfo]:
    """按 R² 降序排列，SymPy 化简，计算量纲距离，返回 top-n.

    用 lambda_reg 正则化 + max_features 爆炸守卫抑制过拟合。

    Args:
        str_in:  特征表达式字符串数组.
        r2:      每个特征的 R² 列表.
        coef:    每个特征的系数列表.
        loss:    每个特征的 MSE 列表.
        top_n:   返回的 top 特征数.

    Returns:
        按 R² 降序的 FeatureInfo 列表（含量纲距离）.
    """
    idx = sorted(range(len(r2)), key=lambda i: r2[i], reverse=True)

    results = []
    for rank, i in enumerate(idx[:top_n]):
        simplified = simplify(str_in[i])
        results.append(
            FeatureInfo(
                rank=rank + 1,
                expression=str_in[i],
                simplified=simplified,
                r2=r2[i],
                coefficients=coef[i],
                loss=loss[i],
                dim_distance=expression_dimension_distance(str_in[i]),
            )
        )

    return results
