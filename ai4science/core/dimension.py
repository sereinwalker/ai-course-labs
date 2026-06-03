"""量纲向量运算 —— 7 维 SI 基本量纲 [M, L, T, I, Θ, N, J].

提供 Dimension 类型别名及加减乘除等传播规则。
"""

from __future__ import annotations

from collections.abc import Sequence

import sympy as sp

# 量纲向量: [质量, 长度, 时间, 电流, 温度, 物质的量, 发光强度]
Dimension = Sequence[float]

_DIM_EPS = 1e-9  # 量纲判零容差


def dim_add(a: Dimension, b: Dimension) -> Dimension:
    """乘法对应的量纲加法."""
    return [a[i] + b[i] for i in range(7)]


def dim_sub(a: Dimension, b: Dimension) -> Dimension:
    """除法对应的量纲减法."""
    return [a[i] - b[i] for i in range(7)]


def dim_scale(d: Dimension, scalar: float) -> Dimension:
    """幂次对应的量纲标量乘法."""
    return [d[i] * scalar for i in range(7)]


def dim_is_zero(d: Dimension) -> bool:
    """检查量纲向量是否为零向量（无量纲）."""
    return all(abs(v) < _DIM_EPS for v in d)


def propagate_dim(
    dim_a: Dimension | None,
    dim_b: Dimension | float | int | None,
    op: str,
) -> Dimension | None:
    """算子量纲传播：任意输入为 None 则返回 None（量纲未知/缺失时保守处理）."""
    if dim_a is None or dim_b is None:
        return None
    if op == "mul":
        if not isinstance(dim_b, Sequence):
            raise TypeError("mul 操作需要量纲向量")
        return dim_add(dim_a, dim_b)
    if op == "div":
        if not isinstance(dim_b, Sequence):
            raise TypeError("div 操作需要量纲向量")
        return dim_sub(dim_a, dim_b)
    if op == "pow":
        if not isinstance(dim_b, (int, float)):
            raise TypeError("pow 操作需要标量指数")
        return dim_scale(dim_a, dim_b)
    raise ValueError(f"未知量纲传播操作: {op}")


def compute_dim_from_expr(
    expr: str,
    base_dims: dict[str, Dimension],
) -> list[float] | None:
    """从简化表达式字符串重新计算量纲（交叉验证用）.

    用 SymPy 解析表达式树，递归应用与 operator 相同的量纲传播规则：
    Mul = 加法, Pow = 标量乘法, 函数 = 无量纲.
    仅使用 base_dims 中的基础特征量纲，不依赖算子追踪结果.
    """
    import sympy as sp

    try:
        tree = sp.sympify(expr.replace("^", "**"))
    except Exception:
        return None

    return _sym_dim(tree, base_dims)


def _sym_dim(
    node: sp.Basic,
    base_dims: dict[str, Dimension],
) -> list[float] | None:
    """递归计算 SymPy 表达式的量纲."""

    if node.is_Symbol:
        name = str(node)
        d = base_dims.get(name)
        return list(d) if d is not None else None

    if node.is_Number:
        return [0.0] * 7

    if node.func == sp.Mul:
        result = [0.0] * 7
        for arg in node.args:
            arg_dim = _sym_dim(arg, base_dims)
            if arg_dim is None:
                return None
            for i in range(7):
                result[i] += arg_dim[i]
        return result

    if node.func == sp.Pow:
        base, exp = node.args
        base_dim = _sym_dim(base, base_dims)
        if base_dim is None:
            return None
        if isinstance(exp, (int, float, sp.Number)):
            return [v * float(exp) for v in base_dim]
        # 非常数指数：如果指数无量纲则结果也无量纲，否则未知
        exp_dim = _sym_dim(exp, base_dims)
        if exp_dim is not None and dim_is_zero(exp_dim):
            return [0.0] * 7
        return None

    # 函数：sqrt/cbrt 有量纲缩放，其余（log/exp/sin/cos）无量纲
    if isinstance(node, sp.Function):
        if len(node.args) == 1:
            arg_dim = _sym_dim(node.args[0], base_dims)
            func_name = node.func.__name__
            if func_name == "sqrt":
                return [v * 0.5 for v in arg_dim] if arg_dim is not None else None
            if func_name == "cbrt":
                return [v * (1 / 3) for v in arg_dim] if arg_dim is not None else None
        return [0.0] * 7

    return None
