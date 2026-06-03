"""量纲系统：7 维 SI 基本量纲 + 量纲距离软过滤.

本实验涉及的物理量（纳米粒子生长动力学）：
  α (alpl) — 接触角修正项 → 无量纲
  γ (gam)  — 表面能 → [M·T⁻²]
  Ω (omeg) — 原子体积 → [L³]
  R (ras)  — 半径 → [L]
  kT       — 热能 → [M·L²·T⁻²]
  q        — 生长级数（目标）→ 无量纲
"""

from typing import Any, cast

import sympy as sp

# SI 基本量纲顺序: [质量 M, 长度 L, 时间 T, 电流 I, 热力学温度 Θ, 物质的量 N, 发光强度 J]
_DIM_SIZE = 7

# 基础特征量纲
BASE_DIMS: dict[str, tuple[float, ...]] = {
    "alpl": (0, 0, 0, 0, 0, 0, 0),  # α 接触角修正项 → 无量纲
    "gam": (1, 0, -2, 0, 0, 0, 0),  # γ 表面能 [M·T⁻²]
    "omeg": (0, 3, 0, 0, 0, 0, 0),  # Ω 原子体积 [L³]
    "ras": (0, 1, 0, 0, 0, 0, 0),  # R 半径 [L]
    "kT": (1, 2, -2, 0, 0, 0, 0),  # kT 热能 [M·L²·T⁻²]
}

# 目标变量 q（生长级数）量纲：无量纲
TARGET_DIM: tuple[float, ...] = (0.0,) * _DIM_SIZE


def _collect_powers(
    expr: sp.Basic,
    powers: dict[str, float],
    scale: float = 1.0,
) -> bool:
    """递归遍历 SymPy 表达式树，收集 {变量名: 累计指数}，成功返回 True.

    SymPy 中 a/b 表示为 Mul(a, Pow(b, -1))，所以除法自动正确处理。
    嵌套括号被 SymPy 解析器展平为树结构，不存在字符串解析的嵌套问题。

    Args:
        expr: SymPy 表达式节点.
        powers: 累加器字典（原地修改，变量名 → 指数和）.
        scale: 当前节点权重（来自外层 Pow 的指数乘积）.

    Returns:
        True=成功收集, False=遇到无法解析的节点.
    """
    if expr.is_Symbol:
        name = str(expr)
        powers[name] = powers.get(name, 0.0) + scale
        return True

    if expr.is_Pow:
        base, exp_val = expr.args
        try:
            exp_val = float(cast(Any, exp_val))
        except (TypeError, ValueError):
            return False
        return _collect_powers(base, powers, scale * exp_val)

    if expr.is_Mul:
        for arg in expr.args:
            if not _collect_powers(arg, powers, scale):
                return False
        return True

    if expr.is_Function:
        # 超越函数（sin/cos/exp/log）→ 无量纲
        # 注：SymPy 中 Pow 和 Mul 已被前置分支拦截，
        # 此处只处理 sin/cos/log/exp 等数值函数
        return True

    if expr.is_Number:
        return True

    if expr.is_Add:
        # SISSO 表达式中无加法项，跳过
        return True

    # 未知节点类型
    return False


def expression_dimension_distance(
    expr_str: str,
    target: tuple[float, ...] | None = None,
) -> float:
    """基于 SymPy 表达式树解析，计算量纲 L∞ 距离目标量纲的距离.

    支持:
      - 纯乘积: (alpl**(1/3)*gam*omeg/(kT*ras))
      - 含除法: a/b/c → SymPy 解析为 a*b⁻¹*c⁻¹
      - 嵌套括号/除法: (a/(b/c))**n → SymPy 自动展平
      - 超越函数: sin(...), exp(...) → 视为无量纲

    Args:
        expr_str: 表达式字符串.
        target: 目标量纲向量（7 维），None=无量纲.

    Returns:
        L∞ 量纲距离（inf=无法解析）.
    """
    s = expr_str.strip()

    # 超越函数快速路径
    if any(f + "(" in s for f in ("sin", "cos", "exp", "log")):
        return 0.0

    try:
        expr = sp.sympify(s)
    except Exception:
        return float("inf")

    var_powers: dict[str, float] = {}
    if not _collect_powers(expr, var_powers):
        return float("inf")

    # 累加各变量量纲（power 可为负，代表在分母中）
    dim_vec = [0.0] * _DIM_SIZE
    for var, power in var_powers.items():
        base = BASE_DIMS.get(var)
        if base is None:
            return float("inf")
        dim_vec = [d + b * power for d, b in zip(dim_vec, base)]

    # L∞ 距离
    tgt = target if target is not None else TARGET_DIM
    return max(abs(d - t) for d, t in zip(dim_vec, tgt))
