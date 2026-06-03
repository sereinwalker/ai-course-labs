import functools
import logging
import re

import sympy as sp

# 表达式操作复杂度模式：幂、乘、除、函数调用
_EXPR_COMPLEXITY_PAT = re.compile(r"\*\*|\*|/|sqrt|cbrt|log|exp|sin|cos")

# 算子复杂度权重：log/exp/trig 非线性远强于四则运算
_OP_WEIGHTS = {
    "**": 2.0,
    "*": 1.0,
    "/": 1.0,
    "sqrt": 1.0,
    "cbrt": 1.0,
    "log": 3.0,
    "exp": 3.0,
    "sin": 3.0,
    "cos": 3.0,
}


def expression_complexity(expr: str) -> float:
    """计算表达式加权复杂度（BIC 复杂度惩罚用）.

    加权: log/exp/sin/cos=3, **=2, */sqrt/cbrt=1.
    """
    return float(
        sum(_OP_WEIGHTS.get(m, 1.0) for m in _EXPR_COMPLEXITY_PAT.findall(expr))
    )


logger = logging.getLogger("sisso")


@functools.lru_cache(maxsize=65536)
def simplify(expr: str) -> str:
    """SymPy 简化表达式字符串。失败时回退到原始字符串。

    lru_cache 缓存最近 65536 个表达式，避免重复化简同一模式（如 (x*y)、(y*x) 等对称组合）。

    powdenest 先化简嵌套幂（(a^(1/2))^(1/3) → a^(1/6)），
    powsimp 再合并同底幂（a^(1/2)*a^(1/3) → a^(5/6)），
    simplify 做最终代数简化.
    """
    try:
        expr_clean = expr.replace("^", "**")
        expression = sp.sympify(expr_clean)
        expression = sp.powdenest(expression, force=True)
        expression = sp.powsimp(expression, force=True)
        expression = sp.simplify(expression)
        return str(expression)
    except Exception as e:
        logger.debug(f"SymPy 简化失败 ({e}), 回退到原始: {expr}")
        return expr
