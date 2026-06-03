"""SymPy 表达式简化.

提供:
- simplify(): 幂归并 + 化简，带 lru_cache (524288).
"""

import functools
import logging

import sympy as sp

logger = logging.getLogger("sisso_simple")


@functools.lru_cache(maxsize=524288)
def simplify(expr_str: str) -> str:
    """SymPy 表达式化简：幂归并 + 幂简化 + 通分.

    使用 powdenest(force=True) 将 (x^a)^b → x^(ab)，
    powsimp(force=True) 合并同底幂次，
    最后 simplify() 做代数化简。
    失败时返回原始字符串（不阻断流水线）.

    Args:
        expr_str: 原始表达式字符串（如 "(alpl**2*gam)"）.

    Returns:
        化简后的字符串.
    """
    try:
        parsed = sp.sympify(expr_str.replace("^", "**"))
        parsed = sp.powdenest(parsed, force=True)
        parsed = sp.powsimp(parsed, force=True)
        parsed = sp.simplify(parsed)
        return str(parsed)
    except Exception as e:
        logger.debug(f"SymPy 简化失败 ({e}), 回退: {expr_str}")
        return expr_str
