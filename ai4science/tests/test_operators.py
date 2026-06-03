"""验证 PowerOperator 和 BinaryOperator 的数值正确性 — FeatureSpace 版."""

import numpy as np
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.dimension import dim_add, dim_scale
from core.feature_space import FeatureSpace
from operators.power import PowerOperator
from operators.binary import BinaryOperator


def test_power_operator():
    op = PowerOperator()
    df = pd.DataFrame({"x": [1.0, 4.0, 9.0]})
    space = FeatureSpace.from_dataframe(df, {"x": [0, 1, 0, 0, 0, 0, 0]})
    result = op.apply(space)

    # x² (双括号格式：((x)**2))
    assert "((x)**2)" in result.names
    x2_idx = result.names.index("((x)**2)")
    np.testing.assert_array_almost_equal(result.tensor[:, x2_idx].numpy(), [1.0, 16.0, 81.0])

    # √x
    assert any("((x)**(1/2))" in c for c in result.names)
    sqrt_col = [c for c in result.names if "((x)**(1/2))" in c][0]
    sqrt_idx = result.names.index(sqrt_col)
    np.testing.assert_array_almost_equal(result.tensor[:, sqrt_idx].numpy(), [1.0, 2.0, 3.0])

    # 1/x
    assert "((x)**-1)" in result.names
    inv_idx = result.names.index("((x)**-1)")
    np.testing.assert_array_almost_equal(result.tensor[:, inv_idx].numpy(), [1.0, 0.25, 1/9])

    print("  [PASS] PowerOperator 数值正确性")


def test_binary_operator():
    op = BinaryOperator()
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    space = FeatureSpace.from_dataframe(df, {
        "a": [0, 1, 0, 0, 0, 0, 0],
        "b": [0, 2, 0, 0, 0, 0, 0],
    })
    result = op.apply(space)

    # 乘法（含自乘）
    assert "(a*a)" in result.names
    assert "(a*b)" in result.names
    ab_idx = result.names.index("(a*b)")
    np.testing.assert_array_almost_equal(result.tensor[:, ab_idx].numpy(), [3.0, 8.0])

    # Binary 算子包含乘法和除法
    assert "(a/b)" in result.names
    a_div_b_idx = result.names.index("(a/b)")
    np.testing.assert_array_almost_equal(result.tensor[:, a_div_b_idx].numpy(), [1.0 / 3.0, 2.0 / 4.0])

    print("  [PASS] BinaryOperator 乘法正确性")


def test_complexity_estimate():
    pop = PowerOperator()
    bop = BinaryOperator()

    assert pop.complexity_estimate(5) == 25  # 5 * 5 powers
    assert bop.complexity_estimate(5) == 70  # n(3n-1) = 5*14 = 70 (2× 原基准)

    print("  [PASS] complexity_estimate 正确")


def test_dimension_add():
    d1 = [1, 2, -2, 0, 0, 0, 0]
    d2 = [0, 3, 0, 0, 0, 0, 0]
    result = dim_add(d1, d2)
    assert result == [1, 5, -2, 0, 0, 0, 0]
    print("  [PASS] dim_add 正确")


def test_dimension_scale():
    d = [0, 3, 0, 0, 0, 0, 0]
    result = dim_scale(d, 1/3)
    assert all(abs(result[i] - [0, 1, 0, 0, 0, 0, 0][i]) < 1e-9 for i in range(7))
    print("  [PASS] dim_scale 正确")


if __name__ == "__main__":
    test_power_operator()
    test_binary_operator()
    test_complexity_estimate()
    test_dimension_add()
    test_dimension_scale()
    print("\n所有测试通过!")
