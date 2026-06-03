"""量纲守卫测试：dim_add / dim_sub / dim_scale / dim_is_zero 及算子量纲过滤 — FeatureSpace 版."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from core.dimension import Dimension, dim_add, dim_sub, dim_scale, dim_is_zero
from core.feature_space import FeatureSpace
from operators.math_ops import LogOperator, ExpOperator, TrigOperator

# 测试用的量纲（与 configs.yaml 一致但独立，不依赖配置加载）
_TEST_DIMS: dict[str, Dimension] = {
    "omeg": [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "gam": [1.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0],
    "ras": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "alpl": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "kT": [1.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0],
}


def test_dim_add():
    d1 = [1, 2, -2, 0, 0, 0, 0]   # 能量
    d2 = [0, 3, 0, 0, 0, 0, 0]     # 体积
    result = dim_add(d1, d2)
    assert result == [1, 5, -2, 0, 0, 0, 0]
    print("  [PASS] dim_add")


def test_dim_sub():
    d1 = [1, 2, -2, 0, 0, 0, 0]
    d2 = [0, 3, 0, 0, 0, 0, 0]
    result = dim_sub(d1, d2)
    assert result == [1, -1, -2, 0, 0, 0, 0]
    print("  [PASS] dim_sub")


def test_dim_scale():
    d = [0, 3, 0, 0, 0, 0, 0]       # 体积 = L³
    result = dim_scale(d, 1/3)       # ∛ → L¹
    assert all(abs(result[i] - [0, 1, 0, 0, 0, 0, 0][i]) < 1e-9 for i in range(7))
    print("  [PASS] dim_scale")


def test_dim_is_zero():
    assert dim_is_zero([0, 0, 0, 0, 0, 0, 0])
    assert not dim_is_zero([1, 0, 0, 0, 0, 0, 0])
    assert dim_is_zero([1e-10, 0, 0, 0, 0, 0, 0])   # 容差内
    print("  [PASS] dim_is_zero")


def test_log_operator_dimension_filter():
    """仅无量纲特征可取对数."""
    op = LogOperator()
    df = pd.DataFrame({"alpl": [1.0, 2.0], "omeg": [1.0, 2.0]})  # alpl=无量纲, omeg=体积
    space = FeatureSpace.from_dataframe(df, _TEST_DIMS)
    result = op.apply(space)
    # alpl 无量纲 → ln(alpl) 应存在
    assert "ln(alpl)" in result.names, "无量纲 alpl 应可取对数"
    # omeg 有量纲 → ln(omeg) 不应存在
    ln_omeg = [c for c in result.names if "omeg" in c and "ln" in c]
    assert len(ln_omeg) == 0, f"有量纲 omeg 不应被取对数: {ln_omeg}"
    print("  [PASS] LogOperator 量纲过滤")


def test_exp_operator_dimension_filter():
    """仅无量纲特征可取指数."""
    op = ExpOperator()
    df = pd.DataFrame({"alpl": [0.0, 1.0], "kT": [1.0, 2.0]})
    space = FeatureSpace.from_dataframe(df, _TEST_DIMS)
    result = op.apply(space)
    assert "exp(alpl)" in result.names
    exp_kT = [c for c in result.names if "kT" in c and "exp" in c]
    assert len(exp_kT) == 0, "有量纲 kT 不应被取指数"
    print("  [PASS] ExpOperator 量纲过滤")


def test_trig_operator_dimension_filter():
    """仅无量纲特征可取三角函数."""
    op = TrigOperator()
    df = pd.DataFrame({"alpl": [0.0, 1.0], "gam": [1.0, 2.0]})
    space = FeatureSpace.from_dataframe(df, _TEST_DIMS)
    result = op.apply(space)
    assert "sin(alpl)" in result.names
    sin_gam = [c for c in result.names if "gam" in c and "sin" in c]
    assert len(sin_gam) == 0, "有量纲 gam 不应被取 sin"
    print("  [PASS] TrigOperator 量纲过滤")


def test_dim_missing_skips_safely():
    """dims=None 时不进行量纲过滤；dims 存在但 col 缺失时保守跳过."""
    op = LogOperator()
    df = pd.DataFrame({"unknown_col": [1.0, 2.0]})

    # dims=None → 无量纲信息，不进行量纲过滤
    space = FeatureSpace.from_dataframe(df)
    result = op.apply(space)
    assert "ln(unknown_col)" in result.names
    print('  [PASS] dims=None 时允许所有列（放弃量纲校验）')

    # dims 有内容但 col 不在其中 → 保守跳过
    space2 = FeatureSpace.from_dataframe(df, {"other": [0, 0, 0, 0, 0, 0, 0]})
    result2 = op.apply(space2)
    assert "ln(unknown_col)" not in result2.names
    print('  [PASS] dims 存在但 col 缺失时保守跳过')


if __name__ == "__main__":
    test_dim_add()
    test_dim_sub()
    test_dim_scale()
    test_dim_is_zero()
    test_log_operator_dimension_filter()
    test_exp_operator_dimension_filter()
    test_trig_operator_dimension_filter()
    test_dim_missing_skips_safely()
    print("\n所有量纲测试通过!")
